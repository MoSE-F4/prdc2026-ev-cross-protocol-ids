#!/usr/bin/env python3
"""
RV01-06 "value consistency rule" checker.

Reads one raw capture log (mosquitto_sub MQTT section + the OCPP CSMS EVENTS section
appended after it), merges the ISO15118-side values (EVerest internal cmd bus messages)
and the OCPP MeterValues in real timestamp order, then checks each rule for tolerance violations.

RV05/RV06 require registering the measurand in device_model_storage.db with
fix_measurand_config.py so that the matching OCPP measurand (Power.Active.Import / SoC) is reported -
in a new environment, make sure it has been run before running this script. In datasets
recorded before registration, that measurand is never logged and RV05/06 give 0 checks.

ISO15118 protocol messages (CurrentDemandReq/Res etc.) are EXI binary and do not appear on
the MQTT bus themselves. Instead, the EVerest internal cmd messages used to build them are
used as a proxy - exactly the same point that a1_mqtt_inject.py tampers with.

Usage:
  python3 verify_rv_violations.py <log_file> [--out violations.csv]
  python3 verify_rv_violations.py <log_file1> <log_file2> ... --out violations.csv
"""
import argparse, csv, json, sys

# ---- RV01-06: rules that can be checked -------------------------------------------
# cmd_topic/cmd_origin/cmd_path: EVerest internal cmd bus message that carries the
#   ISO15118-side value (same point as RULES in a1_mqtt_inject.py).
# measurand: the corresponding OCPP MeterValues.sampledValue[].measurand.
# tol: normal range. ("pct", x) = violation if |iso-ocpp|/ocpp > x.
#      ("le_mult", x) = violation if ocpp > iso*x (RV05 only, not used this time).
RULES = {
    "RV01": dict(cmd_topic="modules/iso15118_car/impl/ev/cmd/set_dc_params",
                 cmd_origin="ev_manager_1", cmd_path=["EvParameters", "target_current"],
                 measurand="Current.Import", tol=("pct", 0.10),
                 desc="CurrentDemandReq.EVTargetCurrent vs MeterValues.Current.Import"),
    "RV02": dict(cmd_topic="modules/iso15118_car/impl/ev/cmd/set_dc_params",
                 cmd_origin="ev_manager_1", cmd_path=["EvParameters", "target_voltage"],
                 measurand="Voltage", tol=("pct", 0.05),
                 desc="CurrentDemandReq.EVTargetVoltage vs MeterValues.Voltage"),
    "RV03": dict(cmd_topic="modules/iso15118_charger/impl/charger/cmd/update_dc_present_values",
                 cmd_origin="evse_manager_1", cmd_path=["present_voltage_current", "evse_present_voltage"],
                 measurand="Voltage", tol=("pct", 0.02),
                 desc="CurrentDemandRes.EVSEPresentVoltage vs MeterValues.Voltage"),
    "RV04": dict(cmd_topic="modules/iso15118_charger/impl/charger/cmd/update_dc_present_values",
                 cmd_origin="evse_manager_1", cmd_path=["present_voltage_current", "evse_present_current"],
                 measurand="Current.Import", tol=("pct", 0.02),
                 desc="CurrentDemandRes.EVSEPresentCurrent vs MeterValues.Current.Import"),
    "RV05": dict(cmd_topic="modules/iso15118_charger/impl/charger/cmd/set_powersupply_capabilities",
                 cmd_origin="evse_manager_1", cmd_path=["capabilities", "max_import_power_W"],
                 measurand="Power.Active.Import", tol=("le_mult", 1.05),
                 desc="ChargeParamDiscoveryRes.EVSEMaxPower vs MeterValues.Power.Active.Import"),
    "RV06": dict(cmd_topic="modules/iso15118_car/impl/ev/cmd/update_soc",
                 cmd_origin="ev_manager_1", cmd_path=["SoC"],
                 measurand="SoC", tol=("pct", 0.03),
                 desc="CurrentDemandReq.EVSOC vs MeterValues.SoC"),
}
UNAVAILABLE_RULES = {}


def get_path(d, path):
    for k in path:
        d = d[k]
    return d


def iso_ts_to_epoch(ts):
    # "2026-08-18T20:26:00+0000" / "...Z" / "...+00:00" -> epoch seconds
    # Python 3.10 fromisoformat cannot read offsets without a colon ("+0000"), so this needs a fix.
    from datetime import datetime
    ts = ts.replace("Z", "+00:00")
    if "+" not in ts[10:] and "-" not in ts[10:]:
        ts += "+00:00"
    elif ts[-5] in "+-" and ts[-4:].isdigit():
        ts = ts[:-2] + ":" + ts[-2:]
    return datetime.fromisoformat(ts).timestamp()


def py_log_ts_to_epoch(ts):
    # "2026-08-18 20:29:23,165" (CSMS own log timestamp, naive, treated as UTC)
    from datetime import datetime
    return datetime.strptime(ts, "%Y-%m-%d %H:%M:%S,%f").timestamp()


# ---- Step 1: read the file once and sort lines into ISO events / OCPP events ----------
def parse_file(path):
    iso_events = []   # (epoch, rv_id, value)
    ocpp_events = []  # (epoch, measurand, value, kind) kind: "meter" | "session_started" | "session_ended"

    cmd_index = {}  # topic -> [rv_ids...]
    for rid, r in RULES.items():
        cmd_index.setdefault(r["cmd_topic"], []).append(rid)

    with open(path, "r", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue

            # --- OCPP CSMS log line: "2026-08-18 20:29:23,165 [CSMS...] cp001: receive message [...]" ---
            if " [CSMS" in line and ("cp001: receive message [" in line or "cp001: send [" in line):
                try:
                    ts_str = line[:23]
                    epoch = py_log_ts_to_epoch(ts_str)
                    bracket = line.index("[", line.index("cp001:"))
                    frame = json.loads(line[bracket:])
                except Exception:
                    continue
                if len(frame) < 3:
                    continue
                # receive: [2, id, action, payload] - only TransactionEvent/MeterValues received by the CSMS are used
                # (the send-side CallResult has no meterValue)
                # csms_ocpp201.py sends meterValue embedded in TransactionEvent,
                # and eventType also gives session start/end markers.
                if frame[0] == 2 and len(frame) == 4 and frame[2] in ("TransactionEvent", "MeterValues"):
                    payload = frame[3]
                else:
                    continue
                event_type = payload.get("eventType")
                for mv in payload.get("meterValue", []):
                    try:
                        mv_epoch = iso_ts_to_epoch(mv["timestamp"])
                    except Exception:
                        mv_epoch = epoch
                    for sv in mv.get("sampledValue", []):
                        measurand = sv.get("measurand")
                        value = sv.get("value")
                        if measurand is None or value is None:
                            continue
                        context = sv.get("context", "")
                        ocpp_events.append((mv_epoch, measurand, float(value), "meter", context))
                if event_type == "Started":
                    # Session boundary marker. The RV01-04 carry-forward values (last_iso) are
                    # not touched here - negotiation-phase cmds such as set_dc_params
                    # occur before TransactionEvent(Started), so resetting here leaves a bug that
                    # erases the values just set for this session itself
                    # (issue confirmed empirically).
                    ocpp_events.append((epoch, None, None, "session_started", ""))
                elif event_type == "Ended":
                    # RV03/04 (streaming) values are reset here - if last_iso remains after a session
                    # ends, a new bug appears where it is wrongly compared with OCPP samples of a
                    # completely different later session (confirmed empirically: iso_val=0.0 being compared
                    # with measured voltage of a later session). RV01/02 (early) are meant to keep a fixed
                    # value for the whole session by design, so they are not cleared here.
                    ocpp_events.append((epoch, None, None, "session_ended", ""))
                continue

            # --- MQTT capture line: "<ts> <topic> <payload-json>" ---
            parts = line.split(" ", 2)
            if len(parts) != 3:
                continue
            ts_str, topic, payload_str = parts
            topic_suffix = topic.split("/", 1)[1] if "/" in topic else topic  # strip prefix ("everest" etc.)
            rids = cmd_index.get(topic_suffix)
            if not rids:
                continue
            try:
                payload = json.loads(payload_str)
            except Exception:
                continue
            data = payload.get("data", {})
            if payload.get("msg_type") != "Cmd":
                continue
            for rid in rids:
                r = RULES[rid]
                if data.get("origin") != r["cmd_origin"]:
                    continue
                try:
                    value = get_path(data["args"], r["cmd_path"])
                except (KeyError, TypeError):
                    continue
                try:
                    epoch = iso_ts_to_epoch(ts_str)
                except Exception:
                    continue
                iso_events.append((epoch, rid, float(value)))

    iso_events.sort(key=lambda e: e[0])
    ocpp_events.sort(key=lambda e: e[0])
    return iso_events, ocpp_events


# Zero-value snapshots at session boundaries when not actually charging (just before/after charging) - excluded
# from RV01-04 comparison. present_current=0 at this point is not "different from the negotiated value" but
# the natural state of "not flowing yet / anymore", so including it only produces false violations.
EDGE_CONTEXTS = {"Transaction.Begin", "Transaction.End"}

# Grace period for the DC ramp-up transient. Confirmed empirically: the sample 45 s after session start is
# in the transient, 9.3% off the target; from 105 s it has fully settled (exactly equal to the target).
# This was the cause of the background noise that leaked one case every time even in cycles without RV02/RV03 -
# samples within this time after session start are excluded from RV01-04 comparison.
GRACE_S = 100.0

# Tail grace period near session end. Confirmed empirically: all remaining RV02 noise was concentrated at
# 200-204 s after session start (= a few seconds before the next session starts) - false alarms from comparing
# the target value fixed at negotiation with the measured value that naturally tapers off just before the end.
# "Time left until the next session starts" is used as an approximation of the session end (the exact session
# end time is unknown, but ~2 s before the next session start is the teardown point, so this is close enough).
TAIL_GRACE_S = 15.0


# ---- Step 2: merge in time order, check each rule with carry-forward --------------
def check_violations(iso_events, ocpp_events, source_file):
    rows = []
    last_iso = {rid: None for rid in RULES}          # rid -> latest ISO value (not cleared at session boundaries either:
                                                       # negotiation cmds arrive before TransactionEvent(Started),
                                                       # so clearing here would drop the value just set.
                                                       # when a new session starts, that session's cmds soon update it naturally)
    session_start_epoch = None  # for grace period calculation

    import bisect
    session_starts = sorted(e[0] for e in ocpp_events if e[3] == "session_started")

    merged = [("iso", e) for e in iso_events] + [("ocpp", e) for e in ocpp_events]
    merged.sort(key=lambda x: x[1][0])

    for kind, ev in merged:
        if kind == "iso":
            epoch, rid, value = ev
            last_iso[rid] = value
            continue

        # kind == "ocpp"
        epoch, measurand, value, evkind, context = ev
        if evkind == "session_started":
            session_start_epoch = epoch
            continue
        if evkind == "session_ended":
            last_iso["RV03"] = None
            last_iso["RV04"] = None
            continue

        in_grace = session_start_epoch is not None and (epoch - session_start_epoch) < GRACE_S
        nxt_idx = bisect.bisect_right(session_starts, epoch)
        in_tail = nxt_idx < len(session_starts) and (session_starts[nxt_idx] - epoch) < TAIL_GRACE_S

        # RV01-04 check: carry-forward comparison for the rules matching the current measurand
        # (samples in session-boundary zero snapshots + ramp-up/near-end grace periods are excluded)
        if context not in EDGE_CONTEXTS and not in_grace and not in_tail:
            for rid, r in RULES.items():
                if r["measurand"] != measurand:
                    continue
                iso_val = last_iso[rid]
                if iso_val is None:
                    continue
                if iso_val == 0.0:
                    # 0.0 is a sentinel meaning "not charging yet / anymore" - the injector itself
                    # does not tamper when real_value<=0, so a real attack iso_val cannot be 0.
                    # This filters noise from comparing with initial values left right after
                    # session start/retry (issue confirmed empirically).
                    continue
                kind_, tol = r["tol"]
                if kind_ == "le_mult":
                    # RV05 only: violation if measured (value) > agreed upper limit (iso_val) x tol (one-sided)
                    diff_pct = (value / iso_val - 1.0) if iso_val else 0.0
                    verdict = value > iso_val * tol
                else:
                    diff = abs(iso_val - value)
                    base = value if value != 0 else iso_val
                    diff_pct = diff / base if base else 0.0
                    verdict = diff_pct > tol
                rows.append(dict(source=source_file, epoch=epoch, rv_id=rid,
                                  iso_val=iso_val, ocpp_val=value, diff_pct=round(diff_pct, 4),
                                  tolerance=tol, verdict=verdict))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logfiles", nargs="+")
    ap.add_argument("--out", default="violations.csv")
    args = ap.parse_args()

    all_rows = []
    for path in args.logfiles:
        print(f"[verify] parsing {path} ...", file=sys.stderr)
        iso_events, ocpp_events = parse_file(path)
        print(f"[verify]   iso_events={len(iso_events)} ocpp_meter_events={len(ocpp_events)}", file=sys.stderr)
        rows = check_violations(iso_events, ocpp_events, path)
        print(f"[verify]   checks={len(rows)} violations={sum(1 for r in rows if r['verdict'])}", file=sys.stderr)
        all_rows.extend(rows)

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["source", "epoch", "rv_id", "iso_val", "ocpp_val",
                                           "diff_pct", "tolerance", "verdict"])
        w.writeheader()
        for r in all_rows:
            w.writerow(r)

    print(f"\n=== Summary ===", file=sys.stderr)
    by_rule = {}
    for r in all_rows:
        by_rule.setdefault(r["rv_id"], [0, 0])
        by_rule[r["rv_id"]][0] += 1
        if r["verdict"]:
            by_rule[r["rv_id"]][1] += 1
    for rid in sorted(by_rule):
        total, viol = by_rule[rid]
        print(f"  {rid}: {viol}/{total} violations ({100*viol/total:.1f}%)" if total else f"  {rid}: 0 checks", file=sys.stderr)
    for rid, reason in UNAVAILABLE_RULES.items():
        print(f"  {rid}: not checkable - {reason}", file=sys.stderr)
    print(f"[verify] -> {args.out} ({len(all_rows)} rows)", file=sys.stderr)


if __name__ == "__main__":
    main()
