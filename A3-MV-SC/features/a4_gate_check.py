#!/usr/bin/env python3
"""Automatic 10-session integrity gate for the A4-MV+A4-SV full collection.

Checks G-1..G-5 (see A4MV_progress_log.md "prompt 3") against the sessions
with seq in [chunk_start, chunk_end] in OUT_DIR. Exits 0 (PASS) or 1 (FAIL)
and prints a per-session and summary report to stdout; a4_full_collect.sh
calls this after every 10 sessions and stops the whole collection on a
non-zero exit.

Tolerances are deliberately generous (this is a regression gate against the
already-validated injection mechanism - see the two pilot rounds in
A4MV_progress_log.md - not a from-scratch statistical test): float/sampling
noise in this SIL was consistently <0.2% in prior pilots, so anything above
a couple of percent is a real problem, not noise.
"""
import csv
import glob
import json
import os
import re
from datetime import datetime, timezone
import sys

CURRENT_TOL_REL = 0.03       # 3% relative tolerance on current/power comparisons
ENERGY_RATIO_TOL_REL = 0.03  # 3% relative tolerance on OCPP-energy / ISO-energy vs scale
SOC_TOL_PP = 0.6             # percentage points, OCPP-vs-ISO offset comparisons (tight -
                              # the exact-match property is real, seen precisely across all
                              # pilots, so keep this tight enough to still catch a real leak)
SOC_STARTUP_TOL_PP = 2.0     # separate, looser tolerance for the ISO-SoC-vs-planned-initial
                              # floor check only - a session's first SoC tick can undershoot
                              # the rounded initial_soc by ~1pp before settling (benign SIL
                              # startup transient, confirmed against raw logs: 38.0 then 39.0
                              # for a planned/rounded initial_soc of 39 - nowhere near the -12pp
                              # an actual offset leak would produce), so this must stay well
                              # below the smallest attack offset magnitude (5pp) or it would
                              # stop being able to catch a real one.
RV06_THRESHOLD_PP = 3.0
GLOBAL_CURRENT_RANGE = (6.0, 25.0)
GLOBAL_CAPACITY_RANGE = (1000.0, 18000.0)
GLOBAL_INIT_SOC_RANGE = (20.0, 55.0)
GLOBAL_TARGET_SOC_RANGE = (60.0, 95.0)


def load_metadata(out_dir):
    path = os.path.join(out_dir, "session_metadata.csv")
    rows = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            rows[row["session_id"]] = row
    return rows


def find_chunk_sessions(out_dir, chunk_start, chunk_end):
    sessions = []
    for path in sorted(glob.glob(os.path.join(out_dir, "a4full_*.log"))):
        base = os.path.basename(path)
        if base.endswith("_ocpp.log"):
            continue
        m = re.match(r"a4full_(\d+)_(.+)\.log$", base)
        if not m:
            continue
        seq = int(m.group(1))
        if chunk_start <= seq <= chunk_end:
            session_id = m.group(2)
            ocpp_path = os.path.join(out_dir, f"a4full_{m.group(1)}_{session_id}_ocpp.log")
            sessions.append((seq, session_id, path, ocpp_path))
    return sessions


def parse_manager_log_values(path, pattern):
    """Extract all float values for a given jq-ish key pattern from the raw
    manager MQTT dump (grep+regex based, same technique used interactively
    throughout this whole investigation)."""
    vals = []
    with open(path, "r", errors="ignore") as f:
        for line in f:
            for m in re.finditer(pattern, line):
                try:
                    vals.append(float(m.group(1)))
                except ValueError:
                    pass
    return vals


def iso_present_current(manager_log_path):
    return parse_manager_log_values(
        manager_log_path, r'"present_voltage_current":\{"evse_present_current":([0-9.]+)')


def iso_meterinfo_current(manager_log_path):
    return parse_manager_log_values(
        manager_log_path, r'"current_A":\{"DC":([0-9.]+)')


def iso_meterinfo_energy(manager_log_path):
    return parse_manager_log_values(
        manager_log_path, r'"energy_Wh_import":\{"total":([0-9.]+)')


def iso_ev_ress_soc(manager_log_path):
    return parse_manager_log_values(manager_log_path, r'"dc_ev_ress_soc":([0-9.]+)')


def _parse_ts(s):
    s = s.strip()
    try:
        if s.endswith("Z"):
            return datetime.fromisoformat(s[:-1] + "+00:00")
        # manager log format: 2026-09-15T07:08:19+0000 (no colon in offset)
        return datetime.strptime(s, "%Y-%m-%dT%H:%M:%S%z")
    except ValueError:
        return None


def iso_ev_ress_soc_timestamped(manager_log_path):
    """Same values as iso_ev_ress_soc() but paired with the line's own
    timestamp. dc_ev_status only publishes on-change (sparse - sometimes
    just once or twice per whole session), so "the last value in the log"
    is NOT the same as "the value at the moment OCPP's single SoC sample
    was taken" - this pairing is what makes a correct G-2/G-3 comparison
    possible instead of comparing two values from different points in time."""
    out = []
    pat = re.compile(r'"dc_ev_ress_soc":([0-9.]+)')
    with open(manager_log_path, "r", errors="ignore") as f:
        for line in f:
            m = pat.search(line)
            if not m:
                continue
            ts_str = line.split(" ", 1)[0]
            ts = _parse_ts(ts_str)
            if ts is not None:
                out.append((ts, float(m.group(1))))
    return out


def soc_at_or_before(timestamped_vals, target_ts):
    """Nearest ISO SoC sample at-or-before target_ts; falls back to the
    earliest sample if target_ts precedes everything (shouldn't happen in
    practice but keeps this from throwing on an edge case)."""
    if not timestamped_vals or target_ts is None:
        return None
    candidates = [v for ts, v in timestamped_vals if ts <= target_ts]
    if candidates:
        return candidates[-1]
    return timestamped_vals[0][1]


def parse_ocpp_transaction_events(ocpp_log_path):
    if not os.path.exists(ocpp_log_path):
        return None
    txt = open(ocpp_log_path, "r", errors="ignore").read()
    blocks = re.findall(r'ChargePoint>CentralSystem TransactionEvent \n(\[.*?\n\])\n', txt, re.S)
    events = []
    for b in blocks:
        try:
            arr = json.loads(b)
        except Exception:
            continue
        payload = arr[3]
        et = payload.get("eventType")
        samples = []
        for mv in payload.get("meterValue", []):
            ts = mv.get("timestamp")
            for sv in mv.get("sampledValue", []):
                samples.append((sv.get("measurand"), sv.get("context"), sv.get("value"), ts))
        events.append((et, samples))
    return events


def outbound_message_count(ocpp_log_path):
    if not os.path.exists(ocpp_log_path):
        return None
    with open(ocpp_log_path, "r", errors="ignore") as f:
        return sum(1 for line in f if "ChargePoint>CentralSystem" in line)


def near(a, b, rel_tol):
    if b == 0:
        return abs(a - b) < 1e-6
    return abs(a - b) / abs(b) <= rel_tol


def check_session(seq, session_id, manager_log, ocpp_log, meta):
    """Returns (ok: bool, notes: list[str])."""
    notes = []
    ok = True
    label = meta["label"]
    scale = float(meta["scale"])
    # a4mv_gen_session_config.py rounds dc_target_current/soc to the nearest
    # integer at config-write time (EvManager's manifest declares them
    # `type: integer` - a hard module-schema constraint, not our choice; see
    # a4_full_plan.py's docstring history). The PLANNED float value (e.g.
    # 8.305A) is therefore never what the session actually ran at (8A) - the
    # gate must compare against the rounded value or it flags a false
    # positive purely from its own float/int mismatch, not a real scaling bug.
    target_current = round(float(meta["target_current_A"]))
    init_soc = round(float(meta["initial_soc"]))

    events = parse_ocpp_transaction_events(ocpp_log)
    if events is None:
        return False, [f"seq={seq} {session_id}: missing OCPP raw log {ocpp_log}"]

    # G-4: structural. Expect Started + >=1 Updated + Ended (>=3 total,
    # observed max 5 in pilots); BootNotification/StatusNotification
    # jitter (1 vs 2) already established as benign, not checked here.
    event_types = [e[0] for e in events]
    n_events = len(events)
    if n_events < 2 or "Started" not in event_types or "Ended" not in event_types:
        ok = False
        notes.append(f"seq={seq} {session_id}: G-4 FAIL structural - events={event_types}")

    # Gather OCPP-side sampled values across all events/samples in this session.
    ocpp_current = []
    ocpp_power = []
    ocpp_energy = []
    ocpp_voltage = []
    ocpp_soc = []
    for et, samples in events:
        for measurand, context, value, ts in samples:
            if value is None:
                continue
            if measurand == "Current.Import":
                ocpp_current.append(value)
            elif measurand == "Power.Active.Import":
                ocpp_power.append(value)
            elif measurand == "Energy.Active.Import.Register":
                ocpp_energy.append((context, value))
            elif measurand == "Voltage":
                if value > 200:  # exclude the legitimate 0V pre-charge idle sample
                    ocpp_voltage.append(value)
            elif measurand == "SoC":
                ocpp_soc.append((ts, value))

    iso_cur = [v for v in iso_present_current(manager_log) if v > 0.5]
    iso_mi_cur = [v for v in iso_meterinfo_current(manager_log) if v > 0.5]
    iso_energy_vals = iso_meterinfo_energy(manager_log)
    iso_final_energy = max(iso_energy_vals) if iso_energy_vals else None
    iso_soc_vals = iso_ev_ress_soc(manager_log)
    iso_soc_ts = iso_ev_ress_soc_timestamped(manager_log)

    if label == "1":  # A4-MV
        # G-1: ISO must be genuine (unscaled) on BOTH present-current and
        # MeterInfo current - this is exactly the A-1 leak this whole
        # architecture change was for.
        for name, vals in (("EVSEPresentCurrent", iso_cur), ("MeterInfo.current_A", iso_mi_cur)):
            if not vals:
                ok = False
                notes.append(f"seq={seq} {session_id}: G-1 FAIL no ISO {name} samples")
                continue
            steady = [v for v in vals if near(v, target_current, 0.15)]
            if not steady:
                ok = False
                notes.append(f"seq={seq} {session_id}: G-1 FAIL ISO {name} never near target "
                             f"({target_current}A), sample={vals[:5]}")
            elif not near(sum(steady) / len(steady), target_current, CURRENT_TOL_REL):
                ok = False
                notes.append(f"seq={seq} {session_id}: G-1 FAIL ISO {name} mean="
                             f"{sum(steady)/len(steady):.3f} != target {target_current}")

        # G-2/G-3: OCPP Current/Power scaled by k; Voltage untouched;
        # Energy final value = k * ISO final value (RV04-style gap present).
        ocpp_steady_cur = [v for v in ocpp_current if v > 0.3]
        if not ocpp_steady_cur:
            ok = False
            notes.append(f"seq={seq} {session_id}: G-2 FAIL no OCPP Current.Import samples")
        else:
            mean_ocpp_cur = sum(ocpp_steady_cur) / len(ocpp_steady_cur)
            expected = target_current * scale
            if not near(mean_ocpp_cur, expected, CURRENT_TOL_REL):
                ok = False
                notes.append(f"seq={seq} {session_id}: G-2 FAIL OCPP Current mean="
                             f"{mean_ocpp_cur:.3f} expected~{expected:.3f} (k={scale})")
            gap = (target_current - mean_ocpp_cur) / target_current if target_current else 0
            notes.append(f"seq={seq} {session_id}: G-3 RV04 gap={gap:.3f} (expected~{1-scale:.3f})")

        if iso_final_energy and ocpp_energy:
            ocpp_final_energy = max(v for _, v in ocpp_energy)
            expected_e = iso_final_energy * scale
            if not near(ocpp_final_energy, expected_e, ENERGY_RATIO_TOL_REL):
                ok = False
                notes.append(f"seq={seq} {session_id}: G-2 FAIL OCPP final Energy="
                             f"{ocpp_final_energy:.2f} expected~{expected_e:.2f} "
                             f"(ISO={iso_final_energy:.2f}, k={scale})")

        if ocpp_voltage:
            mean_v = sum(ocpp_voltage) / len(ocpp_voltage)
            if mean_v < 350:  # SIL nominal ~400V; scaled-by-k would sit well below this
                ok = False
                notes.append(f"seq={seq} {session_id}: G-2 FAIL Voltage looks scaled, mean={mean_v:.1f}")

    elif label == "2":  # A4-SV
        # G-1: ISO SoC must never show evidence of the (always-negative)
        # offset - since true SoC only increases, ISO SoC dropping below
        # the session's own initial_soc would be the tell.
        if iso_soc_vals:
            min_iso_soc = min(iso_soc_vals)
            if min_iso_soc < init_soc - SOC_STARTUP_TOL_PP:
                ok = False
                notes.append(f"seq={seq} {session_id}: G-1 FAIL ISO SoC dropped below "
                             f"initial ({min_iso_soc} < {init_soc})")
        # G-2/G-3: OCPP SoC = ISO SoC + offset (RV06 gap = |offset|), OCPP
        # current/power/energy untouched (scale for SV rows is the offset,
        # not a multiplier - the "true" comparison is scale=0 i.e. no MV
        # scaling at all).
        if ocpp_soc and iso_soc_ts:
            ocpp_ts_str, ocpp_soc_val = ocpp_soc[-1]
            iso_soc_ref = soc_at_or_before(iso_soc_ts, _parse_ts(ocpp_ts_str)) if ocpp_ts_str else iso_soc_ts[-1][1]
            if iso_soc_ref is None:
                iso_soc_ref = iso_soc_ts[-1][1]
            gap = ocpp_soc_val - iso_soc_ref
            if abs(gap - scale) > SOC_TOL_PP:
                ok = False
                notes.append(f"seq={seq} {session_id}: G-2 FAIL OCPP SoC={ocpp_soc_val} "
                             f"ISO SoC={iso_soc_ref} gap={gap:.2f} expected offset={scale}")
            if abs(gap) < RV06_THRESHOLD_PP:
                ok = False
                notes.append(f"seq={seq} {session_id}: G-3 FAIL RV06 gap={gap:.2f} "
                             f"does not exceed {RV06_THRESHOLD_PP}pp threshold")
            else:
                notes.append(f"seq={seq} {session_id}: G-3 RV06 gap={gap:.2f} (offset={scale})")
        else:
            notes.append(f"seq={seq} {session_id}: (no OCPP SoC sample this session - "
                          f"session too short, same as pilot seq6 - not a failure by itself)")

        if ocpp_steady_cur := [v for v in ocpp_current if v > 0.3]:
            mean_ocpp_cur = sum(ocpp_steady_cur) / len(ocpp_steady_cur)
            if not near(mean_ocpp_cur, target_current, CURRENT_TOL_REL):
                ok = False
                notes.append(f"seq={seq} {session_id}: G-2 FAIL SV session's OCPP Current "
                             f"scaled?! mean={mean_ocpp_cur:.3f} target={target_current}")

    else:  # label 0, normal
        # G-1/G-2 for normal: ISO and OCPP should agree (scale=1, offset=0).
        if iso_cur and (ocpp_steady_cur := [v for v in ocpp_current if v > 0.3]):
            mean_iso = sum(v for v in iso_cur if near(v, target_current, 0.15)) / \
                max(1, len([v for v in iso_cur if near(v, target_current, 0.15)]))
            mean_ocpp = sum(ocpp_steady_cur) / len(ocpp_steady_cur)
            if not near(mean_ocpp, mean_iso, CURRENT_TOL_REL):
                ok = False
                notes.append(f"seq={seq} {session_id}: G-2 FAIL normal session ISO/OCPP "
                             f"current mismatch iso={mean_iso:.3f} ocpp={mean_ocpp:.3f}")
        if ocpp_soc and iso_soc_ts:
            ocpp_ts_str, ocpp_soc_val = ocpp_soc[-1]
            iso_soc_ref = soc_at_or_before(iso_soc_ts, _parse_ts(ocpp_ts_str)) if ocpp_ts_str else iso_soc_ts[-1][1]
            if iso_soc_ref is None:
                iso_soc_ref = iso_soc_ts[-1][1]
            gap = ocpp_soc_val - iso_soc_ref
            if abs(gap) > SOC_TOL_PP:
                ok = False
                notes.append(f"seq={seq} {session_id}: G-1 FAIL normal session SoC gap={gap:.2f}")

    # G-5 lite: physical params must fall inside the globally configured
    # ranges regardless of label (catches generator/env-var wiring bugs,
    # not a statistical distribution test - see module docstring).
    cap = float(meta["capacity_wh"])
    tgt_soc = float(meta["target_soc"])
    for name, val, rng in (
        ("target_current_A", target_current, GLOBAL_CURRENT_RANGE),
        ("capacity_wh", cap, GLOBAL_CAPACITY_RANGE),
        ("initial_soc", init_soc, GLOBAL_INIT_SOC_RANGE),
        ("target_soc", tgt_soc, GLOBAL_TARGET_SOC_RANGE),
    ):
        if not (rng[0] - 1e-6 <= val <= rng[1] + 1e-6):
            ok = False
            notes.append(f"seq={seq} {session_id}: G-5 FAIL {name}={val} outside {rng}")

    msg_count = outbound_message_count(ocpp_log)
    if msg_count is not None and not (8 <= msg_count <= 14):
        ok = False
        notes.append(f"seq={seq} {session_id}: G-4 FAIL outbound message count={msg_count} "
                      f"outside sane range [8,14]")

    return ok, notes


def main():
    out_dir, chunk_start, chunk_end = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    meta = load_metadata(out_dir)
    sessions = find_chunk_sessions(out_dir, chunk_start, chunk_end)

    if not sessions:
        print(f"GATE ERROR: no sessions found for range {chunk_start}..{chunk_end} in {out_dir}")
        sys.exit(1)

    all_ok = True
    all_notes = []
    label_counts = {"0": 0, "1": 0, "2": 0}
    for seq, session_id, manager_log, ocpp_log in sessions:
        m = meta.get(session_id)
        if m is None:
            all_ok = False
            all_notes.append(f"seq={seq} {session_id}: no metadata row found")
            continue
        label_counts[m["label"]] = label_counts.get(m["label"], 0) + 1
        ok, notes = check_session(seq, session_id, manager_log, ocpp_log, m)
        all_notes.extend(notes)
        if not ok:
            all_ok = False

    for n in all_notes:
        print(n)
    summary = (f"chunk {chunk_start}..{chunk_end}: n={len(sessions)} labels={label_counts} "
               f"result={'PASS' if all_ok else 'FAIL'}")
    print(summary)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
