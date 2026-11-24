#!/usr/bin/env python3
"""A1-format feature extractor for the NORMAL control data (v0 90 + v2 75 =
165 sessions), so it can sit alongside a1_feature_extract.py's attack-data
output (a1_features_{iso,ocpp,combined}.csv, a1_meta.csv) with byte-identical
feature columns.

Does NOT re-derive any parsing/feature logic: imports build_iso_ocpp_features/
build_cross_features/session_windows/_write_csv directly from
a1_feature_extract.py, and RULES/parse_file/check_violations from
verify_rv_violations.py - same principle both of those modules already state
("reused, not re-derived"). This script only supplies a *different assembly*
step, because v0/v2 have no labels.csv/cycle_assignments.csv (no injection
ever happened) and two different raw-log layouts:

  v0 (5 round files, normal_20260811_<HHMM>.log): MQTT capture block (no
    per-line timestamp - `mosquitto_sub -v`, not `-F`) followed by an
    appended OCPP CSMS log block (has line timestamps). parse_file()'s OCPP
    branch works on this directly. Its MQTT branch, however, requires
    "<ts> <topic> <json>" (3 space-separated parts); v0's MQTT lines are
    "<topic> <json>" only (2 parts) since there is no per-line timestamp and
    the Cmd payloads themselves (set_dc_params/update_dc_present_values/
    update_soc/set_powersupply_capabilities) carry no internal timestamp
    field either - confirmed by inspection. parse_file() already silently
    skips such malformed lines (len(parts) != 3), so calling it on a v0
    round file yields correct ocpp_events but iso_events=[] - verified
    empirically (0 events, not a truncated/garbage count). This is a real
    data-collection gap, not a bug in this script: v0's ISO command-bus
    traffic cannot be placed on the epoch timeline at all, so
    iso_*/n_iso_*/xf_* columns for v0 sessions are correctly all-zero (the
    same "no events observed" default _stats([])/build_cross_features([])
    already produce for any session with no matching data) - NOT evidence
    that ISO-side values matched OCPP-side values, just "unmeasurable from
    this log format". See a1_meta_normal.csv's `iso_data_available` column
    (0 for all v0 rows, 1 for all v2 rows) - this extra column is added to
    the meta table ONLY (never to the 3 feature tables, to keep their
    columns identical to the attack-data ones).

  v2 (session_metadata.csv-listed per-session log files, `-F` ISO8601
    line timestamps - matches parse_file()'s MQTT branch exactly, confirmed
    895 real iso_events e.g. RV01=16.0 for the I16A session) + one shared
    _csms_v2.log carrying the OCPP CSMS lines for ALL v2 sessions (parse_file
    on it alone gives correct ocpp_events, 0 iso_events). Windows are
    anchored on each session's own txid (read from that session's own
    "var/ocpp_transaction_event" topic - the same technique already used for
    the RT05/RT01_04_08 v2 re-verification), not on ordinal file position,
    because _csms_v2.log's own Started-marker count (79) is a few more than
    75: a handful of pre-batch dry-run/test sessions were run against the
    same never-restarted CSMS earlier that day and are still in the log.
    Anchoring by txid means those extra markers can only ever serve as
    (harmless, correctly-excluding) window boundaries, never get mistaken
    for one of the 75 real sessions.

Usage:
  python3 a1_feature_extract_normal.py --out-dir /some/writable/dir
"""
import argparse
import bisect
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
add_path("A1/rules")
from a1_feature_extract import (  # noqa: E402  (reused, not re-derived)
    build_iso_ocpp_features,
    build_cross_features,
    session_windows,
    _write_csv,
    LAYER,
)
from verify_rv_violations import parse_file, check_violations  # noqa: E402

NORMAL_DIR = os.path.join(DATA_ROOT, "normal")
V0_GLOB = os.path.join(NORMAL_DIR, "normal_20260811_*.log")
V2_DIR = os.path.join(NORMAL_DIR, "normal_v2_20260818")
V2_CSMS = os.path.join(DATA_ROOT, "normal", "_csms_v2.log")


def build_v0_rows(start_index):
    """One (rows_iso, rows_ocpp, rows_combined, rows_meta) tuple per v0
    session, in the same chronological order as normal_20260811_metadata.csv
    (round files in filename order, sessions within a round in start-time
    order - both already guaranteed by session_windows()'s own sort)."""
    rows_iso, rows_ocpp, rows_combined, rows_meta = [], [], [], []
    i = start_index
    for path in sorted(glob.glob(V0_GLOB)):
        round_tag = os.path.basename(path).replace("normal_20260811_", "").replace(".log", "")
        iso_events, ocpp_events = parse_file(path)
        violation_rows = check_violations(iso_events, ocpp_events, path)  # [] (no iso_events for v0)
        windows = session_windows(ocpp_events)
        for cyc, window in enumerate(windows, start=1):
            feat_iso, feat_ocpp = build_iso_ocpp_features(iso_events, ocpp_events, window)
            feat_cross = build_cross_features(violation_rows, window)
            session_id = f"v0_{i:03d}_{round_tag}"
            meta = {
                "session_id": session_id, "rv": "", "label": 0,
                "attack_type": "normal", "round": round_tag, "cycle": cyc,
                "window_start": window[0], "window_end": window[1],
                "source_file": path, "label_audit_rv": "", "label_audit_detail": "",
                "label_audit_match": "", "iso_data_available": 0,
            }
            rows_iso.append({"session_id": session_id, **feat_iso})
            rows_ocpp.append({"session_id": session_id, **feat_ocpp})
            rows_combined.append({"session_id": session_id, **feat_iso, **feat_ocpp, **feat_cross})
            rows_meta.append(meta)
            i += 1
    return rows_iso, rows_ocpp, rows_combined, rows_meta


def _session_txid(v2_logfile):
    """First transaction_id announced on this v2 session's own
    'var/ocpp_transaction_event' topic (same technique as the RT05/RT01_04_08
    v2 re-verification)."""
    with open(v2_logfile, errors="replace") as f:
        for line in f:
            if "var/ocpp_transaction_event " in line and '"transaction_id"' in line:
                j = line.find("{")
                try:
                    d = json.loads(line[j:])
                    txid = d.get("data", {}).get("data", {}).get("transaction_id")
                    if txid:
                        return txid
                except Exception:
                    continue
    return None


def _txid_start_epochs(csms_v2_path):
    """txid -> epoch of that txid's own OCPP TransactionEvent(Started), by
    re-parsing _csms_v2.log's raw CSMS lines directly (parse_file()'s
    ocpp_events tuples don't carry txid, only kind="session_started")."""
    import re as _re
    from datetime import datetime as _dt
    out = {}
    with open(csms_v2_path, errors="replace") as f:
        for line in f:
            if " [CSMS" not in line or "cp001: receive message [" not in line:
                continue
            m = _re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3})", line)
            if not m:
                continue
            i = line.find('"TransactionEvent",')
            if i < 0:
                continue
            pl = line[i + len('"TransactionEvent",'):].rstrip()
            if pl.endswith("]"):
                pl = pl[:-1]
            try:
                te = json.loads(pl)
            except Exception:
                continue
            if te.get("eventType") != "Started":
                continue
            txid = (te.get("transactionInfo") or {}).get("transactionId")
            if not txid or txid in out:
                continue
            out[txid] = _dt.strptime(m.group(1), "%Y-%m-%d %H:%M:%S,%f").timestamp()
    return out


def build_v2_rows(start_index):
    rows_iso, rows_ocpp, rows_combined, rows_meta = [], [], [], []

    _, ocpp_events = parse_file(V2_CSMS)  # global v2 OCPP events (meter + session markers)
    all_starts = sorted(e[0] for e in ocpp_events if e[3] == "session_started")
    txid_start = _txid_start_epochs(V2_CSMS)

    v2_files = sorted(glob.glob(os.path.join(V2_DIR, "*.log")))
    all_iso_events = []
    per_file_txid = {}
    for path in v2_files:
        iso_ev, _ = parse_file(path)
        all_iso_events.extend(iso_ev)
        per_file_txid[path] = _session_txid(path)
    all_iso_events.sort(key=lambda e: e[0])

    violation_rows = check_violations(all_iso_events, ocpp_events, V2_CSMS)

    i = start_index
    unmatched = []
    for path in v2_files:
        txid = per_file_txid[path]
        t0 = txid_start.get(txid) if txid else None
        if t0 is None:
            unmatched.append(path)
            continue
        idx = bisect.bisect_right(all_starts, t0)
        t1 = all_starts[idx] if idx < len(all_starts) else None
        window = (t0, t1)

        feat_iso, feat_ocpp = build_iso_ocpp_features(all_iso_events, ocpp_events, window)
        feat_cross = build_cross_features(violation_rows, window)
        session_id = f"v2_{i:03d}_{os.path.basename(path).replace('.log', '')}"
        meta = {
            "session_id": session_id, "rv": "", "label": 0,
            "attack_type": "normal", "round": "v2", "cycle": i - start_index + 1,
            "window_start": window[0], "window_end": window[1],
            "source_file": path, "label_audit_rv": "", "label_audit_detail": "",
            "label_audit_match": "", "iso_data_available": 1,
        }
        rows_iso.append({"session_id": session_id, **feat_iso})
        rows_ocpp.append({"session_id": session_id, **feat_ocpp})
        rows_combined.append({"session_id": session_id, **feat_iso, **feat_ocpp, **feat_cross})
        rows_meta.append(meta)
        i += 1

    if unmatched:
        print(f"[a1_feature_extract_normal][WARN] {len(unmatched)} v2 session file(s) had no "
              f"resolvable txid, skipped: {unmatched}", file=sys.stderr)
    return rows_iso, rows_ocpp, rows_combined, rows_meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=None, help="dir to write the 4 CSVs into (default: RESULTS_ROOT/A1/normal)")
    args = ap.parse_args()
    args.out_dir = args.out_dir or results_dir("A1", "normal")
    os.makedirs(args.out_dir, exist_ok=True)

    v0 = build_v0_rows(start_index=0)
    v2 = build_v2_rows(start_index=len(v0[0]))
    rows_iso = v0[0] + v2[0]
    rows_ocpp = v0[1] + v2[1]
    rows_combined = v0[2] + v2[2]
    rows_meta = v0[3] + v2[3]

    _write_csv(os.path.join(args.out_dir, "a1_features_iso_normal.csv"), rows_iso)
    _write_csv(os.path.join(args.out_dir, "a1_features_ocpp_normal.csv"), rows_ocpp)
    _write_csv(os.path.join(args.out_dir, "a1_features_combined_normal.csv"), rows_combined)
    _write_csv(os.path.join(args.out_dir, "a1_meta_normal.csv"), rows_meta)

    n_a = sum(1 for v in LAYER.values() if v == "A")
    n_b = sum(1 for v in LAYER.values() if v == "B")
    print(f"sessions: {len(rows_meta)}  (v0={len(v0[3])}, v2={len(v2[3])})  |  "
          f"ISO cols: {len(rows_iso[0]) - 1 if rows_iso else 0}"
          f"  |  OCPP cols: {len(rows_ocpp[0]) - 1 if rows_ocpp else 0}"
          f"  |  combined cols: {len(rows_combined[0]) - 1 if rows_combined else 0}"
          f"  (A={n_a}, B={n_b})")
    print(f"wrote -> {args.out_dir}/a1_features_{{iso,ocpp,combined}}_normal.csv, a1_meta_normal.csv")


if __name__ == "__main__":
    main()
