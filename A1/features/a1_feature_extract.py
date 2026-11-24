#!/usr/bin/env python3
"""A1 session-level feature extractor.

Structure modeled on A4's baseline/feature_extract.py (3-layer design: A=log
statistics, B=rule-continuous cross features, C=excluded/meta-only), adapted
for A1 (RV01-06 ISO15118-side MQTT value tampering, see Attack/A1/README /
a1_mqtt_inject.py). A4's baseline/ lives on a different branch (baseline_model)
with no everest-core/config overlap with A1_Attack, so its helper functions
are not import-reusable here; this script re-derives the SAME A/B/C philosophy
standalone. Low-level parsing, however, is NOT re-derived: it imports directly
from Attack/A1/verify_rv_violations.py (RULES/get_path/iso_ts_to_epoch/
py_log_ts_to_epoch/parse_file/check_violations/GRACE_S/TAIL_GRACE_S/
EDGE_CONTEXTS), which already parses this exact log format correctly and has
the ramp-up/tail/edge noise sources worked out empirically ("issue confirmed
empirically" comments in that file). Re-deriving that parsing here would risk
silently reintroducing the same false positives that file already fixed.

Session boundaries: unlike A4 (session_id = OCPP transactionId, directly in
inject_labels.csv), A1's labels.csv session_id is a1_mqtt_inject.py's own
internal uuid, unrelated to the OCPP transactionId, and cycle_assignments.csv
records the *planned* RV per sequential cycle (round,cycle order). Sessions
are therefore correlated ORDINALLY: the Nth session window in a round log
(bounded by consecutive session_started markers from parse_file(), matching
collect_attack_vm.sh's OCPP TransactionEvent(Started) stream) is assumed to
correspond to the Nth cycle_assignments.csv row for that data dir - exact
under normal operation since collect_attack_vm.sh runs sessions strictly one
at a time (kill_manager() between cycles, never overlapping). labels.csv rows
falling inside a session's time window are joined as an independent audit
cross-check (their rv_id should match the assigned rv - mismatches are
flagged, not silently swallowed).

Outputs (three feature tables + one meta table, one row per session each):
  a1_features_iso.csv       - ISO15118-channel-only features (A-layer, ISO)
  a1_features_ocpp.csv      - OCPP-channel-only features (A-layer, OCPP)
  a1_features_combined.csv  - ISO + OCPP + cross (B-layer request/report-vs-
                               actual diff for RV01-06)
  a1_meta.csv               - session_id, rv, label, attack_type, round,
                               cycle, window start/end, label-audit fields
                               (session_id/rv_id/orig_txid strings excluded
                               from the three feature tables - meta only)

Core cross feature (why this script exists): for RV02 (EVTargetVoltage),
RV04 (EVSEPresentCurrent), RV06 (EVSOC) - the three RVs actually collected in
the running A1 batches - session-level request/reported-vs-actual diff:
    xf_RV02_diff_mean = ISO target_voltage(request)  - OCPP Voltage(actual)
    xf_RV04_diff_mean = ISO evse_present_current(rpt)- OCPP Current.Import(actual)
    xf_RV06_diff_mean = ISO SoC(reported)            - OCPP SoC(actual)
RV01/RV03 (symmetric counterparts of RV04/RV02 - EV-requested current vs
EVSE-reported voltage) get the same treatment for completeness, since the
underlying computation is identical. RV05 (max power *capability*, not an
instantaneous quantity) has no matching *_diff_mean here - see the RV05 note
below; only its ISO-side descriptive stats are produced.

Continuous, no 0/1 verdicts (B-layer philosophy, same as A4's
rv04_iso_ocpp_ratio_med/std) - though check_violations()'s underlying
per-sample comparison IS binary, this script aggregates it into a session
fraction (xf_<rv>_violation_rate, 0..1), which is itself a continuous
statistic, analogous to A4's rt07_residual_frac.

Usage:
  python3 a1_feature_extract.py --data-dir $PRDC_DATA/A1/a1_batch1
  python3 a1_feature_extract.py --data-dir /workspace/data/a1_attack --out-dir /tmp/a1_smoke_out
"""
import argparse
import bisect
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
add_path("A1/rules")
from verify_rv_violations import (  # noqa: E402  (reused, not re-derived - see module docstring)
    RULES,
    GRACE_S,
    TAIL_GRACE_S,
    EDGE_CONTEXTS,
    iso_ts_to_epoch,
    parse_file,
    check_violations,
)

# RULES[rid]["measurand"] already gives the OCPP counterpart for every RV.
# RV05 has no *_diff_mean (see module docstring): its tol kind is "le_mult"
# (one-sided "reported cap must not be exceeded", not a two-sided value
# comparison), so it is excluded from the symmetric request/actual diff set
# below but still gets ISO-side descriptive stats like every other RV.
XF_RVS = [rid for rid in RULES if RULES[rid]["tol"][0] != "le_mult"]  # RV01,RV02,RV03,RV04,RV06
PRIMARY_XF_RVS = {"RV02", "RV04", "RV06"}  # explicitly requested; RV01/RV03 are the bonus symmetric pair

LAYER = {}  # column name -> "A"/"B", populated as columns are computed (mirrors A4's LAYER dict)


# ----------------------------------------------------------------------------
# stats helpers (same shape as A4's baseline/feature_extract.py _stats/_gap_stats,
# re-derived here in numpy since A4's copy is not import-reachable - see docstring)

def _stats(vals, prefix, out, layer="A"):
    a = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
    for k in ("mean", "std", "min", "max"):
        out[f"{prefix}_{k}"] = float(getattr(np, k)(a)) if a.size else 0.0
        LAYER[f"{prefix}_{k}"] = layer
    if a.size >= 2:
        x = np.arange(a.size, dtype=float)
        out[f"{prefix}_slope"] = float(np.polyfit(x, a, 1)[0])
    else:
        out[f"{prefix}_slope"] = 0.0
    LAYER[f"{prefix}_slope"] = layer


def _gap_stats(ts_list, prefix, out, layer="A"):
    t = np.asarray(sorted(x for x in ts_list if x is not None), dtype=float)
    if t.size >= 2:
        g = np.diff(t)
        out[f"{prefix}_gap_mean"] = float(np.mean(g))
        out[f"{prefix}_gap_std"] = float(np.std(g))
        out[f"{prefix}_gap_max"] = float(np.max(g))
    else:
        out[f"{prefix}_gap_mean"] = out[f"{prefix}_gap_std"] = out[f"{prefix}_gap_max"] = 0.0
    for k in ("gap_mean", "gap_std", "gap_max"):
        LAYER[f"{prefix}_{k}"] = layer


def _median(vals):
    a = [v for v in vals if v is not None and np.isfinite(v)]
    return float(np.median(a)) if a else 0.0


# ----------------------------------------------------------------------------
# session windowing (Started-to-next-Started, same "start_i to start_{i+1}"
# convention as A4's _sessions_from_multisession_file)

def session_windows(ocpp_events):
    """[(t0, t1_or_None), ...] from parse_file()'s session_started markers."""
    starts = sorted(e[0] for e in ocpp_events if e[3] == "session_started")
    return [(t0, starts[i + 1] if i + 1 < len(starts) else None) for i, t0 in enumerate(starts)]


def _in_window(epoch, window):
    t0, t1 = window
    return t0 <= epoch and (t1 is None or epoch < t1)


# a1_mqtt_inject.py's "early" RVs fire before this session's own OCPP
# session_started marker reaches the CSMS (SLAC/negotiation delay - same
# phenomenon _LABEL_AUDIT_PRE_BUFFER_S was added for below). Measured gap
# (session_started epoch - actual iso event epoch) across both collected
# batches: RV01/02/05 up to 3.35s, RV06 up to 1.8s. Left uncorrected, plain
# Started-to-next-Started windows (session_windows() above) attribute these
# events to the PRECEDING session instead - confirmed 0/15 RV02 sessions
# ever captured their own injected value before this fix (all read the
# untouched original 400V from natural pre-window traffic, since the
# injected 460V landed a few seconds before this session's window opened).
# Fix: shift BOTH a window's start and its end back by the same buffer when
# filtering iso-side events/rows only (ocpp_events keep the true, unshifted
# window - OCPP timestamps do align to the OCPP marker, no leak there).
# Shifting start and end equally keeps windows a clean non-overlapping
# partition (window i's shifted end == window i+1's shifted start), so this
# reattributes each early event to the right session without double-counting
# or dropping anything at the join.
_ISO_PRE_BUFFER_S = 5.0


def _iso_window(window):
    t0, t1 = window
    return (t0 - _ISO_PRE_BUFFER_S, None if t1 is None else t1 - _ISO_PRE_BUFFER_S)


# ----------------------------------------------------------------------------
# per-session feature computation

def build_iso_ocpp_features(iso_events, ocpp_events, window):
    """A-layer: ISO-only and OCPP-only descriptive stats for one session window.
    Deliberately UNFILTERED (unlike check_violations' grace/edge/carry-forward
    logic) - this is plain descriptive statistics of the channel, same role as
    A4's pm_*/iso_*/ocpp_* stats."""
    out_iso, out_ocpp = {}, {}
    iso_window = _iso_window(window)

    for rid in RULES:
        vals = [v for (e, r, v) in iso_events if r == rid and _in_window(e, iso_window)]
        _stats(vals, f"iso_{rid}", out_iso)
        out_iso[f"n_iso_{rid}"] = float(len(vals))
        LAYER[f"n_iso_{rid}"] = "A"

    by_measurand = defaultdict(list)  # measurand -> [(epoch, value)]
    meter_ts_all = []
    for (e, measurand, value, kind, ctx) in ocpp_events:
        if kind != "meter" or not _in_window(e, window):
            continue
        by_measurand[measurand].append((e, value))
        meter_ts_all.append(e)
    for measurand in ("Current.Import", "Voltage", "SoC", "Power.Active.Import",
                      "Energy.Active.Import.Register"):
        safe = measurand.lower().replace(".", "_")
        _stats([v for _, v in by_measurand.get(measurand, [])], f"ocpp_{safe}", out_ocpp)
    _gap_stats(meter_ts_all, "ocpp_mv", out_ocpp)
    out_ocpp["n_ocpp_meter"] = float(len(meter_ts_all))
    LAYER["n_ocpp_meter"] = "A"

    return out_iso, out_ocpp


def build_cross_features(violation_rows, window):
    """B-layer: request/reported(ISO) vs actual(OCPP) diff, per RV, aggregated
    over check_violations()' already-filtered (grace/edge/carry-forward) rows
    that fall in this session's window. Continuous only - no 0/1 columns."""
    out = {}
    # check_violations() rows carry the iso-side event's epoch (see
    # verify_rv_violations.py) - same early-event leak as build_iso_ocpp_features,
    # same fix (_iso_window()).
    rows_in_window = [r for r in violation_rows if _in_window(r["epoch"], _iso_window(window))]
    by_rv = defaultdict(list)
    for r in rows_in_window:
        by_rv[r["rv_id"]].append(r)

    for rid in XF_RVS:
        rows = by_rv.get(rid, [])
        diffs = [r["iso_val"] - r["ocpp_val"] for r in rows]
        pct = [r["diff_pct"] for r in rows]
        out[f"xf_{rid}_diff_mean"] = float(np.mean(diffs)) if diffs else 0.0
        out[f"xf_{rid}_diff_median"] = _median(diffs)
        out[f"xf_{rid}_diff_pct_median"] = _median(pct)
        out[f"xf_{rid}_n_checks"] = float(len(rows))
        out[f"xf_{rid}_violation_rate"] = (
            float(sum(1 for r in rows if r["verdict"]) / len(rows)) if rows else 0.0
        )
        for suffix in ("diff_mean", "diff_median", "diff_pct_median", "n_checks", "violation_rate"):
            LAYER[f"xf_{rid}_{suffix}"] = "B"
    return out


# ----------------------------------------------------------------------------
# labels.csv / cycle_assignments.csv join (meta / ground truth, C-layer)

def load_cycle_assignments(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_labels(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                row["_epoch"] = iso_ts_to_epoch(row["timestamp"] + "+0000")
            except Exception:
                continue
            rows.append(row)
    rows.sort(key=lambda r: r["_epoch"])
    return rows


# The feature-extraction window (session_started_i to session_started_{i+1})
# is deliberately wide - fine for aggregating a session's own traffic, but too
# wide for label-audit matching: a1_mqtt_inject.py's "early" RVs (default
# RV01/02/05/06) fire 0-3s after the INJECTOR PROCESS starts, and
# collect_attack_vm.sh starts the injector and the manager ~simultaneously -
# but the manager needs SLAC-matching/negotiation before its first
# TransactionEvent(Started) actually reaches the CSMS (observed offset ~3-4s
# in this data), so the true injection can land a few seconds *before* this
# session's own window start. Meanwhile the window's wide tail end (bounded by
# the *next* session's start) can reach into that next session's own early
# injection. Net effect if left wide: an early-RV session's audit can
# mistakenly grab the *next* session's label instead of its own (confirmed via
# manual inspection: a "RV02, before=400,after=460" label at t0-3.5s was
# missed while a "RV06" label belonging to the next session at t0+207s was
# picked instead, since it was still inside the wide window).
# Fix: search a tight, fixed-length window instead of the raw session window -
# a small pre-start buffer for early RVs, capped well below one session's
# length (~180-205s here) so it can never reach into the next session.
_LABEL_AUDIT_PRE_BUFFER_S = 10.0
_LABEL_AUDIT_MAX_SESSION_S = 195.0  # > iso_wait_for_stop(180) + teardown, < inter-session gap


def audit_label_match(labels, window):
    """Earliest labels.csv row in a tight window around this session's start
    (see rationale above). Independent cross-check against the ordinally-
    assigned cycle_assignments rv - see module docstring.
    Returns (rv_id_or_None, detail_or_None)."""
    t0, t1 = window
    lo = t0 - _LABEL_AUDIT_PRE_BUFFER_S
    hi = t0 + _LABEL_AUDIT_MAX_SESSION_S
    if t1 is not None:
        hi = min(hi, t1)
    candidates = [r for r in labels if lo <= r["_epoch"] < hi]
    if not candidates:
        return None, None
    best = min(candidates, key=lambda r: r["_epoch"])
    return best["rv_id"], best.get("detail", "")


# ----------------------------------------------------------------------------
# top-level assembly for one data dir

def assemble_dir(data_dir):
    log_paths = sorted(glob.glob(os.path.join(data_dir, "attack_*.log")))
    assignments = load_cycle_assignments(os.path.join(data_dir, "cycle_assignments.csv"))
    labels = load_labels(os.path.join(data_dir, "labels.csv"))
    if not log_paths:
        raise SystemExit(f"no attack_*.log files found under {data_dir}")

    all_windows = []       # (source_file, window, iso_events, ocpp_events, violation_rows)
    for path in log_paths:
        iso_events, ocpp_events = parse_file(path)
        violation_rows = check_violations(iso_events, ocpp_events, path)
        for w in session_windows(ocpp_events):
            all_windows.append((path, w, iso_events, ocpp_events, violation_rows))

    n = min(len(all_windows), len(assignments))
    if len(all_windows) != len(assignments):
        print(f"[a1_feature_extract][WARN] {data_dir}: session windows={len(all_windows)} "
              f"!= cycle_assignments rows={len(assignments)} - ordinal matching assumption "
              f"(see module docstring) is violated here; truncating to {n} and continuing.",
              file=sys.stderr)

    rows_iso, rows_ocpp, rows_combined, rows_meta = [], [], [], []
    mismatches = 0
    for i in range(n):
        path, window, iso_events, ocpp_events, violation_rows = all_windows[i]
        assign = assignments[i]
        planned_rv = assign["rv"]

        feat_iso, feat_ocpp = build_iso_ocpp_features(iso_events, ocpp_events, window)
        feat_cross = build_cross_features(violation_rows, window)

        label_rv, label_detail = audit_label_match(labels, window)
        match_ok = (label_rv is None) or (label_rv == planned_rv)
        if not match_ok:
            mismatches += 1
            print(f"[a1_feature_extract][WARN] session #{i}: cycle_assignments rv="
                  f"{planned_rv!r} but nearest labels.csv injection rv={label_rv!r} "
                  f"(window={window}, file={path})", file=sys.stderr)

        session_id = f"a1_{i:03d}_{os.path.basename(path).replace('.log', '')}"
        meta = {
            "session_id": session_id, "rv": planned_rv, "label": 1,
            "attack_type": f"A1_{planned_rv}", "round": assign["round"],
            "cycle": assign["cycle"], "window_start": window[0], "window_end": window[1],
            "source_file": path, "label_audit_rv": label_rv or "", "label_audit_detail": label_detail or "",
            "label_audit_match": int(match_ok),
        }

        rows_iso.append({"session_id": session_id, **feat_iso})
        rows_ocpp.append({"session_id": session_id, **feat_ocpp})
        rows_combined.append({"session_id": session_id, **feat_iso, **feat_ocpp, **feat_cross})
        rows_meta.append(meta)

    return rows_iso, rows_ocpp, rows_combined, rows_meta, mismatches


# ----------------------------------------------------------------------------
# CSV writers

def _write_csv(path, rows):
    if not rows:
        print(f"[a1_feature_extract][WARN] no rows for {path}, skipping write", file=sys.stderr)
        return
    cols = ["session_id"] + sorted(k for k in rows[0] if k != "session_id")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c, "") for c in cols])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True,
                     help="dir containing attack_*.log + cycle_assignments.csv + labels.csv "
                          "(e.g. $PRDC_DATA/A1/a1_batch1)")
    ap.add_argument("--out-dir", default=None, help="default: RESULTS_ROOT/A1/<data-dir name>")
    args = ap.parse_args()

    out_dir = args.out_dir or results_dir("A1", os.path.basename(os.path.normpath(args.data_dir)))
    os.makedirs(out_dir, exist_ok=True)

    rows_iso, rows_ocpp, rows_combined, rows_meta, mismatches = assemble_dir(args.data_dir)

    _write_csv(os.path.join(out_dir, "a1_features_iso.csv"), rows_iso)
    _write_csv(os.path.join(out_dir, "a1_features_ocpp.csv"), rows_ocpp)
    _write_csv(os.path.join(out_dir, "a1_features_combined.csv"), rows_combined)
    _write_csv(os.path.join(out_dir, "a1_meta.csv"), rows_meta)

    n_a = sum(1 for v in LAYER.values() if v == "A")
    n_b = sum(1 for v in LAYER.values() if v == "B")
    print(f"sessions: {len(rows_meta)}  |  ISO cols: {len(rows_iso[0]) - 1 if rows_iso else 0}"
          f"  |  OCPP cols: {len(rows_ocpp[0]) - 1 if rows_ocpp else 0}"
          f"  |  combined cols: {len(rows_combined[0]) - 1 if rows_combined else 0}"
          f"  (A={n_a}, B={n_b})")
    print(f"rv distribution: {dict((rv, sum(1 for m in rows_meta if m['rv'] == rv)) for rv in RULES)}")
    print(f"label-audit mismatches: {mismatches}/{len(rows_meta)}"
          + ("  <-- check ordinal-matching assumption" if mismatches else "  (ok)"))
    print(f"wrote -> {out_dir}/a1_features_{{iso,ocpp,combined}}.csv, a1_meta.csv")


if __name__ == "__main__":
    main()
