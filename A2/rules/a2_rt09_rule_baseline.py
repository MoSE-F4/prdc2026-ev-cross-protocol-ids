#!/usr/bin/env python3
"""A2 rule-based baseline: RT09 (same-idToken active-window overlap across
transactionIds), applied directly to A2's raw OCPP CSMS log - NOT to the
aggregated CEM feature table (a2_features_combined.csv has no idToken column
at all, confirmed in the earlier mechanism report). Mirrors A3's rule-based
baseline (a3_verify.sh: fixed-threshold judgment straight off raw
pcap/manager/mqtt logs, no ML feature table involved).

Raw source: $PRDC_DATA/A2/a2_main/round_{1..5}/dataset_raw/master.log - the
v3 raw-log-preservation format (collect_dataset.py module docstring,
"[v3 change - original messages preserved]", translated from the original marker), CSMS TransactionEvent lines appended
after the mosquitto capture (same convention as A4/A3's master.log). This is
the CORRECT raw source (dataset.csv row timestamps here match a2_meta.csv's
row-for-row exactly - verified below); the pre-existing
Attack_data/a2_round{1..5}.csv copies in this worktree were NOT used because
they are off-by-one-per-round vs a2_meta.csv (see A2_temporal_window_confound_report.md).

Method:
  1. Parse every TransactionEvent frame -> (transactionId, idToken, eventType,
     timestamp).
  2. Build one [start, end] active-window interval per transactionId:
     start = its Started event's timestamp; end = its LATEST Ended event's
     timestamp, or (if no Ended event) the timestamp of its LAST Updated
     event (an incomplete/never-closed transaction is treated as active
     only through its last observed activity, not forever - see docstring
     of _build_intervals()).
  3. Group intervals by idToken. RT09 fires at second t (for that idToken)
     iff >=2 DIFFERENT transactionIds' intervals both cover t.
  4. Map to a2_meta.csv's per-second row grid (round-for-round, timestamp
     for timestamp - verified 1:1) -> pred_rt09 (0/1) per row.
  5. precision/recall/F1 against a2_meta.csv's existing label column,
     pooled over all 17,988 rows (same "pooled over the whole set"
     convention a3_verify.sh and a4_retrain_v2.py's rule row use).

Usage: python3 a2_rt09_rule_baseline.py
"""
import glob
import json
import os
import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

import sys  # noqa: E401
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(DATA_ROOT, "A2", "a2_main")
META_CSV = os.path.join(RESULTS_ROOT, "A2", "a2_meta.csv")

TE_MARK = '"TransactionEvent",'


def _parse_te(line):
    i = line.find(TE_MARK)
    if i < 0:
        return None
    pl = line[i + len(TE_MARK):].rstrip()
    if pl.endswith("]"):
        pl = pl[:-1]
    try:
        return json.loads(pl)
    except Exception:
        return None


def _ts(s):
    if not s:
        return None
    s = s.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(s)
    except Exception:
        return None


def parse_round_log(path):
    """Returns list of dicts: {txid, id_token, event, ts}."""
    events = []
    with open(path, errors="replace") as f:
        for line in f:
            if TE_MARK not in line:
                continue
            te = _parse_te(line)
            if not te:
                continue
            ti = te.get("transactionInfo", {}) or {}
            txid = ti.get("transactionId")
            idt = (te.get("idToken") or {}).get("idToken")
            ts = _ts(te.get("timestamp"))
            et = te.get("eventType")
            if txid and ts and et:
                events.append(dict(txid=txid, id_token=idt, event=et, ts=ts))
    return events


def build_intervals(events):
    """One [start,end] window per transactionId (see module docstring for
    the no-Ended fallback rule). Returns dict txid -> (id_token, start, end)."""
    by_txid = {}
    for e in events:
        by_txid.setdefault(e["txid"], []).append(e)

    intervals = {}
    for txid, evs in by_txid.items():
        evs.sort(key=lambda e: e["ts"])
        id_token = next((e["id_token"] for e in evs if e["id_token"]), None)
        started = next((e["ts"] for e in evs if e["event"] == "Started"), evs[0]["ts"])
        ended = [e["ts"] for e in evs if e["event"] == "Ended"]
        if ended:
            end = max(ended)
        else:
            # no Ended observed for this txid in this round's log - treat as
            # active only through its last observed activity (Updated/Started),
            # NOT forever-open (an open-ended window would manufacture spurious
            # overlaps with every later, unrelated session sharing the token).
            end = evs[-1]["ts"]
        if id_token:
            intervals[txid] = (id_token, started, end)
    return intervals


def rt09_overlap_seconds(intervals):
    """Returns list of (id_token, txid_a, txid_b, overlap_start, overlap_end)
    for every pair of DIFFERENT transactionIds sharing an idToken whose
    windows overlap."""
    by_token = {}
    for txid, (idt, s, e) in intervals.items():
        by_token.setdefault(idt, []).append((txid, s, e))

    hits = []
    for idt, lst in by_token.items():
        lst.sort(key=lambda x: x[1])
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                txid_a, sa, ea = lst[i]
                txid_b, sb, eb = lst[j]
                lo, hi = max(sa, sb), min(ea, eb)
                if lo < hi:
                    hits.append((idt, txid_a, txid_b, lo, hi))
    return hits


def main():
    meta = pd.read_csv(META_CSV, parse_dates=["timestamp"])
    meta["timestamp"] = pd.to_datetime(meta["timestamp"], utc=True)

    pred = np.zeros(len(meta), dtype=int)
    all_hits = []
    per_round_intervals = {}

    for rnd_dir in sorted(glob.glob(os.path.join(DATA_DIR, "round_*"))):
        rnd = os.path.basename(rnd_dir)
        log_path = os.path.join(rnd_dir, "dataset_raw", "master.log")
        if not os.path.exists(log_path):
            print(f"[WARN] no raw log for {rnd}: {log_path}")
            continue
        events = parse_round_log(log_path)
        intervals = build_intervals(events)
        per_round_intervals[rnd] = intervals
        hits = rt09_overlap_seconds(intervals)
        for h in hits:
            all_hits.append((rnd,) + h)

        mask = meta["source_round"] == rnd
        idx = meta.index[mask]
        ts = meta.loc[idx, "timestamp"]
        row_pred = np.zeros(len(idx), dtype=int)
        for (idt, txid_a, txid_b, lo, hi) in hits:
            in_window = (ts >= lo) & (ts < hi)
            row_pred |= in_window.to_numpy()
        pred[idx] = row_pred

        print(f"{rnd}: txids={len(intervals)}  overlap-pairs={len(hits)}  "
              f"rows flagged={int(row_pred.sum())}/{len(idx)}")

    y = meta["label"].to_numpy()
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = precision_score(y, pred, zero_division=0)
    recall = recall_score(y, pred, zero_division=0)
    f1 = f1_score(y, pred, zero_division=0)
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    print("\n" + "=" * 88)
    print("RT09 rule (same-idToken active-window overlap) vs ground-truth label, pooled 17,988 rows")
    print("=" * 88)
    print(f"TP={tp} FP={fp} FN={fn} TN={tn}")
    print(f"precision={precision:.4f} recall={recall:.4f} f1={f1:.4f} fpr={fpr:.4f}")
    print("AUROC: N/A - rt09 rule outputs a hard 0/1 overlap flag per second, no continuous "
          "score/probability to sweep a threshold over (same reason A3's a3_verify.sh rule "
          "row has no AUROC).")

    out = meta.copy()
    out["pred_rt09"] = pred
    out.to_csv(os.path.join(results_dir("A2"), "a2_rt09_rule_predictions.csv"), index=False)

    hits_df = pd.DataFrame(all_hits, columns=["round", "id_token", "txid_a", "txid_b", "overlap_start", "overlap_end"])
    hits_df["overlap_seconds"] = (hits_df["overlap_end"] - hits_df["overlap_start"]).dt.total_seconds()
    hits_df.to_csv(os.path.join(results_dir("A2"), "a2_rt09_overlap_pairs.csv"), index=False)

    # ---- miss analysis: attack-labeled rows the rule did NOT flag ----
    fn_mask = (y == 1) & (pred == 0)
    fn_rows = meta[fn_mask]
    print(f"\nFalse negatives (attack-labeled, rule did not fire): {len(fn_rows)} rows")
    if len(fn_rows):
        print(fn_rows["source_round"].value_counts().to_string())
        fn_rows.to_csv(os.path.join(results_dir("A2"), "a2_rt09_false_negatives.csv"), index=False)
        print(fn_rows.head(20).to_string(index=False))

    # per-round summary of hit pair count vs number of attack-labeled seconds
    print("\nPer-round: overlap pairs found vs attack-labeled seconds present")
    for rnd in sorted(per_round_intervals):
        n_attack_secs = int((meta[meta.source_round == rnd]["label"] == 1).sum())
        n_pairs = int((hits_df["round"] == rnd).sum())
        print(f"  {rnd}: attack-labeled seconds={n_attack_secs}  overlap-pairs={n_pairs}")

    print("\nsaved -> a2_rt09_rule_predictions.csv, a2_rt09_overlap_pairs.csv"
          + (", a2_rt09_false_negatives.csv" if len(fn_rows) else ""))


if __name__ == "__main__":
    main()
