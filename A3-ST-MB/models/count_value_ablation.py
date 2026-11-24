#!/usr/bin/env python3
"""A4 count-vs-value feature ablation (confound check).

Motivation: A4's two rule-continuous signals are BOTH pure message-count/
timing artifacts, not field-value tampering:
  - RT07: the attack CSMS forges an *extra* OCPP TransactionEvent(Ended) frame
    onto the record (csms_ocpp201_attack.py:_inject, mode=="RT07") - the CS
    never actually stops, ISO charging continues untouched. No field value is
    changed; the signature is "one more Ended event than a real session would
    naturally emit" (rt07_ended_count) plus "messages keep coming after that
    forged Ended" (rt07_residual_after_end/frac).
  - RT05: the attack CSMS raises the python `ocpp` logger to WARNING for
    A4_RT05_SUPPRESS seconds so that MeterValues frames are DROPPED from the
    recorded log (csms_ocpp201_attack.py:_inject, mode=="RT05") - again no
    field value is changed, only how many/how-spaced-out the messages are
    (rt05_mv_gap_*, ocpp_mv_gap_*).
Collector-side (collect_attack.sh) also confirms these OCPP CSMS events are
NOT interleaved on the internal MQTT bus at all - they are appended from the
CSMS's own stdout log after the run - so A4's ground-truth attack mechanism
IS fundamentally a message-injection/suppression attack, unlike A1's
value-spoofing. This ablation quantifies how much of the reported F1=1.000
survives when every count/timing feature is removed and only genuine field
VALUE features (current/voltage/power/energy/SoC descriptive stats, cross-
source correlations, RV04 ISO/OCPP ratio) remain.

Reuses train_baseline.py's load()/eval_model/rf_builder/svm_builder verbatim.

Usage:
  python3 count_value_ablation.py
"""
import os
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from train_baseline import load, eval_model, rf_builder, svm_builder  # noqa: E402 (reused, not re-derived)

import sys  # noqa: E401
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(results_dir("A3-ST-MB"), "a4_count_value_ablation.csv")

COUNT_EXACT = {
    "n_pm", "n_iso", "n_soc", "n_sev", "n_v2g", "n_ocpp_events", "n_ocpp_metervalues",
    "n_sev_types", "n_v2g_types", "seq_len_total",
    "iso_to_ocpp_charge_delay",
    "rt07_ended_count", "rt07_residual_after_end", "rt07_residual_frac",
    "rt09_concurrent_same_token",
}


def classify_a4(name):
    """Return (bucket, reason). Order matters - most specific first."""
    if name in COUNT_EXACT:
        if name.startswith("rt07_"):
            return "count", "RT07 forges an EXTRA Ended event / extra trailing messages - a count artifact, no value changed"
        if name == "iso_to_ocpp_charge_delay":
            return "count", "timing between two session milestones, not a field value (kept in count bucket though not literally a message count)"
        return "count", "structure/frequency count of messages seen in the session window"
    if name.endswith("_gap_mean") or name.endswith("_gap_std") or name.endswith("_gap_max"):
        return "count", "inter-arrival timing derived from HOW OFTEN messages land (RT05 blackout = fewer messages), not a field value"
    if name.startswith("corr_"):
        return "value", "correlation between two VALUE series (ISO vs powermeter / OCPP)"
    if name.startswith("rv04_iso_ocpp_ratio"):
        return "value", "ratio of two field VALUES (ISO current / OCPP current)"
    if any(name.endswith(suf) for suf in ("_mean", "_std", "_min", "_max", "_slope")):
        return "value", "descriptive statistic of a field value series"
    return "UNCLASSIFIED", "no rule matched - triage before trusting this ablation"


def main():
    Xdf, meta, y, feat_names, layers = load()
    X_full = Xdf[feat_names].to_numpy(dtype=float)
    col_med = np.nanmedian(X_full, axis=0)
    inds = np.where(np.isnan(X_full))
    X_full[inds] = np.take(col_med, inds[1])

    count_cols, value_cols, unclassified = [], [], []
    reasons = {}
    for i, name in enumerate(feat_names):
        bucket, reason = classify_a4(name)
        reasons[name] = (bucket, reason)
        if bucket == "count":
            count_cols.append(i)
        elif bucket == "value":
            value_cols.append(i)
        else:
            unclassified.append(name)

    print("=" * 100)
    print(f"A4 pooled dataset: {len(y)} sessions (label1={int(y.sum())}), "
          f"total_features={len(feat_names)}  count={len(count_cols)}  value={len(value_cols)}  "
          f"unclassified={len(unclassified)}")
    if unclassified:
        print("  [WARN] UNCLASSIFIED:", unclassified)
    print("=" * 100)

    def fmt(d):
        order = ["precision", "recall", "f1", "auroc", "accuracy"]
        return {k: {"mean": round(d[k][0], 4), "std": round(d[k][1], 4)} for k in order if k in d}

    rows = []
    for label, idx in (("(a) full_baseline", list(range(len(feat_names)))),
                        ("(b) count_only", count_cols),
                        ("(c) value_only", value_cols)):
        if not idx:
            continue
        Xi = X_full[:, idx]
        cols_i = [feat_names[j] for j in idx]
        print(f"\n--- {label} (n_features={len(idx)}) ---")
        print("   features:", cols_i)
        for mname, builder in (("RandomForest", rf_builder), ("SVM_RBF", svm_builder)):
            d = eval_model(builder, Xi, y)
            f = fmt(d)
            print(f"  {mname:14s} " + "  ".join(f"{k}={v['mean']:.4f}+/-{v['std']:.4f}" for k, v in f.items()))
            rows.append({"condition": label, "n_features": len(idx), "model": mname, **{
                f"{k}_mean": v["mean"] for k, v in f.items()}, **{f"{k}_std": v["std"] for k, v in f.items()}})

    table = pd.DataFrame(rows)
    table.to_csv(OUT_CSV, index=False)
    print("\nsaved ->", OUT_CSV)

    print("\n" + "=" * 100)
    print("feature classification detail:")
    print("=" * 100)
    for name, (bucket, reason) in sorted(reasons.items()):
        print(f"  [{bucket:5s}] {name:32s} {reason}")


if __name__ == "__main__":
    main()
