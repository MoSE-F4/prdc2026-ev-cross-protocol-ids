#!/usr/bin/env python3
"""Does Goal #1 (FPR>=30% below rule-only) survive on the batch-signal-free
small_only (22-feature) subset, or does full(69)'s FPR=0.0 partly rely on the
20 large-|d| batch-confounded features?

PROVENANCE NOTE: low_d_reablation (commit b12e372) only persisted the small_only
COUNT (subset_sizes.small_only=22), not the feature NAME list. Since that
script cannot be modified or re-run with different persistence here, this
script reconstructs the identical set from the same underlying source
low_d_reablation.py itself used: batch_sensitivity_full_scan.all_features
where bin=="small" (commit 93be22b). It then asserts the reconstructed count
matches low_d_reablation's stored count (22) as a consistency check. This is
programmatic (not hardcoded) extraction, just via the upstream source rather
than a name list low_d_reablation never wrote to disk.

Reused, not reimplemented (this is the whole point of this script - only the
feature set fed to RF/SVM changes, not the measurement methodology):
  - confusion(), rates(), cv_model()   from goal1_fpr_baseline.py, VERBATIM
  - rf_builder(), svm_builder()        transitively via goal1_fpr_baseline.py
    (itself imported from train_baseline.py there)
  - load_xy()                          from ablation_confound.py
Only RF_small(22) and SVM_small(22) are retrained here; rule_RT05_only,
rule_RT07_only, rule_RT05_OR_RT07, RandomForest_full69, SVM_RBF_full69 are
pulled verbatim from the existing goal1_fpr_baseline result - not recomputed.

feature_extract.py / train_baseline.py / ablation_confound.py /
batch_sensitivity_scan.py / low_d_reablation.py / goal1_fpr_baseline.py are
not modified.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from goal1_fpr_baseline import (  # noqa: E402  (reused verbatim - the point of this script)
    confusion, rates, cv_model, rf_builder, svm_builder, SEEDS, K,
    GOAL1_REDUCTION_TARGET,
)
from ablation_confound import load_xy, RESULTS_JSON  # noqa: E402  (reused verbatim)


def main():
    with open(RESULTS_JSON) as f:
        full_json = json.load(f)
    low_d = full_json["low_d_reablation"]
    scan = full_json["batch_sensitivity_full_scan"]
    goal1 = full_json["goal1_fpr_baseline"]

    expected_n = low_d["subset_sizes"]["small_only"]
    small_only = [r["feature"] for r in scan["all_features"] if r["bin"] == "small"]

    print("=" * 76)
    print("EV-IDS Goal #1 re-check: does FPR=0.0 survive on the batch-free small_only set?")
    print("=" * 76)
    print("[provenance] low_d_reablation only stored small_only's COUNT (%d), not its"
          % expected_n)
    print("  feature-name list. Reconstructed the identical set from")
    print("  batch_sensitivity_full_scan.all_features (bin=='small') - the same source")
    print("  low_d_reablation.py itself used to build small_only.")
    print("reconstructed small_only: n=%d" % len(small_only))
    assert len(small_only) == expected_n, (
        "reconstructed small_only count (%d) != low_d_reablation.subset_sizes.small_only (%d)"
        % (len(small_only), expected_n))
    print("  count matches low_d_reablation.subset_sizes.small_only (%d): OK" % expected_n)
    print("  features:", small_only)

    Xdf, m, y, feat_names = load_xy()
    missing = [f for f in small_only if f not in feat_names]
    assert not missing, "small_only feature(s) not found in features.csv: %s" % missing

    X_small = Xdf[small_only].to_numpy(dtype=float)
    col_med = np.nanmedian(X_small, axis=0)
    inds = np.where(np.isnan(X_small))
    if inds[0].size:
        X_small[inds] = np.take(col_med, inds[1])

    # ---- retrain ONLY RF_small / SVM_small, via goal1_fpr_baseline.cv_model() ----
    rf_small_conf = cv_model(rf_builder, X_small, y, seeds=SEEDS, k=K)
    svm_small_conf = cv_model(svm_builder, X_small, y, seeds=SEEDS, k=K)

    # ---- pull the other 5 methods verbatim from the existing goal1 result ----
    existing = goal1["results"]
    all_methods = [
        ("rule_RT05_only", None), ("rule_RT07_only", None), ("rule_RT05_OR_RT07", None),
        ("RandomForest_full69", None), ("SVM_RBF_full69", None),
        ("RandomForest_small22", rf_small_conf), ("SVM_RBF_small22", svm_small_conf),
    ]
    results = {}
    for name, conf in all_methods:
        if conf is None:
            results[name] = dict(existing[name])  # verbatim reuse, no recompute
        else:
            tp, fp, tn, fn = conf
            r = rates(tp, fp, tn, fn)
            results[name] = {"tp": tp, "fp": fp, "tn": tn, "fn": fn, **r}

    print("\n[7-method comparison] (rule/full RF/full SVM reused verbatim from goal1_fpr_baseline;"
          " only *_small22 retrained here)")
    hdr = "%-22s %-4s %-4s %-4s %-4s %-10s %-10s %-10s" % (
        "method", "TP", "FP", "TN", "FN", "FPR", "Recall", "F1")
    print(hdr)
    for name, _ in all_methods:
        r = results[name]
        print("%-22s %-4d %-4d %-4d %-4d %-10.4f %-10.4f %-10.4f"
              % (name, r["tp"], r["fp"], r["tn"], r["fn"], r["fpr"], r["recall"], r["f1"]))

    # ---- Goal #1 re-verdict on small_only ----
    rule_fprs = {k: results[k]["fpr"] for k in
                ("rule_RT05_only", "rule_RT07_only", "rule_RT05_OR_RT07")}
    rule_baseline_name = min(rule_fprs, key=rule_fprs.get)
    rule_best_fpr = rule_fprs[rule_baseline_name]
    print("\n[Goal #1 re-verdict, small_only(22)] reduction = (rule_FPR - model_FPR) / rule_FPR >= %.0f%%"
          % (GOAL1_REDUCTION_TARGET * 100))
    print("  rule baseline used (same as original goal1_fpr_baseline): %s (FPR=%.4f)"
          % (rule_baseline_name, rule_best_fpr))
    small_verdict = {}
    for model_name, small_name in (("RandomForest", "RandomForest_small22"),
                                   ("SVM_RBF", "SVM_RBF_small22")):
        model_fpr = results[small_name]["fpr"]
        reduction = (rule_best_fpr - model_fpr) / rule_best_fpr if rule_best_fpr > 0 else \
            (0.0 if model_fpr == 0 else float("-inf"))
        achieved = reduction >= GOAL1_REDUCTION_TARGET
        small_verdict[model_name] = {"rule_fpr": rule_best_fpr, "small_model_fpr": model_fpr,
                                     "reduction": round(reduction, 4), "goal1_achieved_small_only": bool(achieved)}
        print("  %-14s rule_FPR=%.4f  small_model_FPR=%.4f  reduction=%.1f%%  "
              "GOAL#1(small_only)=%s"
              % (model_name, rule_best_fpr, model_fpr, reduction * 100,
                 "ACHIEVED" if achieved else "NOT ACHIEVED"))

    # ---- full vs small FPR delta ----
    print("\n[full(69) vs small_only(22) FPR delta]")
    delta = {}
    any_regression = False
    for model_name, full_name, small_name in (
            ("RandomForest", "RandomForest_full69", "RandomForest_small22"),
            ("SVM_RBF", "SVM_RBF_full69", "SVM_RBF_small22")):
        full_fpr = results[full_name]["fpr"]
        small_fpr = results[small_name]["fpr"]
        d = round(small_fpr - full_fpr, 4)
        delta[model_name] = {"full_fpr": full_fpr, "small_fpr": small_fpr, "delta": d}
        if d > 0:
            any_regression = True
            print("  %-14s full_FPR=%.4f  small_FPR=%.4f  delta=+%.4f (%.2f pp WORSE on small_only)"
                  % (model_name, full_fpr, small_fpr, d, d * 100))
        else:
            print("  %-14s full_FPR=%.4f  small_FPR=%.4f  delta=%.4f (no regression)"
                  % (model_name, full_fpr, small_fpr, d))
    if any_regression:
        conclusion = ("small_only FPR is HIGHER than full(69) for at least one model - "
                      "the batch-confounded (large-d) features may have been contributing "
                      "to the FPR=0.0 on full; the batch-free improvement is not fully confirmed.")
    else:
        conclusion = ("small_only FPR EQUALS full(69) FPR for both models (both 0.0) - "
                      "Goal #1 fully confirmed even without batch signals (Goal #1's FPR=0 result does not depend "
                      "on the 20 batch-confounded features at all).")
    print("\n[conclusion] %s" % conclusion)

    # ---- persist: ADD ONLY 'goal1_fpr_small_only_check', nothing else touched ----
    full_json["goal1_fpr_small_only_check"] = {
        "small_only_provenance": {
            "source": "reconstructed from batch_sensitivity_full_scan.all_features "
                      "(bin=='small'); low_d_reablation only stored the count, not names",
            "features": small_only,
            "n": len(small_only),
            "matches_low_d_reablation_count": len(small_only) == expected_n,
        },
        "reused_methods_no_recompute": ["rule_RT05_only", "rule_RT07_only",
                                        "rule_RT05_OR_RT07", "RandomForest_full69",
                                        "SVM_RBF_full69"],
        "retrained_methods": ["RandomForest_small22", "SVM_RBF_small22"],
        "cv": {"scheme": "StratifiedKFold_session_level", "k": K, "seeds": list(SEEDS)},
        "results": results,
        "goal1_target_reduction": GOAL1_REDUCTION_TARGET,
        "rule_baseline_used": {"name": rule_baseline_name, "fpr": rule_best_fpr},
        "goal1_verdict_small_only": small_verdict,
        "full_vs_small_fpr_delta": delta,
        "any_fpr_regression_on_small_only": any_regression,
        "conclusion": conclusion,
    }
    with open(RESULTS_JSON, "w") as f:
        json.dump(full_json, f, indent=2)
    print("\n[saved] 'goal1_fpr_small_only_check' key added to", RESULTS_JSON,
          "(all other keys unchanged)")


if __name__ == "__main__":
    main()
