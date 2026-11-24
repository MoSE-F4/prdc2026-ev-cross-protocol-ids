#!/usr/bin/env python3
"""Re-ablation on low-batch-d feature subsets - does AUROC survive dropping
ALL large-|d| (>=0.8) features, not just the original 4?

batch_sensitivity_full_scan (commit 93be22b) found 20 large-d features total
(the original 4 + 16 hidden ones, all sitting inside trusted_only). This
script builds two stricter subsets and retrains on them:

  small_only         - only features with |d| < 0.2 (drops medium, medium-
                        large, AND large - the strictest, most batch-agnostic
                        subset)
  small_plus_medium  - all features with |d| < 0.8 (drops only the 20 large
                        ones; keeps medium/medium-large)

full (69) and trusted_only (65) are NOT retrained here - their metrics are
pulled verbatim from the existing results JSON (ablation_confound.py's run)
so the 4-subset comparison table costs zero extra training for those two.

Reused, not reimplemented:
  - eval_model(), rf_builder(), svm_builder()   from train_baseline.py
  - load_xy(), fmt()                            from ablation_confound.py
Same session-level StratifiedKFold(k=5) x 3-seed CV as every prior ablation
in this branch, so results are directly comparable.

feature_extract.py, train_baseline.py, ablation_confound.py and
batch_sensitivity_scan.py are not modified. Retraining in this script is
scoped to exactly the two new subsets (small_only, small_plus_medium); full
and trusted_only are reused, never refit.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_baseline import eval_model, rf_builder, svm_builder  # noqa: E402  (reused verbatim)
from ablation_confound import load_xy, fmt, RESULTS_JSON  # noqa: E402  (reused verbatim)

AUROC_CLIFF_TOLERANCE = 0.05
EXPECTED_LARGE_COUNT = 20  # from batch_sensitivity_full_scan (commit 93be22b)


def load_scan_and_ablation():
    with open(RESULTS_JSON) as f:
        d = json.load(f)
    return d, d["batch_sensitivity_full_scan"], d["ablation"]


def to_matrix(Xdf, cols):
    X = Xdf[cols].to_numpy(dtype=float)
    if X.size:
        col_med = np.nanmedian(X, axis=0)
        inds = np.where(np.isnan(X))
        if inds[0].size:
            X[inds] = np.take(col_med, inds[1])
    return X


def main():
    full_json, scan, ablation = load_scan_and_ablation()
    Xdf, m, y, feat_names = load_xy()

    all_rows = scan["all_features"]
    large_feats = [r["feature"] for r in all_rows if r["bin"] == "large"]
    small_feats = [r["feature"] for r in all_rows if r["bin"] == "small"]
    sub_large_feats = [r["feature"] for r in all_rows if r["bin"] in ("small", "medium", "medium-large")]

    print("=" * 76)
    print("EV-IDS low-batch-d re-ablation (does AUROC survive dropping all large-d features?)")
    print("=" * 76)
    print("large(d>=0.8) features extracted from batch_sensitivity_full_scan: %d"
          % len(large_feats))
    print("  ", large_feats)
    if len(large_feats) != EXPECTED_LARGE_COUNT:
        print("  [!!] expected %d (4 original + 16 hidden, per commit 93be22b) but got %d -"
              " investigate before trusting downstream results."
              % (EXPECTED_LARGE_COUNT, len(large_feats)))
    else:
        print("  matches prior finding (20): OK")

    subsets = {
        "small_only": small_feats,
        "small_plus_medium": sub_large_feats,
    }
    print("\n[subset sizes]")
    for name, cols in subsets.items():
        print("  %-20s n=%d" % (name, len(cols)))
    assert set(subsets["small_only"]).issubset(set(subsets["small_plus_medium"])), (
        "small_only must be a subset of small_plus_medium")
    print("  small_only (subset(small_only, small_plus_medium)): True")
    assert len(subsets["small_only"]) + len(large_feats) + \
        sum(1 for r in all_rows if r["bin"] == "medium-large") + \
        sum(1 for r in all_rows if r["bin"] == "medium") == len(all_rows)

    # ---- retrain ONLY the two new subsets ----
    new_metrics = {}
    for set_name, cols in subsets.items():
        X = to_matrix(Xdf, cols)
        new_metrics[set_name] = {}
        for model_name, builder in (("RandomForest", rf_builder), ("SVM_RBF", svm_builder)):
            d = eval_model(builder, X, y, seeds=(0, 1, 2), k=5)  # identical CV/seed to all prior ablations
            new_metrics[set_name][model_name] = fmt(d)

    # ---- pull full/trusted_only verbatim from the existing ablation - no recompute ----
    reused_metrics = {
        "full": ablation["metrics"]["full"],
        "trusted_only": ablation["metrics"]["trusted_only"],
    }
    all_metrics = {**reused_metrics, **new_metrics}
    set_sizes = {
        "full": ablation["feature_set_sizes"]["full"],
        "trusted_only": ablation["feature_set_sizes"]["trusted_only"],
        "small_plus_medium": len(subsets["small_plus_medium"]),
        "small_only": len(subsets["small_only"]),
    }

    # ---- 4-subset comparison table ----
    order = ["full", "trusted_only", "small_plus_medium", "small_only"]
    print("\n[4-subset comparison] feature_set x n x model : AUROC / F1 (mean+/-std)")
    print("  (full, trusted_only: reused from existing ablation JSON - not retrained here)")
    hdr = "%-18s %-5s %-14s %-16s %-16s" % ("feature_set", "n", "model", "AUROC", "F1")
    print(hdr)
    for set_name in order:
        for model_name in ("RandomForest", "SVM_RBF"):
            mm = all_metrics[set_name][model_name]
            a = "%.3f+/-%.3f" % (mm["auroc"]["mean"], mm["auroc"]["std"])
            f1 = "%.3f+/-%.3f" % (mm["f1"]["mean"], mm["f1"]["std"])
            print("%-18s %-5d %-14s %-16s %-16s" % (set_name, set_sizes[set_name], model_name, a, f1))

    # ---- cliff detection ----
    print("\n[cliff detection] AUROC drop vs full, tolerance=%.2f" % AUROC_CLIFF_TOLERANCE)
    cliff = {}
    for model_name in ("RandomForest", "SVM_RBF"):
        full_auroc = all_metrics["full"][model_name]["auroc"]["mean"]
        cliff_point = None
        deltas = {}
        for set_name in ("small_plus_medium", "small_only"):
            a = all_metrics[set_name][model_name]["auroc"]["mean"]
            delta = round(full_auroc - a, 4)
            deltas[set_name] = delta
            print("  %-14s %-18s auroc=%.3f  delta_vs_full=%+.4f  cliff(>=%.2f drop)=%s"
                  % (model_name, set_name, a, delta, AUROC_CLIFF_TOLERANCE,
                     delta >= AUROC_CLIFF_TOLERANCE))
            if cliff_point is None and delta >= AUROC_CLIFF_TOLERANCE:
                cliff_point = set_name
        if cliff_point:
            verdict = "PERFORMANCE CLIFF at '%s' (AUROC drops >=%.2f vs full)" % (
                cliff_point, AUROC_CLIFF_TOLERANCE)
        else:
            verdict = ("NO CLIFF: AUROC survives even the strictest batch-agnostic subset "
                      "(small_only, n=%d) within %.2f of full -> fully replaceable even without the 20 batch "
                      "signals" % (set_sizes["small_only"], AUROC_CLIFF_TOLERANCE))
        cliff[model_name] = {"deltas": deltas, "cliff_point": cliff_point, "verdict": verdict}
        print("  %-14s VERDICT: %s" % (model_name, verdict))

    # ---- persist: ADD ONLY 'low_d_reablation', nothing else touched ----
    full_json["low_d_reablation"] = {
        "retrained_subsets": ["small_only", "small_plus_medium"],
        "reused_subsets_from_ablation_no_recompute": ["full", "trusted_only"],
        "large_features_excluded": {"count": len(large_feats), "features": large_feats,
                                    "matches_prior_finding_20": len(large_feats) == EXPECTED_LARGE_COUNT},
        "subset_sizes": set_sizes,
        "subset_relationship_check": {
            "small_only_subset_of_small_plus_medium": set(subsets["small_only"]).issubset(
                set(subsets["small_plus_medium"]))},
        "cv": {"scheme": "StratifiedKFold_session_level", "k": 5, "seeds": [0, 1, 2]},
        "metrics": all_metrics,
        "cliff_detection": {"tolerance": AUROC_CLIFF_TOLERANCE, "by_model": cliff},
    }
    with open(RESULTS_JSON, "w") as f:
        json.dump(full_json, f, indent=2)
    print("\n[saved] 'low_d_reablation' key added to", RESULTS_JSON, "(all other keys unchanged)")


if __name__ == "__main__":
    main()
