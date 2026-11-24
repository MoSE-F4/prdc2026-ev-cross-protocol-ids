#!/usr/bin/env python3
"""Full-feature (all 69) batch-sensitivity scan - DIAGNOSTIC ONLY, no retraining.

train_baseline.py only computed Cohen's d (v0 vs v2 normal-batch) for the RF
importance TOP-10, to flag batch-confounded features among the ones that
mattered to that one model/run. This script extends the exact same check to
every feature, to find "hidden confounding": large-|d| features that never
appeared in the top-10 (so were never flagged) and may still be sitting
inside trusted_only, quietly encoding batch identity rather than attack
semantics.

Reused, not reimplemented (per instructions):
  - cohens_d()                                  imported from train_baseline.py
  - load_xy(), load_confounded_features(),
    build_subsets()                              imported from ablation_confound.py
  - v0/v2 batch filtering: identical to train_baseline.py's top-10 check
    (meta["batch"] == "v0"/"v2"), so d-values are directly comparable.

This script does NOT retrain any model and does NOT modify trusted_only. It
only reports. feature_extract.py, train_baseline.py, and ablation_confound.py
are not touched.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_baseline import cohens_d  # noqa: E402  (reused verbatim)
from ablation_confound import (  # noqa: E402  (reused verbatim)
    load_xy, load_confounded_features, build_subsets, RESULTS_JSON,
)

D_SMALL = 0.2
D_MEDIUM = 0.5
D_LARGE = 0.8


def label(d):
    a = abs(d)
    if a < D_SMALL:
        return "small"
    if a < D_MEDIUM:
        return "medium"
    if a < D_LARGE:
        return "medium-large"  # bridges the 0.5-0.8 gap between the two named bins
    return "large"


def main():
    confounded, existing_json = load_confounded_features()
    Xdf, m, y, feat_names = load_xy()  # existing features.csv/meta.csv, no re-extraction
    subsets = build_subsets(feat_names, confounded)
    trusted_set = set(subsets["trusted_only"])
    suspected_set = set(subsets["suspected_only"])

    # identical v0/v2 filtering to train_baseline.py's top-10 check
    v0mask = (m["batch"] == "v0").to_numpy()
    v2mask = (m["batch"] == "v2").to_numpy()
    n_v0, n_v2 = int(v0mask.sum()), int(v2mask.sum())

    X = Xdf[feat_names].to_numpy(dtype=float)

    print("=" * 76)
    print("EV-IDS full-feature batch-sensitivity scan (diagnostic only)")
    print("=" * 76)
    print("normal-batch sessions used for Cohen's d: v0=%d, v2=%d (A4/suspected excluded)"
          % (n_v0, n_v2))
    print()

    rows = []
    for j, fn in enumerate(feat_names):
        d = cohens_d(X[v0mask, j], X[v2mask, j])
        rows.append({"feature": fn, "d": round(d, 4), "abs_d": round(abs(d), 4),
                    "bin": label(d), "in_trusted_only": fn in trusted_set,
                    "in_suspected_only": fn in suspected_set})
    rows.sort(key=lambda r: r["abs_d"], reverse=True)

    n_scanned = len(rows)
    print("[coverage] features scanned: %d (must equal 69: %s)"
          % (n_scanned, n_scanned == 69))
    assert n_scanned == 69, "expected exactly 69 features, got %d" % n_scanned

    print("\n[full table] |d| descending, Cohen bin, trusted_only / suspected_only membership")
    hdr = "%-4s %-28s %+8s  %-13s %-14s %-16s" % (
        "rk", "feature", "d", "bin", "in_trusted", "in_suspected")
    print(hdr)
    for rk, r in enumerate(rows, 1):
        print("%-4d %-28s %+8.3f  %-13s %-14s %-16s"
              % (rk, r["feature"], r["d"], r["bin"], r["in_trusted_only"], r["in_suspected_only"]))

    bin_counts = {"small": 0, "medium": 0, "medium-large": 0, "large": 0}
    for r in rows:
        bin_counts[r["bin"]] += 1
    print("\n[bin counts] small(<%.1f)=%d  medium(%.1f-%.1f)=%d  medium-large(%.1f-%.1f)=%d  large(>=%.1f)=%d  (sum=%d)"
          % (D_SMALL, bin_counts["small"], D_SMALL, D_MEDIUM, bin_counts["medium"],
             D_MEDIUM, D_LARGE, bin_counts["medium-large"], D_LARGE, bin_counts["large"],
             sum(bin_counts.values())))

    # ---- cross-check: the 4 previously-known confounded features ----
    KNOWN_TOP10_D = {  # recorded in the original run's rf_importance_top10
        "iso_current_mean": 0.872, "pm_gap_mean": 5.576,
        "pm_power_mean": 0.873, "pm_current_mean": 0.873,
    }
    print("\n[cross-check] known top-10 confounded features vs this full scan")
    by_name = {r["feature"]: r for r in rows}
    cross_check_ok = True
    cross_check_detail = {}
    for fn, orig_d in KNOWN_TOP10_D.items():
        new_d = by_name[fn]["d"]
        # the original run stored d rounded to 3 decimals; this scan stores 4.
        # Compare at the original's precision (3 decimals) - not raw 1e-6 -
        # otherwise identical values (e.g. 0.8717 vs 0.872) falsely mismatch.
        match = abs(round(new_d, 3) - orig_d) < 1e-9
        cross_check_ok &= match
        still_large = by_name[fn]["bin"] == "large"
        cross_check_ok &= still_large
        cross_check_detail[fn] = {"original_d": orig_d, "rescanned_d": new_d,
                                  "d_matches": match, "still_large": still_large}
        print("  %-20s original_d=%+.3f  rescanned_d=%+.3f  match=%s  still_large=%s"
              % (fn, orig_d, new_d, match, still_large))
    print("  overall cross-check consistent: %s" % cross_check_ok)
    if not cross_check_ok:
        print("  [!!] cross-check FAILED - d-values or bin classification diverged from the")
        print("       original top-10 check; investigate cohens_d()/filtering reuse before trusting this scan.")

    # ---- hidden confounding: large-d features NOT in the original top-10 ----
    known_names = set(KNOWN_TOP10_D.keys())
    hidden = [r for r in rows if r["bin"] == "large" and r["feature"] not in known_names]
    print("\n[hidden-confounding candidates] large-|d| (>=%.1f) features NOT in the "
          "original importance top-10: %d found" % (D_LARGE, len(hidden)))
    if hidden:
        for r in hidden:
            where = []
            if r["in_trusted_only"]:
                where.append("trusted_only")
            if r["in_suspected_only"]:
                where.append("suspected_only")
            if not where:
                where.append("!!BUG: in neither subset!!")
            print("  - %-28s d=%+.3f  present_in=%s" % (r["feature"], r["d"], "+".join(where)))
        in_trusted = [r["feature"] for r in hidden if r["in_trusted_only"]]
        bug_rows = [r["feature"] for r in hidden if not r["in_trusted_only"] and not r["in_suspected_only"]]
        if bug_rows:
            print("  [!!] BUG: feature(s) absent from BOTH trusted_only and suspected_only: %s"
                  % bug_rows)
        if in_trusted:
            print("  [FLAG] %d hidden-confounding candidate(s) currently sit inside trusted_only"
                  " (65) and were treated as attack-signal without being checked: %s"
                  % (len(in_trusted), in_trusted))
        else:
            print("  [ok] none of the hidden-confounding candidates are inside trusted_only.")
    else:
        print("  none found -> no hidden confound outside top-10 -> existing trusted_only(65) reliability kept.")

    # ---- persist: ADD ONLY 'batch_sensitivity_full_scan', nothing else touched ----
    with open(RESULTS_JSON) as f:
        full_json = json.load(f)
    full_json["batch_sensitivity_full_scan"] = {
        "diagnostic_only_no_retrain": True,
        "normal_batch_sizes": {"v0": n_v0, "v2": n_v2},
        "n_features_scanned": n_scanned,
        "bins": {"small_lt_0.2": bin_counts["small"], "medium_0.2_0.5": bin_counts["medium"],
                "medium_large_0.5_0.8": bin_counts["medium-large"], "large_ge_0.8": bin_counts["large"]},
        "all_features": rows,
        "known_top10_confounded_cross_check": {
            "consistent_with_original": cross_check_ok, "detail": cross_check_detail,
        },
        "hidden_confounding_candidates": [
            {"feature": r["feature"], "d": r["d"], "in_trusted_only": r["in_trusted_only"],
             "in_suspected_only": r["in_suspected_only"]} for r in hidden
        ],
        "hidden_confounding_in_trusted_only": [r["feature"] for r in hidden if r["in_trusted_only"]],
    }
    with open(RESULTS_JSON, "w") as f:
        json.dump(full_json, f, indent=2)
    print("\n[saved] 'batch_sensitivity_full_scan' key added to", RESULTS_JSON,
          "(all other keys unchanged)")


if __name__ == "__main__":
    main()
