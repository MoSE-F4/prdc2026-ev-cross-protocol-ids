#!/usr/bin/env python3
"""Ablation: is AUROC=1.0 attack signal or batch fingerprint?

Reuses train_baseline.py's eval_model()/rf_builder()/svm_builder() verbatim
(same StratifiedKFold(k=5) x 3-seed, session-level CV logic - not
reimplemented) against three feature subsets built from the EXISTING
baseline/features.csv + meta.csv (no re-extraction, no re-parsing of raw logs):

  full           - all features from the original baseline run
  trusted_only   - full minus batch_confound_warning.confounded_in_top10
  suspected_only - only the confounded_in_top10 features

The confounded feature list is read PROGRAMMATICALLY from
the baseline JSON (--baseline-json, default: most recent RESULTS_ROOT/A3-ST-MB/baseline_*.json;
paper run: baseline_20260819.json) (batch_confound_warning.confounded_in_top10) -
never hardcoded, so it stays correct if the original run's flagged set changes.

Judgment (applied per model, independently, NOT mutually exclusive):
  - suspected_only AUROC > 0.9                => batch-leakage strong evidence
  - |full AUROC - trusted_only AUROC| <= 0.05  => attack-signal confidence
    reinforced (dropping the confounded features barely hurts performance)

Persistence: writes ONLY a new top-level "ablation" key into the existing
baseline JSON (paper run: baseline_20260819.json); every other key from the original baseline
run is preserved untouched (loaded, one key added, written back). No
timestamp is embedded in the ablation block, so re-running is exactly
reproducible (the file is byte-identical across runs).
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_baseline import eval_model, rf_builder, svm_builder, FEATURES, META, RESULTS_DIR  # noqa: E402

# paper run: baseline_20260819.json. Default = most recent baseline_*.json in RESULTS_DIR;
# override with --baseline-json when running this script directly.
_BASELINES = sorted(glob.glob(os.path.join(RESULTS_DIR, "baseline_*.json")), key=os.path.getmtime)
RESULTS_JSON = _BASELINES[-1] if _BASELINES else os.path.join(RESULTS_DIR, "baseline_20260819.json")
SEEDS = (0, 1, 2)
K = 5
AUROC_LEAK_THRESHOLD = 0.9
TRUSTED_DROP_TOLERANCE = 0.05


def load_confounded_features():
    with open(RESULTS_JSON) as f:
        d = json.load(f)
    confounded = d["batch_confound_warning"]["confounded_in_top10"]
    return list(confounded), d


def load_xy():
    """Read the EXISTING features.csv/meta.csv verbatim - no re-extraction."""
    Xdf = pd.read_csv(FEATURES)
    m = pd.read_csv(META)
    assert list(Xdf["session_id"]) == list(m["session_id"]), "feature/meta row misalignment"
    y = m["label"].to_numpy()
    feat_names = [c for c in Xdf.columns if c != "session_id"]
    return Xdf, m, y, feat_names


def build_subsets(feat_names, confounded):
    confounded_present = [f for f in confounded if f in feat_names]
    missing = [f for f in confounded if f not in feat_names]
    if missing:
        print("[WARN] confounded feature(s) from results JSON not found in "
              "features.csv (skipped):", missing)
    trusted = [f for f in feat_names if f not in confounded_present]
    return {"full": feat_names, "trusted_only": trusted,
            "suspected_only": confounded_present}


def to_matrix(Xdf, cols):
    X = Xdf[cols].to_numpy(dtype=float)
    if X.size:
        col_med = np.nanmedian(X, axis=0)
        inds = np.where(np.isnan(X))
        if inds[0].size:
            X[inds] = np.take(col_med, inds[1])
    return X


def fmt(d):
    order = ["precision", "recall", "f1", "auroc", "accuracy"]
    return {k: {"mean": round(d[k][0], 4), "std": round(d[k][1], 4)} for k in order if k in d}


def main():
    global RESULTS_JSON
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-json", default=RESULTS_JSON,
                    help="baseline JSON from train_baseline.py (default: most recent baseline_*.json in RESULTS_ROOT/A3-ST-MB; paper run: baseline_20260819.json)")
    RESULTS_JSON = ap.parse_args().baseline_json
    confounded, existing_json = load_confounded_features()
    Xdf, m, y, feat_names = load_xy()
    subsets = build_subsets(feat_names, confounded)

    n_full = len(subsets["full"])
    n_trusted = len(subsets["trusted_only"])
    n_suspected = len(subsets["suspected_only"])
    assert n_trusted + n_suspected == n_full, (
        "trusted_only + suspected_only must equal full: %d + %d != %d"
        % (n_trusted, n_suspected, n_full))

    print("=" * 76)
    print("EV-IDS ablation: batch-confound vs attack-signal (AUROC=1.0 diagnosis)")
    print("=" * 76)
    print("confounded features (from results JSON, batch_confound_warning,")
    print("  programmatically extracted, not hardcoded):", confounded)
    print("feature_set sizes: full=%d, trusted_only=%d, suspected_only=%d "
          "(trusted+suspected=%d == full: %s)"
          % (n_full, n_trusted, n_suspected, n_trusted + n_suspected,
             n_trusted + n_suspected == n_full))
    print()

    results = {}
    rows_for_table = []
    for set_name, cols in subsets.items():
        X = to_matrix(Xdf, cols)
        results[set_name] = {}
        for model_name, builder in (("RandomForest", rf_builder), ("SVM_RBF", svm_builder)):
            d = eval_model(builder, X, y, seeds=SEEDS, k=K)  # reused verbatim
            results[set_name][model_name] = fmt(d)
            rows_for_table.append((set_name, model_name, d))

    # ---- reproducibility-of-original check: 'full' must match the original run ----
    print("[cross-check] 'full' subset vs original baseline_20260819.json metrics")
    orig_metrics = existing_json.get("metrics", {})
    full_matches = True
    for model_name in ("RandomForest", "SVM_RBF"):
        orig = orig_metrics.get(model_name, {})
        new = results["full"][model_name]
        for mkey in ("precision", "recall", "f1", "auroc", "accuracy"):
            if mkey not in orig or mkey not in new:
                continue
            if orig[mkey] != new[mkey]:
                full_matches = False
                print("  MISMATCH %-14s %-10s orig=%s new=%s"
                      % (model_name, mkey, orig[mkey], new[mkey]))
    print("  identical to original run: %s" % ("YES" if full_matches else "NO (pipeline bug!)"))
    assert full_matches, "full-subset ablation results diverged from the original baseline run"

    # ---- results table ----
    print()
    print("[results table] feature_set x model : AUROC / F1 / Precision / Recall (mean+/-std)")
    hdr = "%-16s %-14s %-16s %-16s %-16s %-16s" % (
        "feature_set", "model", "AUROC", "F1", "Precision", "Recall")
    print(hdr)
    for set_name, model_name, d in rows_for_table:
        def cell(k):
            return "%.3f+/-%.3f" % d[k] if k in d else "-"
        print("%-16s %-14s %-16s %-16s %-16s %-16s" % (
            set_name, model_name, cell("auroc"), cell("f1"), cell("precision"), cell("recall")))

    # ---- verdict ----
    print()
    print("[verdict] thresholds: suspected_only AUROC > %.2f => batch-leakage strong "
          "evidence; |full-trusted| AUROC <= %.2f => attack-signal confidence reinforced"
          % (AUROC_LEAK_THRESHOLD, TRUSTED_DROP_TOLERANCE))
    verdicts = {}
    for model_name in ("RandomForest", "SVM_RBF"):
        full_auroc = results["full"][model_name]["auroc"]["mean"]
        trusted_auroc = results["trusted_only"][model_name]["auroc"]["mean"]
        suspected_auroc = results["suspected_only"][model_name]["auroc"]["mean"]
        diff = round(abs(full_auroc - trusted_auroc), 4)
        leak_flag = suspected_auroc > AUROC_LEAK_THRESHOLD
        reinforced_flag = diff <= TRUSTED_DROP_TOLERANCE
        verdicts[model_name] = {
            "full_auroc": full_auroc, "trusted_auroc": trusted_auroc,
            "suspected_auroc": suspected_auroc, "full_trusted_diff": diff,
            "batch_leakage_strong_evidence": bool(leak_flag),
            "attack_signal_confidence_reinforced": bool(reinforced_flag),
        }
        print("  %-14s suspected_only AUROC=%.3f -> batch_leakage_strong_evidence=%s | "
              "|full-trusted|=%.3f -> attack_signal_confidence_reinforced=%s"
              % (model_name, suspected_auroc, leak_flag, diff, reinforced_flag))
        if leak_flag and reinforced_flag:
            print("    -> BOTH flags set (non-exclusive): the batch fingerprint alone")
            print("       predicts well, AND dropping it barely hurts performance ->")
            print("       there is a real, independent attack-signal margin beyond the leak.")
        elif leak_flag:
            print("    -> only batch-leakage flag: suspected features alone separate classes;")
            print("       dropping them was NOT confirmed harmless (attack-signal margin unclear).")
        elif reinforced_flag:
            print("    -> only reinforced flag: dropping confounded features barely hurts,")
            print("       and suspected-only alone is not highly predictive either.")
        else:
            print("    -> neither flag fired: inconclusive at current thresholds.")

    # ---- persist: ADD ONLY the 'ablation' top-level key, everything else untouched ----
    with open(RESULTS_JSON) as f:
        full_json = json.load(f)
    full_json["ablation"] = {
        "source_confound_list": confounded,
        "feature_set_sizes": {"full": n_full, "trusted_only": n_trusted,
                              "suspected_only": n_suspected},
        "cv": {"scheme": "StratifiedKFold_session_level", "k": K, "seeds": list(SEEDS)},
        "thresholds": {"suspected_auroc_leak": AUROC_LEAK_THRESHOLD,
                       "trusted_vs_full_auroc_tolerance": TRUSTED_DROP_TOLERANCE},
        "full_subset_matches_original_run": full_matches,
        "metrics": results,
        "verdict": verdicts,
    }
    with open(RESULTS_JSON, "w") as f:
        json.dump(full_json, f, indent=2)
    print("\n[saved] 'ablation' key added to", RESULTS_JSON, "(all other keys unchanged)")


if __name__ == "__main__":
    main()
