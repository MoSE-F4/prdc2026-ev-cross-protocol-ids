#!/usr/bin/env python3
"""A2 Cross-scope RF feature_importances_ + LORO false-positive drill-down.

No new attack data / no new collection - reuses a2_baseline_v2.py's own
load()/build_models()/GroupKFold(5, groups=source_round) exactly (same
hyperparameters, same leakage-safe LORO split already used for the paper's
headline numbers). Two things this script adds on top of what a2_baseline_v2.py
already prints:
  (1) fits RandomForest(seed=0) ONCE on the FULL S-CROSS (106-feature) dataset
      to read off feature_importances_ (a2_baseline_v2.py never persisted this
      for the LORO-safe model - only the older single-split baseline (not included) did, on a
      single 70/30 split, printed in its own stdout/README, not saved to a file).
  (2) captures out-of-fold (OOF) predictions from the SAME LORO CV a2_baseline_v2
      already runs, to find WHICH normal rows RandomForest/LogisticRegression
      false-positive on, and inspect their context in the raw round CSVs.

Usage: python3 a2_importance_and_fp_analysis.py
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from a2_baseline_v2 import load, build_models, XF_COLS  # noqa: E402 (reused, not re-derived)

import sys  # noqa: E401
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
HERE = os.path.dirname(os.path.abspath(__file__))


def protocol_of(name):
    if name.startswith("xf_"):
        return "cross(xf_*)"
    if name.startswith("iso15118_"):
        return "ISO15118"
    if name.startswith("ocpp_"):
        return "OCPP"
    return "?"


def main():
    comb, meta, y, groups, iso_cols, ocpp_cols = load()
    cross_cols = iso_cols + ocpp_cols + XF_COLS
    X = comb[cross_cols].to_numpy(dtype=float)

    # ---- (1) RF feature_importances_ on full S-CROSS, same recipe as the LORO model ----
    rf = build_models(seed=0, scale_pos_weight=1.0)["RandomForest"]
    rf.fit(X, y)
    imp = pd.Series(rf.feature_importances_, index=cross_cols).sort_values(ascending=False)
    imp_df = imp.reset_index()
    imp_df.columns = ["feature", "importance"]
    imp_df["protocol"] = imp_df["feature"].map(protocol_of)
    imp_df["rank"] = np.arange(1, len(imp_df) + 1)

    print("=" * 100)
    print("RF feature_importances_ (S-CROSS, 106 features, seed=0, fit on full 17,984-row dataset)")
    print("=" * 100)
    print(imp_df.head(15).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    imp_df.to_csv(os.path.join(results_dir("A2"), "a2_cross_rf_feature_importance.csv"), index=False)

    xf_ranks = imp_df[imp_df.feature.isin(XF_COLS)][["feature", "rank", "importance"]]
    print("\nxf_* (cross-consistency) feature ranks within the full 106:")
    print(xf_ranks.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nsum of top-3 importances: {imp_df.head(3).importance.sum():.4f}"
          f"  |  sum of all xf_* importances: {imp_df[imp_df.feature.isin(XF_COLS)].importance.sum():.4f}"
          f"  (out of {len(XF_COLS)} xf_* features vs {len(cross_cols)} total)")

    # ---- (2) LORO OOF predictions (seed=0) -> false positives ----
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(X, y, groups=groups))
    oof_pred = {"RandomForest": np.zeros(len(y), dtype=int), "LogisticRegression": np.zeros(len(y), dtype=int)}
    for tr, te in splits:
        n_pos = int(y[tr].sum()); n_neg = len(tr) - n_pos
        spw = (n_neg / n_pos) if n_pos else 1.0
        models = build_models(seed=0, scale_pos_weight=spw)
        for name in oof_pred:
            clf = models[name]
            clf.fit(X[tr], y[tr])
            oof_pred[name][te] = clf.predict(X[te])

    out = meta.copy()
    out["y_true"] = y
    for name in oof_pred:
        out[f"pred_{name}"] = oof_pred[name]

    print("\n" + "=" * 100)
    print("LORO(seed=0) confusion matrix + false positives, S-CROSS scope")
    print("=" * 100)
    for name in oof_pred:
        pred = oof_pred[name]
        tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
        fn = int(((y == 1) & (pred == 0)).sum()); tn = int(((y == 0) & (pred == 0)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        print(f"{name:20s} TP={tp} FP={fp} FN={fn} TN={tn}  precision={prec:.4f}")

    for name in oof_pred:
        fp_mask = (y == 0) & (oof_pred[name] == 1)
        fp_rows = out[fp_mask].copy()
        print(f"\n--- {name}: {len(fp_rows)} false positives, by source_round ---")
        print(fp_rows["source_round"].value_counts().to_string())
        fp_rows_full = comb.loc[fp_rows.index, ["row_id"] + XF_COLS]
        merged = fp_rows.merge(fp_rows_full, on="row_id")
        cols_show = ["row_id", "timestamp", "source_round"] + XF_COLS
        merged.to_csv(os.path.join(results_dir("A2"), f"a2_cross_fp_{name}.csv"), index=False)
        print(f"  saved -> a2_cross_fp_{name}.csv  (first 10 rows below)")
        print(merged[cols_show].head(10).to_string(index=False))

    out.to_csv(os.path.join(results_dir("A2"), "a2_cross_loro_oof_predictions.csv"), index=False)
    print("\nsaved full OOF predictions -> a2_cross_loro_oof_predictions.csv")


if __name__ == "__main__":
    main()
