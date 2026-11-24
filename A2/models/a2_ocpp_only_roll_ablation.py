#!/usr/bin/env python3
"""A2 confound check: is "cross-protocol correspondence" the real driver of
S-CROSS's F1 jump (0.29 -> 0.85), or is it actually just the 6-second
TRAILING ROLLING WINDOW that only S-CROSS gets (a2_feature_extract.py's
XROLL=6, applied only to xf_* columns) - while S-ISO/S-OCPP/S-CONCAT are all
stuck on raw 1-second counts, against a ~5-second attack label window?

This builds two NEW scopes that reuse a2_feature_extract.py's exact rolling
recipe (`.rolling(XROLL, min_periods=1).sum()`, computed per round so a
window never crosses a round boundary - verbatim from
a2_feature_extract.py:64-66) but applied to the RAW channel columns
themselves, not to any cross-protocol derived column:

  S-OCPP+roll6 : ocpp_* (64 raw) + roll6(ocpp_*) (64 rolled) = 128, ZERO ISO
                 information anywhere - the direct test the reviewer asked for.
  S-ISO+roll6  : iso15118_* (36 raw) + roll6(iso15118_*) (36 rolled) = 72,
                 ZERO OCPP information (secondary/optional check).

Both scopes are built from a2_baseline_v2.load()'s EXISTING comb/meta tables
(no re-extraction from raw round files - a2_round*.csv on disk turned out to
be off-by-one-per-round vs the committed a2_meta.csv row counts, so they are
NOT used here; rolling is applied directly to the already-verified
a2_features_combined.csv raw ocpp_*/iso15118_* columns, grouped by
source_round, in their existing (contiguous, chronological) row order).

Model/eval: identical recipe to a2_baseline_v2.py (LogReg+RF+XGBoost,
GroupKFold(5)=Leave-One-Round-Out, seeds 0/1/2) - reused via import, not
reimplemented.

Usage: python3 a2_ocpp_only_roll_ablation.py
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from a2_baseline_v2 import load, eval_loro, summarize_overall, build_models  # noqa: E402 (reused, not re-derived)

import sys  # noqa: E401
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
HERE = os.path.dirname(os.path.abspath(__file__))
XROLL = 6  # verbatim from a2_feature_extract.py:40


def add_roll6(df, cols, groups):
    """Trailing XROLL-sum per column, computed independently within each
    round (groups) - same rolling call as a2_feature_extract.py:64-66."""
    out = {}
    g = pd.Series(groups)
    for c in cols:
        rolled = df[c].groupby(g).transform(lambda s: s.rolling(XROLL, min_periods=1).sum())
        out[f"{c}_roll6"] = rolled.to_numpy(dtype=float)
    return pd.DataFrame(out, index=df.index)


def run_scope(name, X, y, groups):
    print(f"\n----- scope: {name} ({X.shape[1]} features) -----")
    overall, _ = eval_loro(X, y, groups)
    summ = summarize_overall(overall)
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    summ.insert(0, "scope", name)
    return summ


def main():
    comb, meta, y, groups, iso_cols, ocpp_cols = load()

    ocpp_roll = add_roll6(comb, ocpp_cols, groups)
    iso_roll = add_roll6(comb, iso_cols, groups)

    X_ocpp_plus_roll = pd.concat([comb[ocpp_cols], ocpp_roll], axis=1).to_numpy(dtype=float)
    X_iso_plus_roll = pd.concat([comb[iso_cols], iso_roll], axis=1).to_numpy(dtype=float)

    print("=" * 100)
    print("A2 OCPP-only(+roll6) / ISO-only(+roll6) ablation - zero cross-protocol info, same rolling trick")
    print("=" * 100)
    print(f"S-OCPP+roll6: {ocpp_roll.shape[1]} rolled + {len(ocpp_cols)} raw = {X_ocpp_plus_roll.shape[1]} total, "
          f"ZERO iso15118_* columns present")
    print(f"S-ISO+roll6:  {iso_roll.shape[1]} rolled + {len(iso_cols)} raw = {X_iso_plus_roll.shape[1]} total, "
          f"ZERO ocpp_* columns present")

    all_rows = []
    all_rows.append(run_scope("S-OCPP+roll6(128, no ISO)", X_ocpp_plus_roll, y, groups))
    all_rows.append(run_scope("S-ISO+roll6(72, no OCPP)", X_iso_plus_roll, y, groups))

    table = pd.concat(all_rows, ignore_index=True)
    out_csv = os.path.join(results_dir("A2", "a2_v2_20260908"), "a2_ocpp_iso_roll6_ablation.csv")
    table.to_csv(out_csv, index=False)
    print("\nsaved ->", out_csv)

    # ---- RF feature_importances_ for S-OCPP+roll6, to see WHICH rolled column
    # does the work (fit once on full data, same convention as a2_importance_
    # and_fp_analysis.py) ----
    rf = build_models(seed=0, scale_pos_weight=1.0)["RandomForest"]
    rf.fit(X_ocpp_plus_roll, y)
    cols_all = ocpp_cols + list(ocpp_roll.columns)
    imp = pd.Series(rf.feature_importances_, index=cols_all).sort_values(ascending=False)
    print("\n" + "=" * 100)
    print("RF feature_importances_ top 15, S-OCPP+roll6 (128 features, seed=0, fit on full data)")
    print("=" * 100)
    print(imp.head(15).to_string(float_format=lambda v: f"{v:.4f}"))
    imp_out = os.path.join(results_dir("A2", "a2_v2_20260908"), "a2_ocpp_roll6_rf_importance.csv")
    imp.rename("importance").rename_axis("feature").reset_index().to_csv(imp_out, index=False)
    print("saved ->", imp_out)


if __name__ == "__main__":
    main()
