# -*- coding: utf-8 -*-
"""A2 (Session Hijacking / IdToken replay) re-train/re-eval - new cross-attack
model standard (2026-09-08) + leakage-safe evaluation.

Reuses the EXISTING a2_features_{iso,ocpp,combined}.csv + a2_meta.csv (17,988
rows: normal=16,996/hijack=992, 5 rounds from the docker/ev0/EVerest
2026.10.0-dev@a5d355d collection - verified in the Phase-1 report, not
re-extracted here) produced by a2_feature_extract.py.

Leakage fix (why this script exists, not the earlier single-split baseline (not included in this release)):
  the earlier single-split baseline (not included in this release) used a single train_test_split(stratify=y) over raw ROWS.
  Each row is one SECOND, and xf_*_roll columns are a trailing 6-second
  window WITHIN a round, so adjacent rows in the same round are strongly
  correlated - a plain row-level split lets the same round's rows land on
  both sides of train/test, leaking round-specific structure. Fix: GroupKFold
  (groups=source_round, n_splits=5) = Leave-One-Round-Out; a round's rows
  are NEVER split across train/test. This reuses the grouped-split design
  of an earlier script (not included in this release) - only the model
  standard changes here (that script's own data source no longer exists
  on disk; this one reads the current,
  Phase-1-verified a2_features_*.csv/a2_meta.csv instead).

GroupKFold has no random_state (the 5 rounds deterministically map to 5
folds - there is only one way to leave-one-round-out with exactly 5 groups
and 5 folds), so "5-fold x 3 seed" here means: the SAME 5 LORO folds are
reused for all 3 seeds, and only the model's own internal randomness (RF
bootstrap sampling/feature subsampling, XGBoost row/col subsampling) varies
by seed - mean+-std across seeds captures model-internal variance, not
split variance (there is no split variance to capture with 5 fixed groups).

4 scopes (this is the paper's central evidence, not incidental - the gap
between (3) and (4) IS the "naive concat isn't enough, cross-protocol
correspondence is what works" claim):
  S-ISO         : iso15118_* only (36)
  S-OCPP        : ocpp_* only (64)
  S-CONCAT      : iso15118_* + ocpp_* simple union (100) - "naive concat"
  S-CROSS       : S-CONCAT + xf_* (106) - "concat + cross-protocol features"

Confound: A2 has 5 real collection rounds (unlike A4's single attack batch),
so a genuine round-level Leave-One-Round-Out is possible and IS what
GroupKFold above already performs. Additionally computes per-round Cohen's d
(round r's NORMAL rows vs the other 4 rounds' pooled NORMAL rows) to check
for a round-identity fingerprint independent of the attack signal - same
normal-only-rows convention A4 used for its v0-vs-v2 check, generalized to
5 rounds.

n_jobs=1 + BLAS thread caps fixed from the start (same 48-core thread-storm
regression already hit for A1/A4).

Usage: python3 a2_baseline_v2.py
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import sys  # noqa: E401
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = results_dir("A2", "a2_v2_20260908")
os.makedirs(RESULTS_DIR, exist_ok=True)

SEEDS = (0, 1, 2)
XF_COLS = ["xf_ocpp_conn", "xf_iso_conn", "xf_gap", "xf_ocpp_conn_roll", "xf_gap_roll", "xf_tx_roll"]


def load():
    comb = pd.read_csv(os.path.join(RESULTS_ROOT, "A2", "a2_features_combined.csv"))
    meta = pd.read_csv(os.path.join(RESULTS_ROOT, "A2", "a2_meta.csv"))
    assert list(comb["row_id"]) == list(meta["row_id"]), "feature/meta row misalignment"
    iso_cols = [c for c in comb.columns if c.startswith("iso15118_")]
    ocpp_cols = [c for c in comb.columns if c.startswith("ocpp_")]
    assert len(iso_cols) == 36 and len(ocpp_cols) == 64, (len(iso_cols), len(ocpp_cols))
    assert all(c in comb.columns for c in XF_COLS)
    y = meta["label"].to_numpy(dtype=int)
    groups = meta["source_round"].to_numpy()
    return comb, meta, y, groups, iso_cols, ocpp_cols


def build_models(seed, scale_pos_weight):
    return {
        "LogisticRegression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=1),
        "XGBoost": XGBClassifier(
            n_estimators=300, random_state=seed, scale_pos_weight=scale_pos_weight,
            eval_metric="logloss", use_label_encoder=False, verbosity=0, n_jobs=1),
    }


def cohens_d(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    pooled_std = np.sqrt(((na - 1) * a.std(ddof=1) ** 2 + (nb - 1) * b.std(ddof=1) ** 2) / (na + nb - 2))
    return float((a.mean() - b.mean()) / pooled_std) if pooled_std else 0.0


def eval_loro(X, y, groups, seeds=SEEDS):
    """GroupKFold(5, groups=round) LORO, repeated per seed (model-internal
    randomness only - see module docstring). Returns per-model: overall OOF
    metrics per seed (for mean+-std) AND per-round per-seed F1 (for the
    per-round confound/consistency table)."""
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(X, y, groups=groups))  # identical every call - no randomness in GroupKFold
    held_out_round = [groups[te][0] for _, te in splits]

    overall = {m: [] for m in ("LogisticRegression", "RandomForest", "XGBoost")}
    per_round = {m: {r: [] for r in held_out_round} for m in overall}

    for seed in seeds:
        for name in overall:
            oof_pred = np.zeros(len(y), dtype=int)
            oof_proba = np.zeros(len(y), dtype=float)
            for (tr, te), rnd in zip(splits, held_out_round):
                n_pos = int(y[tr].sum()); n_neg = len(tr) - n_pos
                spw = (n_neg / n_pos) if n_pos else 1.0
                clf = build_models(seed, spw)[name]
                clf.fit(X[tr], y[tr])
                oof_pred[te] = clf.predict(X[te])
                oof_proba[te] = clf.predict_proba(X[te])[:, 1]
                per_round[name][rnd].append(dict(
                    seed=seed,
                    f1=f1_score(y[te], oof_pred[te], zero_division=0),
                    recall=recall_score(y[te], oof_pred[te], zero_division=0),
                    precision=precision_score(y[te], oof_pred[te], zero_division=0),
                ))
            overall[name].append(dict(
                precision=precision_score(y, oof_pred, zero_division=0),
                recall=recall_score(y, oof_pred, zero_division=0),
                f1=f1_score(y, oof_pred, zero_division=0),
                auroc=roc_auc_score(y, oof_proba),
            ))
    return overall, per_round


def summarize_overall(overall):
    rows = []
    for model, seed_runs in overall.items():
        d = pd.DataFrame(seed_runs)
        row = {"model": model}
        for metric in ("precision", "recall", "f1", "auroc"):
            row[f"{metric}_mean"] = d[metric].mean()
            row[f"{metric}_std"] = d[metric].std()
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_per_round(per_round):
    rows = []
    for model, by_round in per_round.items():
        for rnd, recs in by_round.items():
            d = pd.DataFrame(recs)
            rows.append(dict(model=model, round=rnd,
                              f1_mean=d["f1"].mean(), f1_std=d["f1"].std(),
                              recall_mean=d["recall"].mean(), precision_mean=d["precision"].mean()))
    return pd.DataFrame(rows)


def main():
    comb, meta, y, groups, iso_cols, ocpp_cols = load()
    print("=" * 92)
    print("A2 retrain/re-evaluation - new model standard(LogReg+RF+XGBoost) + GroupKFold(round) LORO")
    print("=" * 92)
    print(f"Total {len(y)} rows | normal={int((y==0).sum())} hijack={int((y==1).sum())} | "
          f"rounds: {dict(pd.Series(groups).value_counts().sort_index())}")

    scopes = {
        "S-ISO": iso_cols,
        "S-OCPP": ocpp_cols,
        "S-CONCAT (concat)": iso_cols + ocpp_cols,
        "S-CROSS (concat+cross)": iso_cols + ocpp_cols + XF_COLS,
    }

    all_overall = {}
    all_per_round = {}
    for scope_name, cols in scopes.items():
        X = comb[cols].to_numpy(dtype=float)
        print(f"\n----- scope: {scope_name} ({len(cols)} features) -----")
        overall, per_round = eval_loro(X, y, groups)
        summ = summarize_overall(overall)
        print(summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        summ.insert(0, "scope", scope_name)
        all_overall[scope_name] = summ
        all_per_round[scope_name] = summarize_per_round(per_round)

    scope_table = pd.concat(all_overall.values(), ignore_index=True)
    scope_table.to_csv(os.path.join(RESULTS_DIR, "a2_scope_model_comparison_LORO.csv"), index=False)

    # ---- (a) vs (b) gap check: the paper's central claim ----
    print("\n" + "=" * 92)
    print("S-CONCAT (simple concat) vs S-CROSS (concat+cross) F1 gap (RandomForest)")
    print("=" * 92)
    rf_concat = all_overall["S-CONCAT (concat)"].set_index("model").loc["RandomForest", "f1_mean"]
    rf_cross = all_overall["S-CROSS (concat+cross)"].set_index("model").loc["RandomForest", "f1_mean"]
    print(f"S-CONCAT F1={rf_concat:.4f}  ->  S-CROSS F1={rf_cross:.4f}  "
          f"(gap +{rf_cross-rf_concat:.4f}, {(rf_cross/rf_concat-1)*100:.0f}% improvement)")

    # ---- per-round breakdown (LORO consistency) ----
    print("\n" + "=" * 92)
    print("(b-1) per-round LORO performance (S-CROSS scope, F1 per held-out round)")
    print("=" * 92)
    pr_cross = all_per_round["S-CROSS (concat+cross)"]
    pr_cross.to_csv(os.path.join(RESULTS_DIR, "a2_per_round_LORO_f1.csv"), index=False)
    print(pr_cross.pivot(index="round", columns="model", values="f1_mean")
          .to_string(float_format=lambda v: f"{v:.4f}"))

    # ---- (b-2) per-round Cohen's d confound check (normal rows only) ----
    print("\n" + "=" * 92)
    print("(b-2) per-round Cohen's d confound check (normal rows only, round r vs remaining 4 rounds pooled)")
    print("=" * 92)
    feat_cols = iso_cols + ocpp_cols + XF_COLS
    normal_mask = y == 0
    d_rows = []
    for rnd in sorted(pd.unique(groups)):
        in_r = normal_mask & (groups == rnd)
        out_r = normal_mask & (groups != rnd)
        for c in feat_cols:
            d_rows.append(dict(round=rnd, feature=c,
                                cohens_d=cohens_d(comb.loc[in_r, c].values, comb.loc[out_r, c].values)))
    d_df = pd.DataFrame(d_rows)
    d_df["abs_d"] = d_df["cohens_d"].abs()
    d_df.to_csv(os.path.join(RESULTS_DIR, "a2_per_round_cohens_d.csv"), index=False)
    summary_d = d_df.groupby("round")["abs_d"].apply(lambda s: int((s >= 0.8).sum())).rename("n_large_d(|d|>=0.8)")
    print(f"(number of large-d features per round out of {len(feat_cols)} features)")
    print(summary_d.to_string())
    top_per_round = d_df.sort_values("abs_d", ascending=False).groupby("round").head(3)
    print("\ntop-3 |d| features per round:")
    print(top_per_round[["round", "feature", "cohens_d"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\n" + "=" * 92)
    print(f"Saved to: {os.path.abspath(RESULTS_DIR)}/")
    for fn in sorted(os.listdir(RESULTS_DIR)):
        print(f"  - {fn}")
    print("=" * 92)


if __name__ == "__main__":
    main()
