#!/usr/bin/env python3
"""A4-MV/A4-SV baseline ML (prompt 4, evaluation step 2/2).

Same standard as A1/A2/A3/A4: LogisticRegression + RandomForest + XGBoost,
StratifiedKFold(5) x seed(0,1,2). Two independent binary tasks (both share
the same 60-session normal pool):
  normal(0) vs A4-MV(1)   - 60 + 64 = 124 rows
  normal(0) vs A4-SV(2)   - 60 + 24 = 84  rows
each evaluated on 3 scopes (S-ISO / S-OCPP / S-CROSS) from a4mv_features.csv.

Also runs a genuine batchA/batchB Leave-One-Batch-Out (both batches are
real, independent collection runs with different plan seeds - see
A4MV_progress_log.md) to check the S-CROSS result isn't a batch artifact,
same discipline A1/A4/A2/A3 all applied to their own single/multi-batch
questions.

Usage: python3 a4mv_train_eval.py
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import sys  # noqa: E401
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = (0, 1, 2)
K = 5


def load():
    X = pd.read_csv(os.path.join(RESULTS_ROOT, "A3-MV-SC", "a4mv_features.csv"))
    m = pd.read_csv(os.path.join(RESULTS_ROOT, "A3-MV-SC", "a4mv_meta.csv"))
    assert list(X["session_id"]) == list(m["session_id"]), "feature/meta row misalignment"
    feat_cols = [c for c in X.columns if c != "session_id"]
    return X, m, feat_cols


def scopes_from_prefix(feat_cols):
    iso_cols = [c for c in feat_cols if c.startswith("iso_") or c.startswith("n_iso")]
    ocpp_cols = [c for c in feat_cols if c.startswith("ocpp_") or c.startswith("n_ocpp")]
    cross_cols = [c for c in feat_cols if c.startswith("cross_")]
    assert set(iso_cols) | set(ocpp_cols) | set(cross_cols) == set(feat_cols), "uncategorized columns"
    return {"S-ISO": iso_cols, "S-OCPP": ocpp_cols, "S-CROSS": iso_cols + ocpp_cols + cross_cols}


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


def eval_kfold(X, y, seeds=SEEDS, k=K):
    results = {m: [] for m in ("LogisticRegression", "RandomForest", "XGBoost")}
    for seed in seeds:
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        for tr, te in skf.split(X, y):
            n_pos = int(y[tr].sum()); n_neg = len(tr) - n_pos
            spw = (n_neg / n_pos) if n_pos else 1.0
            for name, clf in build_models(seed, spw).items():
                clf.fit(X[tr], y[tr])
                pred = clf.predict(X[te])
                proba = clf.predict_proba(X[te])[:, 1]
                results[name].append(dict(
                    precision=precision_score(y[te], pred, zero_division=0),
                    recall=recall_score(y[te], pred, zero_division=0),
                    f1=f1_score(y[te], pred, zero_division=0),
                    auroc=roc_auc_score(y[te], proba) if len(set(y[te])) == 2 else float("nan"),
                ))
    return results


def summarize(results):
    rows = []
    for model, folds in results.items():
        d = pd.DataFrame(folds)
        row = {"model": model}
        for metric in ("precision", "recall", "f1", "auroc"):
            row[f"{metric}_mean"] = d[metric].mean()
            row[f"{metric}_std"] = d[metric].std()
        rows.append(row)
    return pd.DataFrame(rows)


def lobo_check(df, feat_cols, y_col="label", pos_label=1):
    """Train on batchA-only, test on batchB-only (and vice versa), RF only,
    same recipe. Reports recall on the held-out batch's attack rows +
    accuracy on its normal rows, pooled from BOTH directions for one FPR."""
    rows = []
    for held_out, train_on in (("batchB", "batchA"), ("batchA", "batchB")):
        tr = df[df.batch == train_on]
        te = df[df.batch == held_out]
        Xtr, ytr = tr[feat_cols].to_numpy(dtype=float), (tr[y_col] == pos_label).astype(int).to_numpy()
        Xte, yte = te[feat_cols].to_numpy(dtype=float), (te[y_col] == pos_label).astype(int).to_numpy()
        n_pos, n_neg = int(ytr.sum()), int((ytr == 0).sum())
        spw = n_neg / n_pos if n_pos else 1.0
        clf = build_models(42, spw)["RandomForest"]
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xte)
        rows.append(dict(held_out=held_out, trained_on=train_on,
                          recall=recall_score(yte, pred, zero_division=0),
                          fpr=float(((pred == 1) & (yte == 0)).sum() / max(1, (yte == 0).sum()))))
    return pd.DataFrame(rows)


def run_task(name, df, feat_cols_by_scope, y_col, pos_label):
    sub = df[(df[y_col] == 0) | (df[y_col] == pos_label)].copy()
    y = (sub[y_col] == pos_label).astype(int).to_numpy()
    print(f"\n{'='*92}\n{name}  (n={len(sub)}: normal={int((y==0).sum())} attack={int(y.sum())})\n{'='*92}")
    all_rows = []
    for scope_name, cols in feat_cols_by_scope.items():
        X = sub[cols].to_numpy(dtype=float)
        res = eval_kfold(X, y)
        summ = summarize(res)
        summ.insert(0, "scope", scope_name)
        summ.insert(0, "task", name)
        print(f"\n--- {scope_name} ({len(cols)} features) ---")
        print(summ.drop(columns=["task"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        all_rows.append(summ)

    print(f"\n--- LOBO (batchA<->batchB), S-CROSS, RandomForest ---")
    lobo = lobo_check(sub, feat_cols_by_scope["S-CROSS"], y_col=y_col, pos_label=pos_label)
    print(lobo.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return pd.concat(all_rows, ignore_index=True), lobo


def main():
    X, m, feat_cols = load()
    df = m.merge(X, on="session_id")
    scopes = scopes_from_prefix(feat_cols)
    print(f"loaded {len(df)} sessions, {len(feat_cols)} features, scopes: "
          f"{ {k: len(v) for k, v in scopes.items()} }")

    mv_table, mv_lobo = run_task("normal vs A4-MV", df, scopes, "label", 1)
    sv_table, sv_lobo = run_task("normal vs A4-SV", df, scopes, "label", 2)

    out = pd.concat([mv_table, sv_table], ignore_index=True)
    out.to_csv(os.path.join(results_dir("A3-MV-SC"), "a4mv_scope_model_comparison.csv"), index=False)
    lobo_out = pd.concat(
        [mv_lobo.assign(task="normal vs A4-MV"), sv_lobo.assign(task="normal vs A4-SV")], ignore_index=True)
    lobo_out.to_csv(os.path.join(results_dir("A3-MV-SC"), "a4mv_lobo.csv"), index=False)
    print("\nsaved -> a4mv_scope_model_comparison.csv, a4mv_lobo.csv")


if __name__ == "__main__":
    main()
