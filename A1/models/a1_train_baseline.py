#!/usr/bin/env python3
"""A1 baseline ML - ISO-only / OCPP-only / combined 3-scope comparison across
LogisticRegression / RandomForest / XGBoost.

Data sources (already extracted, not recomputed here):
  attack (label=1): Attack_data/batch{1,2}/a1_features_{iso,ocpp,combined}.csv
                     (45 sessions: batch1=24, batch2=21)
  normal (label=0): a1_features_{iso,ocpp,combined}_normal.csv + a1_meta_normal.csv
                     (165 sessions: v0=90, v2=75)

v0 has no usable ISO-side data (a1_meta_normal.csv's iso_data_available=0
for all 90 v0 rows - the v0 capture format predates the RV-topic MQTT
tapping a1_mqtt_inject.py/a1_feature_extract.py rely on). So:
  - ISO-only scope:      v2-normal (75, iso_data_available=1) + attack (45) = 120
  - OCPP-only scope:      v0+v2-normal (165)                  + attack (45) = 210
  - combined scope:      v2-normal (75, needs ISO)             + attack (45) = 120

Evaluation: StratifiedKFold(5) x seed(0,1,2) - same philosophy as A4's
baseline_model/train_baseline.py and A1's own feature_extract.py (session-
level rows => no within-fold leakage by construction), NOT A2's single
70/30 split (A2 has ~18k one-second rows where a single split is fine; A1
has 120-210 session rows, too few for a stable single split).

Hyperparameters follow the A2 baseline convention (see A2/models/a2_baseline_v2.py) exactly where an
equivalent exists:
  RandomForest:  n_estimators=300, class_weight='balanced', random_state=42
  LogisticRegression: StandardScaler pipeline, class_weight='balanced', max_iter=2000
  XGBoost (new, A2 had none): n_estimators=300, random_state=42,
      scale_pos_weight=<fold's own train neg/pos ratio> - class_weight has
      no XGBoost equivalent; scale_pos_weight is the standard substitute,
      recomputed per fold (not from the full pooled set) to avoid leaking
      test-set class balance into training.

Also runs the A1-batch confound check (Cohen's d + Recall-only LOBO across
batch1 vs batch2), same battle-tested method A4 used for its own
single-batch-confound question.

n_jobs=1 everywhere (RF and XGBoost), plus BLAS threads capped to 1 below -
measured on this box (48 cores): n_jobs=-1 spawns a fresh thread pool per
fold (RF and XGBoost each grabbing all cores), balloons to 140+ threads for
a dataset with only 120-210 rows, and the scheduling/context-switch
overhead alone took 12+ minutes with no result; n_jobs=1 finishes the same
run in ~4 seconds. More parallelism is not free - it's a real loss here.

Usage:
  python3 a1_train_baseline.py
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from xgboost import XGBClassifier

import sys  # noqa: E401
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
HERE = os.path.dirname(os.path.abspath(__file__))
BATCH_DIRS = {'batch1': os.path.join(RESULTS_ROOT, 'A1', 'a1_batch1'),
              'batch2': os.path.join(RESULTS_ROOT, 'A1', 'a1_batch2')}
SEEDS = (0, 1, 2)
K = 5

EXCLUDE_META = {'session_id', 'batch', 'label', 'iso_data_available'}


def load_scope(scope):
    """scope in {'iso', 'ocpp', 'combined'}. Returns (df, feat_cols)."""
    attack_parts = []
    for batch, d in BATCH_DIRS.items():
        a = pd.read_csv(os.path.join(d, f'a1_features_{scope}.csv'))
        a['batch'] = batch
        attack_parts.append(a)
    attack = pd.concat(attack_parts, ignore_index=True)
    attack['label'] = 1

    norm = pd.read_csv(os.path.join(RESULTS_ROOT, 'A1', 'normal', f'a1_features_{scope}_normal.csv'))
    norm_meta = pd.read_csv(os.path.join(RESULTS_ROOT, 'A1', 'normal', 'a1_meta_normal.csv'))[['session_id', 'iso_data_available']]
    norm = norm.merge(norm_meta, on='session_id', how='left')
    if scope in ('iso', 'combined'):
        norm = norm[norm['iso_data_available'] == 1].copy()
    norm['batch'] = np.where(norm['session_id'].str.startswith('v0_'), 'v0', 'v2')
    norm['label'] = 0

    df = pd.concat([attack, norm], ignore_index=True)
    feat_cols = [c for c in df.columns if c not in EXCLUDE_META]
    # median-impute any NaNs (A4/A1 convention), label-independent
    df[feat_cols] = df[feat_cols].apply(lambda s: s.fillna(s.median()))
    return df, feat_cols


def build_models(seed, scale_pos_weight):
    return {
        'RandomForest': RandomForestClassifier(
            n_estimators=300, class_weight='balanced', random_state=seed, n_jobs=1),
        'LogisticRegression': make_pipeline(
            StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=2000, random_state=seed)),
        'XGBoost': XGBClassifier(
            n_estimators=300, random_state=seed, scale_pos_weight=scale_pos_weight,
            eval_metric='logloss', use_label_encoder=False, verbosity=0, n_jobs=1),
    }


def eval_kfold(X, y):
    """StratifiedKFold(5) x seed(0,1,2). Returns per-model list of per-fold
    metric dicts (precision/recall/f1/auroc/fpr)."""
    results = {m: [] for m in ('RandomForest', 'LogisticRegression', 'XGBoost')}
    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=seed)
        for tr, te in skf.split(X, y):
            n_pos = int(y[tr].sum())
            n_neg = len(tr) - n_pos
            spw = (n_neg / n_pos) if n_pos else 1.0
            models = build_models(seed, spw)
            for name, clf in models.items():
                clf.fit(X[tr], y[tr])
                pred = clf.predict(X[te])
                proba = clf.predict_proba(X[te])[:, 1]
                tn, fp, fn, tp = confusion_matrix(y[te], pred, labels=[0, 1]).ravel()
                fpr = fp / (fp + tn) if (fp + tn) else 0.0
                results[name].append(dict(
                    precision=precision_score(y[te], pred, zero_division=0),
                    recall=recall_score(y[te], pred, zero_division=0),
                    f1=f1_score(y[te], pred, zero_division=0),
                    auroc=roc_auc_score(y[te], proba),
                    fpr=fpr,
                ))
    return results


def summarize(results):
    rows = []
    for model, folds in results.items():
        d = pd.DataFrame(folds)
        row = {'model': model}
        for metric in ('precision', 'recall', 'f1', 'auroc', 'fpr'):
            row[f'{metric}_mean'] = d[metric].mean()
            row[f'{metric}_std'] = d[metric].std()
        rows.append(row)
    return pd.DataFrame(rows)


def cohens_d(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    pooled_std = np.sqrt(((na - 1) * a.std(ddof=1) ** 2 + (nb - 1) * b.std(ddof=1) ** 2) / (na + nb - 2))
    return float((a.mean() - b.mean()) / pooled_std) if pooled_std else 0.0


def confound_check(df, feat_cols):
    """batch1 vs batch2 Cohen's d (attack rows only) + Recall-only LOBO."""
    attack = df[df['label'] == 1]
    b1 = attack[attack['batch'] == 'batch1']
    b2 = attack[attack['batch'] == 'batch2']
    d_rows = []
    for c in feat_cols:
        d_rows.append({'feature': c, 'cohens_d': cohens_d(b1[c].values, b2[c].values)})
    d_df = pd.DataFrame(d_rows).assign(abs_d=lambda x: x['cohens_d'].abs()).sort_values('abs_d', ascending=False)

    # Recall-only LOBO (see module docstring for why FPR isn't computed here)
    normal = df[df['label'] == 0]
    lobo_rows = []
    for held_out, train_batch in (('batch1', 'batch2'), ('batch2', 'batch1')):
        Xtr = pd.concat([normal[feat_cols], attack[attack['batch'] == train_batch][feat_cols]]).values
        ytr = np.concatenate([np.zeros(len(normal)), np.ones((attack['batch'] == train_batch).sum())])
        Xte = attack[attack['batch'] == held_out][feat_cols].values
        n_pos, n_neg = int(ytr.sum()), int((ytr == 0).sum())
        spw = n_neg / n_pos if n_pos else 1.0
        for name, clf in build_models(42, spw).items():
            clf.fit(Xtr, ytr)
            pred = clf.predict(Xte)
            lobo_rows.append({'held_out_batch': held_out, 'trained_on': train_batch,
                               'model': name, 'n_test': len(Xte), 'recall': recall_score(np.ones(len(Xte)), pred)})
    return d_df, pd.DataFrame(lobo_rows)


def main():
    for scope in ('iso', 'ocpp', 'combined'):
        df, feat_cols = load_scope(scope)
        X = df[feat_cols].values
        y = df['label'].values
        n_attack = int(y.sum())
        n_normal = int((y == 0).sum())
        print(f'\n===== scope: {scope} ({len(df)} sessions: normal={n_normal}, attack={n_attack}; '
              f'{len(feat_cols)} features) =====')
        results = eval_kfold(X, y)
        print(summarize(results).to_string(index=False, float_format=lambda v: f'{v:.4f}'))

        if scope == 'combined':
            print('\n----- A1 batch confound check (combined scope) -----')
            d_df, lobo_df = confound_check(df, feat_cols)
            n_large = (d_df['abs_d'] >= 0.8).sum()
            print(f"batch1 vs batch2 Cohen's d: {n_large}/{len(feat_cols)} features |d|>=0.8 (large)")
            print(d_df.head(10).to_string(index=False, float_format=lambda v: f'{v:.3f}'))
            print('\nRecall-only LOBO (held-out attack batch, trained on the other batch + all normal):')
            print(lobo_df.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
            d_df.to_csv(os.path.join(results_dir('A1'), 'a1_confound_cohens_d.csv'), index=False)
            lobo_df.to_csv(os.path.join(results_dir('A1'), 'a1_confound_lobo.csv'), index=False)


if __name__ == '__main__':
    main()
