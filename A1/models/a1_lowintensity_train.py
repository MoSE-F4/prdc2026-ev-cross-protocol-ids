#!/usr/bin/env python3
"""A1 low-intensity re-experiment - ML comparison.

Reuses build_models/eval_kfold/summarize/cohens_d from a1_train_baseline.py
verbatim (not re-derived) - same StratifiedKFold(5) x seed(0,1,2), n_jobs=1 +
BLAS thread caps, LogReg/RF/XGBoost trio.

Data assembled from:
  - normal (165, label=0): a1_features_{iso,combined}_normal.csv + a1_meta_normal.csv
  - RV04@30% (15, label=1): Attack_data/batch{1,2}/a1_features_{iso,combined}.csv,
    filtered to rv=='RV04' - the ORIGINAL, unmodified default-intensity batch,
    reused as-is (no re-collection - explicit user instruction).
  - RV01/02/03/04@10%/04@5%/05/06 at (kept-or-lowered) intensity (105 new,
    label=1): Attack_data/lowint_batch{1,2}/a1_features_{iso,combined}.csv.
    RV04's two intensities are collected as two SEPARATE single-RV
    collect_attack_vm.sh runs into the SAME shared batch dir (so
    a1_feature_extract.py's cycle_assignments.csv only ever records rv=
    "RV04", no intensity distinction) - recovered here by mapping each
    session's source attack_*.log filename to its combo via COMBO_ORDER
    (verified against the collection orchestrator's own timestamped log:
    file order == combo order, confirmed exactly for both batches before
    writing this mapping).

Outputs:
  (a) RV04 3-intensity (30/10/5%) x ISO-only vs S-CROSS(combined) table
  (b) RV01/02/03/05/06 (kept-or-lowered intensity) x ISO-only vs S-CROSS table
  (c) 2-batch (lowint_batch1 n=56 vs lowint_batch2 n=49) confound: Cohen's d
      (combined-scope features, attack rows only) + Recall-only LOBO,
      same convention as a1_train_baseline.py's own confound_check()
"""
import os
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from sklearn.metrics import recall_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
from a1_train_baseline import build_models, eval_kfold, summarize, cohens_d  # noqa: E402 (reused, not re-derived)

DATA_DIR = os.path.join(HERE, 'Attack_data')

# verified against the orchestrator's own per-combo start/done log timestamps
# (a1_collect_lowintensity_batches.sh console output) - file sort order ==
# combo order for BOTH batches.
COMBO_ORDER = ['RV01_30pct', 'RV02_15pct', 'RV03_5pct', 'RV04_10pct', 'RV04_5pct', 'RV05_12pct', 'RV06_8pp']


def load_lowint_batch(batch_name, scope):
    feat = pd.read_csv(os.path.join(RESULTS_ROOT, 'A1', 'a1_' + batch_name, f'a1_features_{scope}.csv'))
    meta = pd.read_csv(os.path.join(RESULTS_ROOT, 'A1', 'a1_' + batch_name, 'a1_meta.csv'))
    assert list(feat['session_id']) == list(meta['session_id'])
    # map source_file -> combo via sorted-file-order == COMBO_ORDER
    files_sorted = sorted(meta['source_file'].unique())
    assert len(files_sorted) == len(COMBO_ORDER), (batch_name, files_sorted)
    file_to_combo = dict(zip(files_sorted, COMBO_ORDER))
    meta = meta.copy()
    meta['rv_detail'] = meta['source_file'].map(file_to_combo)
    meta['batch'] = batch_name
    df = feat.merge(meta[['session_id', 'rv_detail', 'batch']], on='session_id')
    df['label'] = 1
    return df


def load_rv04_30pct(scope):
    parts = []
    for b in ('batch1', 'batch2'):
        feat = pd.read_csv(os.path.join(RESULTS_ROOT, 'A1', 'a1_' + b, f'a1_features_{scope}.csv'))
        meta = pd.read_csv(os.path.join(RESULTS_ROOT, 'A1', 'a1_' + b, 'a1_meta.csv'))
        df = feat.merge(meta[['session_id', 'rv']], on='session_id')
        df = df[df['rv'] == 'RV04'].copy()
        df['rv_detail'] = 'RV04_30pct'
        df['batch'] = f'orig_{b}'
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    df['label'] = 1
    return df


def load_normal(scope):
    feat = pd.read_csv(os.path.join(RESULTS_ROOT, 'A1', 'normal', f'a1_features_{scope}_normal.csv'))
    meta = pd.read_csv(os.path.join(RESULTS_ROOT, 'A1', 'normal', 'a1_meta_normal.csv'))[['session_id', 'iso_data_available']]
    df = feat.merge(meta, on='session_id', how='left')
    if scope in ('iso', 'combined'):
        df = df[df['iso_data_available'] == 1].copy()
    df['label'] = 0
    df['rv_detail'] = 'normal'
    df['batch'] = np.where(df['session_id'].str.startswith('v0_'), 'v0', 'v2')
    return df


EXCLUDE = {'session_id', 'batch', 'label', 'iso_data_available', 'rv_detail', 'rv', 'source_file'}


def make_xy(attack_df, normal_df, feat_cols):
    df = pd.concat([attack_df, normal_df], ignore_index=True)
    df[feat_cols] = df[feat_cols].apply(lambda s: s.fillna(s.median()))
    X = df[feat_cols].to_numpy(dtype=float)
    y = df['label'].to_numpy(dtype=int)
    return X, y, df


def run_comparison(name, attack_df_iso, attack_df_combined, normal_iso, normal_combined):
    iso_cols = [c for c in attack_df_iso.columns if c not in EXCLUDE]
    comb_cols = [c for c in attack_df_combined.columns if c not in EXCLUDE]
    rows = []
    for scope_name, adf, ndf, cols in (
            ('ISO-only', attack_df_iso, normal_iso, iso_cols),
            ('S-CROSS(combined)', attack_df_combined, normal_combined, comb_cols)):
        X, y, _ = make_xy(adf, ndf, cols)
        n_attack = int(y.sum())
        res = eval_kfold(X, y)
        summ = summarize(res)
        summ.insert(0, 'scope', scope_name)
        summ.insert(0, 'group', name)
        summ.insert(2, 'n_attack', n_attack)
        rows.append(summ)
    return pd.concat(rows, ignore_index=True)


def main():
    iso_normal = load_normal('iso')
    comb_normal = load_normal('combined')

    b1_iso = load_lowint_batch('lowint_batch1', 'iso')
    b1_comb = load_lowint_batch('lowint_batch1', 'combined')
    b2_iso = load_lowint_batch('lowint_batch2', 'iso')
    b2_comb = load_lowint_batch('lowint_batch2', 'combined')
    rv04_30_iso = load_rv04_30pct('iso')
    rv04_30_comb = load_rv04_30pct('combined')

    all_iso = pd.concat([b1_iso, b2_iso], ignore_index=True)
    all_comb = pd.concat([b1_comb, b2_comb], ignore_index=True)

    print('=' * 92)
    print('A1 low-intensity re-run - (a) RV04 comparison of 3 intensities')
    print('=' * 92)
    a_rows = []
    for tag, iso_df, comb_df in (
            ('RV04_30pct(orig,n=15)', rv04_30_iso, rv04_30_comb),
            ('RV04_10pct(new,n=15)', all_iso[all_iso.rv_detail == 'RV04_10pct'], all_comb[all_comb.rv_detail == 'RV04_10pct']),
            ('RV04_5pct(new,n=15)', all_iso[all_iso.rv_detail == 'RV04_5pct'], all_comb[all_comb.rv_detail == 'RV04_5pct']),
    ):
        r = run_comparison(tag, iso_df, comb_df, iso_normal, comb_normal)
        print(r.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
        print()
        a_rows.append(r)
    a_table = pd.concat(a_rows, ignore_index=True)
    a_table.to_csv(os.path.join(results_dir('A1'), 'a1_lowint_RV04_intensity_comparison.csv'), index=False)

    print('=' * 92)
    print('A1 low-intensity re-run - (b) RV01/02/03/05/06 comparison (kept or lowered intensity)')
    print('=' * 92)
    b_rows = []
    for tag in ('RV01_30pct', 'RV02_15pct', 'RV03_5pct', 'RV05_12pct', 'RV06_8pp'):
        iso_df = all_iso[all_iso.rv_detail == tag]
        comb_df = all_comb[all_comb.rv_detail == tag]
        r = run_comparison(f'{tag}(new,n={len(iso_df)})', iso_df, comb_df, iso_normal, comb_normal)
        print(r.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
        print()
        b_rows.append(r)
    b_table = pd.concat(b_rows, ignore_index=True)
    b_table.to_csv(os.path.join(results_dir('A1'), 'a1_lowint_RV_comparison.csv'), index=False)

    print('=' * 92)
    print('A1 low-intensity re-run - (c) 2-batch confound check (lowint_batch1 vs lowint_batch2, S-CROSS)')
    print('=' * 92)
    comb_cols = [c for c in all_comb.columns if c not in EXCLUDE]
    b1_attack = all_comb[all_comb.batch == 'lowint_batch1']
    b2_attack = all_comb[all_comb.batch == 'lowint_batch2']
    d_rows = []
    for c in comb_cols:
        d_rows.append({'feature': c, 'cohens_d': cohens_d(b1_attack[c].values, b2_attack[c].values)})
    d_df = pd.DataFrame(d_rows).assign(abs_d=lambda x: x['cohens_d'].abs()).sort_values('abs_d', ascending=False)
    n_large = int((d_df['abs_d'] >= 0.8).sum())
    print(f"batch1(n={len(b1_attack)}) vs batch2(n={len(b2_attack)}) Cohen's d: "
          f"{n_large}/{len(comb_cols)} features |d|>=0.8 (large)")
    print(d_df.head(10).to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    d_df.to_csv(os.path.join(results_dir('A1'), 'a1_lowint_confound_cohens_d.csv'), index=False)

    print("\nRecall-only LOBO (held-out attack batch, trained on the other batch + all normal):")
    lobo_rows = []
    for held_out, train_on in (('lowint_batch1', 'lowint_batch2'), ('lowint_batch2', 'lowint_batch1')):
        Xtr_df = pd.concat([comb_normal[comb_cols], all_comb[all_comb.batch == train_on][comb_cols]])
        Xtr_df = Xtr_df.apply(lambda s: s.fillna(s.median()))
        ytr = np.concatenate([np.zeros(len(comb_normal)), np.ones((all_comb.batch == train_on).sum())])
        Xte_df = all_comb[all_comb.batch == held_out][comb_cols].apply(lambda s: s.fillna(s.median()))
        Xtr, Xte = Xtr_df.to_numpy(dtype=float), Xte_df.to_numpy(dtype=float)
        n_pos, n_neg = int(ytr.sum()), int((ytr == 0).sum())
        spw = n_neg / n_pos if n_pos else 1.0
        for name, clf in build_models(42, spw).items():
            clf.fit(Xtr, ytr)
            pred = clf.predict(Xte)
            lobo_rows.append({'held_out_batch': held_out, 'trained_on': train_on, 'model': name,
                               'n_test': len(Xte), 'recall': recall_score(np.ones(len(Xte)), pred)})
    lobo_df = pd.DataFrame(lobo_rows)
    print(lobo_df.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    lobo_df.to_csv(os.path.join(results_dir('A1'), 'a1_lowint_confound_lobo.csv'), index=False)

    print('\n' + '=' * 92)
    print('Saved:', results_dir('A1'))
    print('  - a1_lowint_RV04_intensity_comparison.csv')
    print('  - a1_lowint_RV_comparison.csv')
    print('  - a1_lowint_confound_cohens_d.csv')
    print('  - a1_lowint_confound_lobo.csv')


if __name__ == '__main__':
    main()
