#!/usr/bin/env python3
"""A1 low-intensity count-vs-value ablation.

Same classify_a1() rule as a1_count_value_ablation.py (imported, not
re-derived), applied to a1_lowintensity_train.py's data assembly (RV04 at
30/10/5% + RV01/02/03/05/06 kept-or-lowered intensity), scopes ISO-only and
S-CROSS(combined) - matching that script's own scope choice (it never ran an
OCPP-only lowintensity comparison, so neither does this ablation).

Usage:
  python3 a1_count_value_ablation_lowint.py
"""
import os
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
from a1_lowintensity_train import (  # noqa: E402 (reused, not re-derived)
    load_normal, load_lowint_batch, load_rv04_30pct, make_xy, EXCLUDE,
)
from a1_train_baseline import eval_kfold, summarize  # noqa: E402
from a1_count_value_ablation import classify_a1  # noqa: E402 (SAME rule as full-intensity ablation)

OUT_CSV = os.path.join(results_dir('A1'), 'a1_count_value_ablation_lowintensity.csv')


def run_group(name, attack_df, normal_df, cols_full):
    count_cols = [c for c in cols_full if classify_a1(c)[0] == 'count']
    value_cols = [c for c in cols_full if classify_a1(c)[0] == 'value']
    unclass = [c for c in cols_full if classify_a1(c)[0] not in ('count', 'value')]
    if unclass:
        print(f'  [WARN] unclassified columns in {name}: {unclass}')
    rows = []
    for label, cols in (('(a) full_baseline', cols_full),
                         ('(b) count_only', count_cols),
                         ('(c) value_only', value_cols)):
        X, y, _ = make_xy(attack_df, normal_df, cols)
        n_attack = int(y.sum())
        res = eval_kfold(X, y)
        summ = summarize(res)
        summ.insert(0, 'n_features', len(cols))
        summ.insert(0, 'condition', label)
        summ.insert(0, 'n_attack', n_attack)
        summ.insert(0, 'group', name)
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

    iso_cols = [c for c in rv04_30_iso.columns if c not in EXCLUDE]
    comb_cols = [c for c in rv04_30_comb.columns if c not in EXCLUDE]

    groups = [
        ('RV04_30pct(orig,n=15)', rv04_30_iso, rv04_30_comb),
        ('RV04_10pct(new,n=15)', all_iso[all_iso.rv_detail == 'RV04_10pct'],
         all_comb[all_comb.rv_detail == 'RV04_10pct']),
        ('RV04_5pct(new,n=15)', all_iso[all_iso.rv_detail == 'RV04_5pct'],
         all_comb[all_comb.rv_detail == 'RV04_5pct']),
    ]
    for tag in ('RV01_30pct', 'RV02_15pct', 'RV03_5pct', 'RV05_12pct', 'RV06_8pp'):
        groups.append((tag, all_iso[all_iso.rv_detail == tag], all_comb[all_comb.rv_detail == tag]))

    all_rows = []
    for name, iso_df, comb_df in groups:
        print('=' * 100)
        print(f'group={name}  n_attack_sessions={len(iso_df)}')
        for scope_name, adf, ndf, cols in (('ISO-only', iso_df, iso_normal, iso_cols),
                                            ('S-CROSS(combined)', comb_df, comb_normal, comb_cols)):
            r = run_group(f'{name} / {scope_name}', adf, ndf, cols)
            print(r.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
            all_rows.append(r)

    table = pd.concat(all_rows, ignore_index=True)
    table.to_csv(OUT_CSV, index=False)
    print('\nsaved ->', OUT_CSV)


if __name__ == '__main__':
    main()
