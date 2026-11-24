#!/usr/bin/env python3
"""A1 count-vs-value feature ablation (confound check).

Motivation: a1_mqtt_inject.py injects by SUBSCRIBING to the same MQTT topic the
legitimate ISO15118 value travels on and RE-PUBLISHING a tampered copy with a
fresh id right after the original ("race" strategy documented in that file's
module docstring) - it never suppresses/replaces the original message. So for
"streaming" RVs (RV03/RV04), a triggered session carries strictly MORE messages
on that topic than an untouched one would. That means any feature counting
"how many messages of type X arrived" (n_iso_RV04, n_ocpp_meter, ocpp_mv_gap_*,
xf_*_n_checks, ...) can separate attack/normal purely because of "a message was
injected", never touching the actual field VALUE - i.e. the model could be
learning "injection happened" rather than "the value is spoofed".

This script reuses a1_train_baseline.py's load_scope/eval_kfold/summarize
verbatim (no re-derivation) and re-runs each of the 3 scopes (iso/ocpp/
combined) under 3 feature conditions:
  (a) full     - all columns load_scope() already returns (baseline; must
                 reproduce a1_train_baseline.py's own numbers exactly)
  (b) count    - only "a message of this kind existed / how often" features
  (c) value    - only "what was the field's value" features

Feature classification (see classify_a1() below for the exact rule + the
ambiguous cases and why they were placed where they were).

Usage:
  python3 a1_count_value_ablation.py
"""
import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import pandas as pd

from a1_train_baseline import load_scope, eval_kfold, summarize  # noqa: E402 (reused, not re-derived)

import sys  # noqa: E401
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(results_dir('A1'), 'a1_count_value_ablation_fullintensity.csv')


def classify_a1(name):
    """Return ('count'|'value', reason). Order matters - most specific first."""
    # --- pure structure/frequency counts: "how many messages arrived" ---
    if name.startswith('n_iso_') or name == 'n_ocpp_meter':
        return 'count', 'raw message-arrival count on a topic/rule'
    if name.endswith('_gap_mean') or name.endswith('_gap_std') or name.endswith('_gap_max'):
        return 'count', ('inter-arrival timing derived purely from HOW OFTEN messages '
                          'land, not their payload value; an extra race-republish '
                          'shortens/perturbs gaps without touching any field')
    if name.endswith('_n_checks'):
        return 'count', 'number of ISO/OCPP sample pairs available to compare (a count), not a value'

    # --- AMBIGUOUS, decided case-by-case (documented in the report) ---
    if name.endswith('_violation_rate'):
        # numerator is "value exceeded rv-specific tolerance" (check_violations()
        # verdict), denominator is n_checks (a count). Classified as VALUE because
        # the rate itself is invariant to how many extra messages exist as long as
        # the FRACTION that violate stays the same - i.e. it still requires the
        # value to actually be wrong to move. Flagged ambiguous in the report since
        # its denominator is count-derived.
        return 'value', 'AMBIGUOUS->value: rate needs value violations, but denominator (n_checks) is a count'

    # --- remaining descriptive-stat suffixes: genuinely about the field's value ---
    if any(name.endswith(suf) for suf in
           ('_mean', '_std', '_min', '_max', '_slope', '_diff_mean', '_diff_median', '_diff_pct_median')):
        return 'value', 'descriptive statistic of the field value itself (or ISO-vs-OCPP value diff)'

    return 'UNCLASSIFIED', 'no rule matched - must be triaged manually before trusting this ablation'


def split_cols(feat_cols):
    count_cols, value_cols, unclassified = [], [], []
    reasons = {}
    for c in feat_cols:
        bucket, reason = classify_a1(c)
        reasons[c] = (bucket, reason)
        if bucket == 'count':
            count_cols.append(c)
        elif bucket == 'value':
            value_cols.append(c)
        else:
            unclassified.append(c)
    return count_cols, value_cols, unclassified, reasons


def run_condition(df, cols, y, label):
    if not cols:
        return None
    X = df[cols].values
    res = eval_kfold(X, y)
    summ = summarize(res)
    summ.insert(0, 'n_features', len(cols))
    summ.insert(0, 'condition', label)
    return summ


def main():
    all_rows = []
    all_reasons = {}
    for scope in ('iso', 'ocpp', 'combined'):
        df, feat_cols = load_scope(scope)
        y = df['label'].values
        count_cols, value_cols, unclassified, reasons = split_cols(feat_cols)
        all_reasons[scope] = reasons

        print('=' * 100)
        print(f'scope={scope}  total={len(feat_cols)}  count={len(count_cols)}  '
              f'value={len(value_cols)}  unclassified={len(unclassified)}')
        if unclassified:
            print('  [WARN] UNCLASSIFIED columns (fix classify_a1 before trusting results):', unclassified)
        print('=' * 100)

        for label, cols in (('(a) full_baseline', feat_cols),
                             ('(b) count_only', count_cols),
                             ('(c) value_only', value_cols)):
            summ = run_condition(df, cols, y, label)
            if summ is None:
                continue
            summ.insert(0, 'scope', scope)
            print(f'\n--- {scope} / {label} ---')
            print(summ.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
            all_rows.append(summ)

    table = pd.concat(all_rows, ignore_index=True)
    table.to_csv(OUT_CSV, index=False)
    print('\nsaved ->', OUT_CSV)

    print('\n' + '=' * 100)
    print('feature classification detail (scope=combined, superset of iso+ocpp):')
    print('=' * 100)
    for c, (bucket, reason) in sorted(all_reasons['combined'].items()):
        print(f'  [{bucket:5s}] {c:40s} {reason}')


if __name__ == '__main__':
    main()
