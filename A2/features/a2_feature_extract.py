# -*- coding: utf-8 -*-
"""A2 feature extractor - the feature-engineering half of the earlier single-split baseline (not included in this release),
split out so features can be produced/inspected independently of any model
training (mirrors A1's feature_extract.py / train_baseline.py separation).

Input: the per-second message-type-count CSVs collect_dataset.py produces
(each row = 1 second; columns = iso15118_*/common_*/ocpp_* message counts +
attack_label). This IS the raw feature representation already - A2 doesn't
need session-level aggregation the way A1/A4 do, since each row is already
one observation. "Feature extraction" here means adding A2's cross-protocol
derived columns (xf_*) on top - see the module docstring in the original
earlier single-split baseline (not included in this release) for the rationale (OCPP shows a new connection but ISO shows
no new vehicle => xf_gap > 0 => forged session).

Rolling features (xf_*_roll) are computed PER FILE before concatenation, so
a 6-second window never crosses a round boundary (unchanged from the
original earlier single-split baseline (not included in this release) logic - this is the one part that would silently
break if someone "simplified" it into a single concat-then-roll).

Outputs (mirrors A1's iso/ocpp/combined split, so the same three scopes can
be compared the same way):
  a2_features_iso.csv       - iso15118_* columns only
  a2_features_ocpp.csv      - ocpp_* columns only
  a2_features_combined.csv  - iso15118_* + ocpp_* + xf_* (cross features)
  a2_meta.csv               - row_id, timestamp, source_round, attack_label,
                               label (0/1) - excluded from the three feature
                               tables above, same C-layer convention as A1/A4

Usage:
    python3 a2_feature_extract.py [DATA_GLOB] [--out-dir DIR]
    # default DATA_GLOB = $PRDC_DATA/A2/a2_main/round_*/dataset.csv
"""
import argparse
import glob
import os

import pandas as pd

import sys  # noqa: E401
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
DEFAULT_GLOB = os.path.join(DATA_ROOT, 'A2', 'a2_main', 'round_*', 'dataset.csv')
XROLL = 6  # trailing 6s window: attack label window is ~5s, no future leakage


def load_and_derive(data_glob):
    """Load all round files, add xf_* cross-protocol features, concat.

    Returns (df, iso_cols, ocpp_cols, xproto_cols). df has one extra column
    vs the raw input: 'source_round' (the round directory/file name, for
    the meta table and for keeping LOBO-style per-round splits possible
    later - not used as a model feature).
    """
    files = sorted(glob.glob(data_glob))
    assert files, f'data files not found: {data_glob}'

    base = pd.read_csv(files[0], nrows=1)
    iso_cols = [c for c in base.columns if c.startswith('iso15118_')]
    ocpp_cols = [c for c in base.columns if c.startswith('ocpp_')]

    parts = []
    for f in files:  # rolling computed per file - never crosses a round boundary
        d = pd.read_csv(f)
        d['xf_ocpp_conn'] = d['ocpp_BootNotification'] + d['ocpp_Authorize']  # OCPP new charger connection
        d['xf_iso_conn'] = d['iso15118_SessionSetupReq']                     # ISO new vehicle connection
        d['xf_gap'] = d['xf_ocpp_conn'] - d['xf_iso_conn']                   # cross mismatch (positive = forged)
        d['xf_ocpp_conn_roll'] = d['xf_ocpp_conn'].rolling(XROLL, min_periods=1).sum()
        d['xf_gap_roll'] = d['xf_gap'].rolling(XROLL, min_periods=1).sum()
        d['xf_tx_roll'] = d['ocpp_TransactionEvent'].rolling(XROLL, min_periods=1).sum()
        d['source_round'] = os.path.basename(os.path.dirname(os.path.abspath(f)))
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df.insert(0, 'row_id', df.index)

    xproto_cols = ['xf_ocpp_conn', 'xf_iso_conn', 'xf_gap',
                   'xf_ocpp_conn_roll', 'xf_gap_roll', 'xf_tx_roll']
    return df, iso_cols, ocpp_cols, xproto_cols


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('data_glob', nargs='?', default=DEFAULT_GLOB)
    ap.add_argument('--out-dir', default=None, help='default: RESULTS_ROOT/A2')
    args = ap.parse_args()

    df, iso_cols, ocpp_cols, xproto_cols = load_and_derive(args.data_glob)
    out_dir = args.out_dir or results_dir('A2')
    os.makedirs(out_dir, exist_ok=True)

    df[['row_id'] + iso_cols].to_csv(os.path.join(out_dir, 'a2_features_iso.csv'), index=False)
    df[['row_id'] + ocpp_cols].to_csv(os.path.join(out_dir, 'a2_features_ocpp.csv'), index=False)
    df[['row_id'] + iso_cols + ocpp_cols + xproto_cols].to_csv(
        os.path.join(out_dir, 'a2_features_combined.csv'), index=False)

    label = (df['attack_label'] == 'Session hijacking').astype(int)
    df[['row_id', 'timestamp', 'source_round', 'attack_label']].assign(label=label).to_csv(
        os.path.join(out_dir, 'a2_meta.csv'), index=False)

    print(f'files: {len(sorted(glob.glob(args.data_glob)))} | rows: {len(df)} '
          f'| normal={int((label == 0).sum())} attack={int((label == 1).sum())}')
    print(f'ISO cols: {len(iso_cols)} | OCPP cols: {len(ocpp_cols)} | cross cols: {len(xproto_cols)}')
    print(f'combined cols (excl row_id): {len(iso_cols) + len(ocpp_cols) + len(xproto_cols)}')
    print(f'wrote -> {out_dir}/a2_features_{{iso,ocpp,combined}}.csv, a2_meta.csv')


if __name__ == '__main__':
    main()
