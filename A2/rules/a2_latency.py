#!/usr/bin/env python3
"""A2 detection latency (request 7 from 03-evids-53). No new collection/training
design: reuses a2_baseline_v2 (load/build_models, GroupKFold(5)=LORO, seeds 0/1/2)
and the existing saved OOF predictions where they exist.

Latency = number of 1-second windows from the first second of a labelled attack
episode (maximal run of label==1) until the first positive prediction inside that
episode. 0 = caught in the first second. Episodes never caught are counted
separately and excluded from median/max.

Detectors: S-CROSS RF/LogReg and RT09 rule (saved prediction files), S-OCPP+roll6
RF (recomputed OOF here with the same recipe).
Usage: python A2/rules/a2_latency.py
"""
import csv, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
ML = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
add_path("A2/models")
from a2_baseline_v2 import load, build_models  # noqa: E402
from a2_ocpp_only_roll_ablation import add_roll6  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

OUT = results_dir("A2", "latency_check")
comb, meta, y, groups, iso_cols, ocpp_cols = load()

def oof_pred(X, y, groups, seeds=(0, 1, 2), model="RandomForest"):
    """Majority vote over seeds of the LORO out-of-fold hard prediction."""
    splits = list(GroupKFold(n_splits=5).split(X, y, groups=groups))
    votes = np.zeros(len(y))
    for seed in seeds:
        for tr, te in splits:
            n_pos = int(y[tr].sum()); spw = (len(tr) - n_pos) / n_pos if n_pos else 1.0
            clf = build_models(seed, spw)[model]
            clf.fit(X[tr], y[tr])
            votes[te] += clf.predict(X[te]) / len(seeds)
    return (votes >= 0.5).astype(int)

X_roll = pd.concat([comb[ocpp_cols], add_roll6(comb, ocpp_cols, groups)], axis=1).to_numpy(float)
pred_roll = oof_pred(X_roll, y, groups)
print("S-OCPP+roll6 RF OOF computed", flush=True)

cross = pd.read_csv(os.path.join(RESULTS_ROOT, "A2", "a2_cross_loro_oof_predictions.csv"))
rt09 = pd.read_csv(os.path.join(RESULTS_ROOT, "A2", "a2_rt09_rule_predictions.csv"))
assert list(cross.row_id) == list(meta.row_id) == list(rt09.row_id)
preds = {"S-CROSS RF": cross.pred_RandomForest.to_numpy(int),
         "S-CROSS LogReg": cross.pred_LogisticRegression.to_numpy(int),
         "S-OCPP+roll6 RF": pred_roll,
         "RT09 rule": rt09.pred_rt09.to_numpy(int)}

# episodes = maximal runs of label==1 within a round
ep = []
rounds = meta.source_round.to_numpy()
start = None
for i in range(len(y)):
    new_round = i > 0 and rounds[i] != rounds[i - 1]
    if y[i] == 1 and (start is None or new_round):
        if start is not None and new_round:
            ep.append((start, i - 1)); start = None
        if start is None:
            start = i
    if y[i] == 0 and start is not None:
        ep.append((start, i - 1)); start = None
if start is not None:
    ep.append((start, len(y) - 1))
lens = [b - a + 1 for a, b in ep]
print(f"episodes={len(ep)} total attack seconds={sum(lens)} (label sum {int(y.sum())}) "
      f"length min/median/max = {min(lens)}/{np.median(lens)}/{max(lens)}")

rows, per_ep = [], []
for name, p in preds.items():
    lat, miss = [], 0
    for a, b in ep:
        hit = np.nonzero(p[a:b + 1] == 1)[0]
        if len(hit):
            lat.append(int(hit[0]))
        else:
            miss += 1
        per_ep.append(dict(detector=name, ep_start_row=a, ep_len=b - a + 1,
                           latency_s=int(hit[0]) if len(hit) else "", detected=bool(len(hit))))
    rows.append(dict(detector=name, n_episodes=len(ep), n_detected=len(lat), n_missed=miss,
                     latency_median_s=float(np.median(lat)) if lat else np.nan,
                     latency_mean_s=round(float(np.mean(lat)), 3) if lat else np.nan,
                     latency_max_s=int(np.max(lat)) if lat else np.nan,
                     pct_caught_first_second=round(100 * float(np.mean(np.array(lat) == 0)), 1) if lat else np.nan))
    print(rows[-1], flush=True)
for f, r in (("a2_latency_summary.csv", rows), ("a2_latency_per_episode.csv", per_ep)):
    with open(os.path.join(OUT, f), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(r[0])); w.writeheader(); w.writerows(r)
print("wrote", OUT)
