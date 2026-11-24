#!/usr/bin/env python3
"""A3-ST/MB (server A4) re-evaluation, step 2: ablation without collection-artifact features.

Background (2026-10-01, read-only checks): collect_attack.sh kills the manager ~3-5 s
after SessionStopReq, before EVerest reaches TransactionFinished -> real
TransactionEvent(Ended) (~6.2 s after SessionStopReq in normal sessions). So all 32
attack sessions lack the real Ended frame and the teardown session_events, while all
165 normal sessions have them.

Conditions (feature removal decided by DEFINITION, i.e. the feature directly counts or
times the teardown / real-Ended phase - not by looking at ablation results):
  ORIG : all features (a4_retrain_v2.py as is)
  A    : remove rt07_ended_count, rt07_residual_after_end, rt07_residual_frac
  B    : A + n_sev, n_sev_types            (teardown session_events missing in attack)
           + n_ocpp_events, n_ocpp_metervalues  (real Ended frame / its meterValue copy)
           + ocpp_mv_gap_mean, ocpp_mv_gap_std, rt05_mv_gap_mean, rt05_mv_gap_std
             (the real Ended re-sends the whole meterValue history -> duplicated
              timestamps -> zero gaps -> lower mean/std in normal only)
           + seq_len_total                     (sum incl. sev + OCPP frames)
           + pm_gap_mean, pm_gap_std, pm_gap_max (window ends at manager kill/restart)
         kept on purpose: ocpp_mv_gap_max / rt05_mv_gap_max (duplicates only add zero
         gaps, the max is unaffected - this is the genuine RT05 blackout signal).

Protocol: unchanged from a4_retrain_v2.py - StratifiedKFold(5) x seed(0,1,2), LogReg/RF/
XGBoost via R.eval_kfold/R.build_models; attack-batch LOBO (seed 42) as in main().
Tasks: pooled attack (RT07+RT05, = original), RT07-only vs normal, RT05-only vs normal.
Writes only into this folder. No re-collection, no git.
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
add_path("A3-ST-MB/models")
import numpy as np, pandas as pd
import a4_retrain_v2 as R

X, m, y, feat_cols, iso_cols, ocpp_cols, Xv = R.load()
A_DROP = ["rt07_ended_count", "rt07_residual_after_end", "rt07_residual_frac"]
B_DROP = A_DROP + ["n_sev", "n_sev_types", "n_ocpp_events", "n_ocpp_metervalues",
                   "ocpp_mv_gap_mean", "ocpp_mv_gap_std", "rt05_mv_gap_mean", "rt05_mv_gap_std",
                   "seq_len_total", "pm_gap_mean", "pm_gap_std", "pm_gap_max"]
assert all(c in feat_cols for c in B_DROP)
CONDS = {"ORIG": [], "A": A_DROP, "B": B_DROP}
SCOPES = {"S-ISO": iso_cols, "S-OCPP": ocpp_cols, "S-CROSS": feat_cols}
at = m["attack_type"].values
TASKS = {"pooled": np.ones(len(y), bool),
         "RT07": (y == 0) | (at == "A4_RT07"),
         "RT05": (y == 0) | (at == "A4_RT05")}

rows, lobo_rows = [], []
for cond, drop in CONDS.items():
    for sname, cols in SCOPES.items():
        use = [c for c in cols if c not in drop]
        idx = [feat_cols.index(c) for c in use]
        for task, mask in TASKS.items():
            Xs, ys = Xv[mask][:, idx], y[mask]
            summ = R.summarize(R.eval_kfold(Xs, ys))
            for _, r in summ.iterrows():
                rows.append(dict(cond=cond, scope=sname, n_feat=len(use), task=task, n_attack=int(ys.sum()),
                                 model=r["model"], f1=r["f1_mean"], f1_std=r["f1_std"], recall=r["recall_mean"],
                                 precision=r["precision_mean"], auroc=r["auroc_mean"],
                                 detected=f"~{round(r['recall_mean'] * ys.sum())}/{int(ys.sum())}"))
            print(f"{cond:4s} {sname:7s} n={len(use):2d} {task:6s} " +
                  " | ".join(f"{r['model'][:3]} F1 {r['f1_mean']:.3f} AUC {r['auroc_mean']:.3f}" for _, r in summ.iterrows()),
                  flush=True)
        # attack-batch LOBO (pooled attack), identical recipe to a4_retrain_v2.main()
        attack = X[m["label"] == 1].copy(); attack["batch"] = m.loc[m["label"] == 1, "batch"].values
        normal_X = X[m["label"] == 0][use].apply(lambda s: s.fillna(s.median()))
        for held, train in (("a4_20260811", "a4_20260820"), ("a4_20260820", "a4_20260811")):
            tr_a = attack[attack["batch"] == train][use]; te_a = attack[attack["batch"] == held][use]
            Xtr = pd.concat([normal_X, tr_a]).apply(lambda s: s.fillna(s.median())).to_numpy(float)
            ytr = np.concatenate([np.zeros(len(normal_X)), np.ones(len(tr_a))])
            Xte = te_a.apply(lambda s: s.fillna(s.median())).to_numpy(float)
            spw = (ytr == 0).sum() / ytr.sum()
            for name, clf in R.build_models(42, spw).items():
                clf.fit(Xtr, ytr)
                lobo_rows.append(dict(cond=cond, scope=sname, held_out=held, model=name, n_test=len(Xte),
                                      recall=float((clf.predict(Xte) == 1).mean())))
res = pd.DataFrame(rows); res.to_csv(os.path.join(results_dir("A3-ST-MB", "reeval_20261001"), "ablation_results.csv"), index=False)
lobo = pd.DataFrame(lobo_rows); lobo.to_csv(os.path.join(results_dir("A3-ST-MB", "reeval_20261001"), "ablation_lobo.csv"), index=False)
print("done")
