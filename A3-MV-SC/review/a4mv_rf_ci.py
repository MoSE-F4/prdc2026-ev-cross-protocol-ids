#!/usr/bin/env python3
"""A4-MV measured S-OCPP RF AUROC + 95% CI per k (request 5 from 03-evids-53).

No new collection, no new design: reuses a4mv_leakfix.load_all()/features() to
rebuild the ORIGINAL (RAW, untransformed) S-OCPP feature table - verified
identical to a4mv_features.csv to 5.7e-14 - and the standard evaluation recipe
(RF n_estimators=300, class_weight=balanced, StratifiedKFold(5) x seeds 0,1,2).

Two numbers per k (normal 60 vs that k's 16 attack sessions):
  fold-mean AUROC : the convention table V uses (mean over the 15 fold AUROCs)
  OOF AUROC + CI  : per-session predicted probability averaged over the 3 seeds,
                    one AUROC on all 76 sessions, 95% CI by stratified bootstrap
                    (resample the 16 attack and 60 normal session scores with
                    replacement, 1000 reps, percentile) - same convention as
                    a4sv_matched_ocpp.py.
The fold-mean cannot carry a session-level CI (folds are not independent
samples), which is why the OOF form is used for the interval.

Usage: python A3-MV-SC/review/a4mv_rf_ci.py
"""
import csv, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
A4 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
add_path("A3-MV-SC/review")
import a4mv_leakfix as L
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sessions = L.load_all()
normal = [s for s in sessions if s["label"] == 0]
attack = [s for s in sessions if s["label"] == 1]
nf = [L.features(s["events"], s["row"]) for s in normal]
rows = []
for k in (0.95, 0.90, 0.85, 0.80):
    ak = [L.features(s["events"], s["row"]) for s in attack if abs(s["k"] - k) < 1e-9]
    X = np.array([[f[c] for c in L.OCPP_COLS] for f in nf + ak], float)
    y = np.r_[np.zeros(len(nf)), np.ones(len(ak))].astype(int)
    fold, oof = [], np.zeros(len(y))
    for seed in (0, 1, 2):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            clf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=1)
            clf.fit(X[tr], y[tr])
            p = clf.predict_proba(X[te])[:, 1]
            oof[te] += p / 3
            fold.append(roc_auc_score(y[te], p))
    pos, neg = oof[y == 1], oof[y == 0]
    rng = np.random.default_rng(0)
    bs = [L.auroc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(1000)]
    rows.append(dict(k=k, n_attack=len(ak), n_normal=len(nf),
                     rf_fold_mean_auroc=round(float(np.mean(fold)), 4), rf_fold_sd=round(float(np.std(fold)), 4),
                     rf_oof_auroc=round(float(L.auroc(pos, neg)), 4),
                     rf_oof_ci_lo=round(float(np.percentile(bs, 2.5)), 4),
                     rf_oof_ci_hi=round(float(np.percentile(bs, 97.5)), 4)))
    print(rows[-1], flush=True)
p = os.path.join(results_dir("A3-MV-SC", "ci_check"), "a4mv_rf_auroc_ci.csv")
with open(p, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("wrote", p)
