#!/usr/bin/env python3
"""A3-ST/MB (server A4) re-evaluation, step 1 (read-only on existing data):
  (1) rank of rt07_* features in the existing models (full-data fit, seed 0)
  (2) scan all 69 features for perfect / near-perfect separation between
      normal and RT05 / RT07 (single-feature AUROC + disjoint ranges)
Reuses a4_retrain_v2.load()/classify_col()/build_models() - no re-derivation.
Writes only into this folder.
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
add_path("A3-ST-MB/models")
import numpy as np, pandas as pd
from scipy.stats import rankdata
import a4_retrain_v2 as R

X, m, y, feat_cols, iso_cols, ocpp_cols, Xv = R.load()
RT07 = ["rt07_ended_count", "rt07_residual_after_end", "rt07_residual_frac"]
scopes = {"S-ISO": iso_cols, "S-OCPP": ocpp_cols, "S-CROSS": feat_cols}

# (1) importance ranks
rows = []
for sname, cols in scopes.items():
    idx = [feat_cols.index(c) for c in cols]
    Xs = Xv[:, idx]
    spw = (y == 0).sum() / (y == 1).sum()
    models = R.build_models(0, spw)
    for mname, clf in models.items():
        clf.fit(Xs, y)
        if mname == "LogisticRegression":
            imp = np.abs(clf.named_steps["logisticregression"].coef_[0])
        else:
            imp = clf.feature_importances_
        order = np.argsort(-imp)
        rank = {cols[j]: r + 1 for r, j in enumerate(order)}
        top5 = "; ".join(f"{cols[j]}={imp[j]:.3f}" for j in order[:5])
        for c in RT07:
            if c in cols:
                rows.append(dict(scope=sname, model=mname, feature=c, rank=rank[c], of=len(cols),
                                 importance=round(float(imp[cols.index(c)]), 4), top5=top5))
        if not any(c in cols for c in RT07):
            rows.append(dict(scope=sname, model=mname, feature="(rt07_* not in scope)", rank=None, of=len(cols),
                             importance=None, top5=top5))
imp_df = pd.DataFrame(rows)
imp_df.to_csv(os.path.join(results_dir("A3-ST-MB", "reeval_20261001"), "rt07_importance_ranks.csv"), index=False)
print(imp_df.drop(columns=["top5"]).to_string(index=False))
print("\n-- top5 per scope/model --")
for (s, mo), g in imp_df.groupby(["scope", "model"]):
    print(f"{s:8s} {mo:18s} {g['top5'].iloc[0]}")

# (2) separation scan
def auc(pos, neg):
    r = rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
d = X.merge(m, on="session_id")
nrm = d[d.label == 0]
scan = []
for c in feat_cols:
    row = dict(feature=c, scope=R.classify_col(c))
    for at in ("A4_RT05", "A4_RT07"):
        a = d[d.attack_type == at][c].astype(float).fillna(d[c].median()).values
        n = nrm[c].astype(float).fillna(d[c].median()).values
        u = auc(a, n)
        row[f"{at}_auc"] = round(max(u, 1 - u), 4)
        row[f"{at}_disjoint"] = bool(a.max() < n.min() or a.min() > n.max())
        row[f"{at}_vals"] = f"atk[{a.min():.3g},{a.max():.3g}] nrm[{n.min():.3g},{n.max():.3g}]"
    scan.append(row)
scan_df = pd.DataFrame(scan).sort_values(["A4_RT05_auc", "A4_RT07_auc"], ascending=False)
scan_df.to_csv(os.path.join(results_dir("A3-ST-MB", "reeval_20261001"), "separation_scan.csv"), index=False)
flag = scan_df[scan_df.A4_RT05_disjoint | scan_df.A4_RT07_disjoint | (scan_df.A4_RT05_auc >= 0.99) | (scan_df.A4_RT07_auc >= 0.99)]
pd.set_option("display.width", 250)
print(f"\n-- features with perfect/near-perfect separation (disjoint or AUROC>=0.99): {len(flag)} --")
print(flag.to_string(index=False))
