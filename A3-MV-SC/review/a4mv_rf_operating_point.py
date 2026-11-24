#!/usr/bin/env python3
"""Cross-protocol RF operating points with finite-sample uncertainty
(PRDC camera-ready review item 6).

Re-runs the table IV RF evaluation exactly and keeps per-session OOF scores:
  A3-MV (server A4-MV): N0 leakfix, per k normal 60 vs attack 16, rows and columns
        built as results/tableV_n0/a4mv_tablev_n0.py (normal first, then attack)
  A3-SC (server A4-SV): original data, per offset normal 60 vs attack 8, rows and
        columns as a4mv_intensity_breakdown.py (a4mv_meta.csv order)
StratifiedKFold(5, shuffle) x seed 0/1/2, RF = a4mv_train_eval.build_models.
Session score = mean of the 3 seeds' OOF predict_proba (one verdict per session).

Operating points per level x scope:
  t=0.5    : attack if score >= 0.5; TP x/n_att, FP x/60 with Wilson 95%, precision, F1
             from session-level counts
  t=FP0    : t* = max normal score of that level; attack if score > t*; TP with Wilson
             (t* is chosen on the same OOF scores -> optimistic)
Reproduction: fold-mean AUROC from the same fits vs table IV.

Usage: python A3-MV-SC/review/a4mv_rf_operating_point.py
"""
import datetime
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import f1_score, precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

A4 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
add_path("A3-MV-SC/models")
add_path("A3-MV-SC/review")
import a4mv_leakfix as L  # noqa: E402
from a4mv_train_eval import build_models, load, scopes_from_prefix  # noqa: E402

OUT = results_dir("A3-MV-SC", "rf_operating_point")
B_RAMP = 2.4558
SEEDS = (0, 1, 2)
K_REAL = [0.95, 0.90, 0.85, 0.80]
OFFSETS = [-5.0, -8.0, -12.0]
SCOPES = ("S-ISO", "S-OCPP", "S-CROSS")
CROSS_COLS = ["cross_current_ratio", "cross_energy_ratio", "cross_soc_diff"]


def log(msg):
    line = f"[{datetime.datetime.now():%F %T}] {msg}"
    print(line, flush=True)
    with open(os.path.join(OUT, "progress.log"), "a") as f:
        f.write(line + "\n")


def wilson(x, n, z=norm.ppf(0.975)):
    p = x / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def oof_scores(X, y):
    """Same loop as a4mv_train_eval.eval_kfold (RF only; RF random_state does not
    depend on the other models). Returns (n x 3 OOF proba, fold means of AUROC and of
    precision/F1 from clf.predict, as eval_kfold reports them)."""
    S, folds, fp_, ff_ = np.zeros((len(y), len(SEEDS))), [], [], []
    for j, seed in enumerate(SEEDS):
        for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y):
            n_pos = int(y[tr].sum())
            clf = build_models(seed, (len(tr) - n_pos) / n_pos)["RandomForest"]
            clf.fit(X[tr], y[tr])
            p = clf.predict_proba(X[te])[:, 1]
            S[te, j] = p
            folds.append(roc_auc_score(y[te], p))
            pred = clf.predict(X[te])
            fp_.append(precision_score(y[te], pred, zero_division=0))
            ff_.append(f1_score(y[te], pred, zero_division=0))
    return S, dict(fold_auroc_mean=float(np.mean(folds)), fold_precision_mean=float(np.mean(fp_)),
                   fold_f1_mean=float(np.mean(ff_)))


def op_rows(task, level, scope, y, score, fold):
    pos, neg = score[y == 1], score[y == 0]
    n_att, n_nor = len(pos), len(neg)
    tp, fp = int((pos >= 0.5).sum()), int((neg >= 0.5).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / n_att
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    t_star = float(neg.max())
    tp0 = int((pos > t_star).sum())
    r = dict(task=task, level=level, scope=scope, n_attack=n_att, n_normal=n_nor,
             **fold, oof_auroc=float(L.auroc(pos, neg)),
             tp_05=tp, fp_05=fp, recall_05=rec, fpr_05=fp / n_nor, precision_05=prec, f1_05=f1)
    r["recall_05_lo"], r["recall_05_hi"] = wilson(tp, n_att)
    r["fpr_05_lo"], r["fpr_05_hi"] = wilson(fp, n_nor)
    r.update(t_fp0=t_star, tp_fp0=tp0, recall_fp0=tp0 / n_att)
    r["recall_fp0_lo"], r["recall_fp0_hi"] = wilson(tp0, n_att)
    r["fpr_fp0_hi"] = wilson(0, n_nor)[1]
    return r


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    log("start")
    summ, sess_rows = [], []

    def record(task, level, scope, ids, y, S, fold):
        score = S.mean(axis=1)
        summ.append(op_rows(task, level, scope, y, score, fold))
        for (sid, batch, lab), yy, s, m in zip(ids, y, S, score):
            d = dict(task=task, session_id=sid, batch=batch, label=lab,
                     attack="normal" if yy == 0 else task, k_or_offset=level if yy else np.nan, scope=scope)
            d.update({f"score_seed{sd}": float(v) for sd, v in zip(SEEDS, s)})
            d.update(score_mean=float(m), pred_at_05=int(m >= 0.5))
            sess_rows.append(d)

    # ---- A3-MV: N0, tableV_n0 construction
    sessions = L.load_all()
    normal = [s for s in sessions if s["label"] == 0]
    attack = [s for s in sessions if s["label"] == 1]
    rng0 = np.random.default_rng(0)
    n0 = {}
    for s in normal:
        n0[s["sid"]] = L.features(L.transform(s["events"], L.session_I(s["events"]), 1.0, 1.0, "fix", 0.0, B_RAMP, rng0), s["row"])
    for s in attack:
        n0[s["sid"]] = L.features(L.transform(s["events"], L.session_I(s["events"]), s["k"], s["k"], "fix", 0.0, B_RAMP, rng0), s["row"])
    iso_cols = [c for c in normal[0]["row"] if c.startswith("iso_") or c.startswith("n_iso")]

    def X_of(sess, scope):
        rows = []
        for s in sess:
            f = n0[s["sid"]]
            if scope == "S-ISO":
                rows.append([s["row"][c] for c in iso_cols])
            elif scope == "S-OCPP":
                rows.append([f[c] for c in L.OCPP_COLS])
            else:
                rows.append([s["row"][c] for c in iso_cols] + [f[c] for c in L.OCPP_COLS] + [f[c] for c in CROSS_COLS])
        return np.array(rows, float)

    for k in K_REAL:
        ak = [s for s in attack if abs(s["k"] - k) < 1e-9]
        sess = normal + ak
        y = np.r_[np.zeros(len(normal)), np.ones(len(ak))].astype(int)
        ids = [(s["sid"], s["batch"], s["label"]) for s in sess]
        for scope in SCOPES:
            S, fa = oof_scores(X_of(sess, scope), y)
            record("A3-MV", k, scope, ids, y, S, fa)
        log(f"A3-MV k={k} done ({time.time() - t0:.0f}s)")

    # ---- A3-SC: original data, a4mv_intensity_breakdown construction
    X, m, feat_cols = load()
    df = m.merge(X, on="session_id")
    scopes = scopes_from_prefix(feat_cols)
    for off in OFFSETS:
        sub = df[(df.label == 0) | ((df.label == 2) & (df.scale == off))]
        y = (sub.label == 2).astype(int).to_numpy()
        ids = list(zip(sub.session_id, sub.batch, sub.label))
        for scope in SCOPES:
            S, fa = oof_scores(sub[scopes[scope]].to_numpy(dtype=float), y)
            record("A3-SC", off, scope, ids, y, S, fa)
        log(f"A3-SC offset={off} done ({time.time() - t0:.0f}s)")

    # (b) common t*: max normal score over all levels of the task (MV 4, SC 3), per scope
    sc_df = pd.DataFrame(sess_rows)
    op = pd.DataFrame(summ)
    tc = sc_df[sc_df.label == 0].groupby(["task", "scope"]).score_mean.max()
    for i, r in op.iterrows():
        t = float(tc[(r.task, r.scope)])
        g = sc_df[(sc_df.task == r.task) & (sc_df.scope == r.scope) & (sc_df.k_or_offset == r.level)]
        tp = int((g.score_mean > t).sum())
        lo, hi = wilson(tp, int(r.n_attack))
        op.loc[i, ["t_fp0_common", "tp_fp0_common", "recall_fp0_common", "recall_fp0_common_lo", "recall_fp0_common_hi"]] = \
            [t, tp, tp / r.n_attack, lo, hi]
    op.to_csv(os.path.join(OUT, "rf_operating_points.csv"), index=False)
    sc_df.to_csv(os.path.join(OUT, "rf_session_scores.csv"), index=False)
    for r in op[op.scope == "S-CROSS"].itertuples():
        log(f"{r.task} {r.level} S-CROSS fold AUROC {r.fold_auroc_mean:.4f} | @0.5 TP {r.tp_05}/{r.n_attack} FP {r.fp_05}/{r.n_normal}"
            f" | FP0 per-task t*={r.t_fp0:.3f} TP {r.tp_fp0} | common t*={r.t_fp0_common:.3f} TP {int(r.tp_fp0_common)}")
    log(f"done total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
