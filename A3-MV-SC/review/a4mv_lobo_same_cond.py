#!/usr/bin/env python3
"""Same-condition Leave-One-Batch-Out (PRDC camera-ready review item 5).

Re-runs the batchA<->batchB LOBO under the table IV conditions instead of the
original (leaky) data used by a4mv_train_eval.lobo_check:
  A3-MV (server A4-MV, label 1): N0 leakfix (main) + N2 2% noise x5 (aux)
  A3-SC (server A4-SV, label 2): original data (= table IV SC row), no noise
  RAW  : original data, reproduction check against a4mv_lobo.csv
Reuses a4mv_leakfix (load_all/transform/features) and a4mv_train_eval.build_models
unchanged; N0/N2 regeneration follows tableV_n0 (seed 0) and rule_fpr_check
build() (N2 rep r -> seed 3000+r) exactly. No new collection; existing result
files are only read.

Protocol: train on one batch (normal 30 + attack), test on the other, both
directions. RF (build_models) fitted with seed 0/1/2, session score = mean of the
3 predict_proba; verdict attack if score >= 0.5. Main = pooled attack (MV 32 /
SC 12 vs normal 30 per test batch); aux = per k / per offset, from the same
pooled-trained models. Wilson 95% for recall/FPR (per rep, n not pooled across
N2 reps); AUROC 95% CI = stratified bootstrap of test sessions (1000).

Usage: python A3-MV-SC/review/a4mv_lobo_same_cond.py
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

A4 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
add_path("A3-MV-SC/models")
add_path("A3-MV-SC/review")
import a4mv_leakfix as L  # noqa: E402
from a4mv_train_eval import build_models  # noqa: E402

OUT = results_dir("A3-MV-SC", "lobo_same_cond")
B_RAMP = 2.4558
SEEDS = (0, 1, 2)
NREP = 5
NBOOT = 1000
SCOPES = ("S-ISO", "S-OCPP", "S-CROSS")
DIRS = (("batchA", "batchB"), ("batchB", "batchA"))
CROSS_COLS = ["cross_current_ratio", "cross_energy_ratio", "cross_soc_diff"]


def log(msg):
    line = f"[{datetime.datetime.now():%F %T}] {msg}"
    print(line, flush=True)
    with open(os.path.join(OUT, "progress.log"), "a") as f:
        f.write(line + "\n")


def wilson(x, n, z=norm.ppf(0.975)):
    if n == 0:
        return np.nan, np.nan
    p = x / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def boot_ci(pos, neg, seed=0, n=NBOOT):
    rng = np.random.default_rng(seed)
    b = [L.auroc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(n)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def sc_sessions():
    """A4-SV sessions are dropped by L.load_all (label 0/1 only); their table IV
    features are the original a4mv_features.csv rows."""
    feats = pd.read_csv(os.path.join(RESULTS_ROOT, "A3-MV-SC", "a4mv_features.csv"))
    meta = pd.read_csv(os.path.join(RESULTS_ROOT, "A3-MV-SC", "a4mv_meta.csv"))
    df = meta.merge(feats, on="session_id")
    df = df[df.label == 2]
    return [dict(sid=r.session_id, label=2, k=float(r.scale), batch=r.batch, row=r.to_dict()) for _, r in df.iterrows()]


def make_X(sess, feats, scope, iso_cols, ocpp_cols):
    rows = []
    for s in sess:
        r, f = s["row"], feats[s["sid"]]
        iso = [r[c] for c in iso_cols]
        ocpp = [f[c] for c in ocpp_cols]
        cross = [f[c] for c in CROSS_COLS]
        rows.append(iso if scope == "S-ISO" else ocpp if scope == "S-OCPP" else iso + ocpp + cross)
    return np.array(rows, float)


def lobo(sess, feats, scope, iso_cols, ocpp_cols, seeds=SEEDS):
    """Returns per-session score rows for both directions (one dict per test session)."""
    out = []
    for train_on, test_on in DIRS:
        tr = [s for s in sess if s["batch"] == train_on]
        te = [s for s in sess if s["batch"] == test_on]
        Xtr, Xte = make_X(tr, feats, scope, iso_cols, ocpp_cols), make_X(te, feats, scope, iso_cols, ocpp_cols)
        ytr = np.array([int(s["label"] != 0) for s in tr])
        n_pos, n_neg = int(ytr.sum()), int((ytr == 0).sum())
        P = np.zeros((len(te), len(seeds)))
        for j, seed in enumerate(seeds):
            clf = build_models(seed, n_neg / n_pos)["RandomForest"]
            clf.fit(Xtr, ytr)
            P[:, j] = clf.predict_proba(Xte)[:, 1]
        for s, p in zip(te, P):
            d = dict(session_id=s["sid"], batch=s["batch"], label=s["label"],
                     attack={0: "normal", 1: "A3-MV", 2: "A3-SC"}[s["label"]],
                     k_or_offset=s["k"] if s["label"] else np.nan, scope=scope,
                     direction=f"{train_on}->{test_on}")
            for j, seed in enumerate(seeds):
                d[f"score_seed{seed}"] = float(p[j])
            d["score_mean"] = float(p.mean())
            d["pred_attack"] = int(p.mean() >= 0.5)
            out.append(d)
    return out


def summarize(scores, group_cols, subgroup=None):
    rows = []
    for key, g in scores.groupby(group_cols, sort=False):
        neg = g[g.label == 0]
        pos_all = g[g.label != 0]
        subs = [("pooled", pos_all)] if subgroup is None else \
            [(v, pos_all[pos_all.k_or_offset == v]) for v in sorted(pos_all.k_or_offset.unique())]
        for sub, pos in subs:
            tp, fp = int(pos.pred_attack.sum()), int(neg.pred_attack.sum())
            r = dict(zip(group_cols, key))
            r.update(subset=sub, n_attack=len(pos), n_normal=len(neg), tp=tp, fp=fp,
                     recall=tp / len(pos), fpr=fp / len(neg))
            r["recall_lo"], r["recall_hi"] = wilson(tp, len(pos))
            r["fpr_lo"], r["fpr_hi"] = wilson(fp, len(neg))
            r["auroc"] = float(L.auroc(pos.score_mean.to_numpy(), neg.score_mean.to_numpy()))
            if subgroup is None:
                r["auroc_lo"], r["auroc_hi"] = boot_ci(pos.score_mean.to_numpy(), neg.score_mean.to_numpy())
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    log("start")
    sessions = L.load_all()  # reads results/leakfix/_parsed_cache.pkl (normal + A4-MV)
    normal = [s for s in sessions if s["label"] == 0]
    attack = [s for s in sessions if s["label"] == 1]
    sc = sc_sessions()
    iso_cols = [c for c in normal[0]["row"] if c.startswith("iso_") or c.startswith("n_iso")]
    ocpp_cols = L.OCPP_COLS
    log(f"sessions: normal={len(normal)} MV={len(attack)} SC={len(sc)}; iso={len(iso_cols)} ocpp={len(ocpp_cols)}")

    # RAW = original features; normal/MV via L.features on unmodified events, SC from csv rows
    raw = {s["sid"]: L.features(s["events"], s["row"]) for s in sessions}
    raw.update({s["sid"]: s["row"] for s in sc})
    maxdiff = max(abs(raw[s["sid"]][c] - s["row"][c]) for s in sessions for c in ocpp_cols + CROSS_COLS)
    log(f"identity check reconstructed RAW OCPP+cross vs a4mv_features.csv: max abs diff = {maxdiff:.2e}")

    # N0 (tableV_n0 recipe, one shared rng seed 0; sigma 0 so rng unused)
    rng0 = np.random.default_rng(0)
    n0 = {}
    for s in normal:
        n0[s["sid"]] = L.features(L.transform(s["events"], L.session_I(s["events"]), 1.0, 1.0, "fix", 0.0, B_RAMP, rng0), s["row"])
    for s in attack:
        n0[s["sid"]] = L.features(L.transform(s["events"], L.session_I(s["events"]), s["k"], s["k"], "fix", 0.0, B_RAMP, rng0), s["row"])
    n0.update({s["sid"]: s["row"] for s in sc})  # SC: original = table IV SC condition

    # N2 (rule_fpr_check build() recipe: rng 3000+r, normal first then MV, same list order)
    n2 = []
    for r in range(NREP):
        rng = np.random.default_rng(3000 + r)
        f = {}
        for s in normal:
            f[s["sid"]] = L.features(L.transform(s["events"], L.session_I(s["events"]), 1.0, 1.0, "fix", 0.02, B_RAMP, rng), s["row"])
        for s in attack:
            f[s["sid"]] = L.features(L.transform(s["events"], L.session_I(s["events"]), s["k"], s["k"], "fix", 0.02, B_RAMP, rng), s["row"])
        n2.append(f)
    # N2 regeneration check: RV04 tau=2% normal FP count per rep must equal rule_fpr_check (7,8,3,1,6)
    fp = [sum(abs(s["row"]["iso_cur_present_max"] - f[s["sid"]]["kb_I"]) / f[s["sid"]]["kb_I"] > 0.02 for s in normal) for f in n2]
    log(f"N2 check RV04 tau=2% normal FP per rep = {fp} (rule_fpr_check: 7,8,3,1,6)")
    log(f"features built ({time.time() - t0:.0f}s)")

    runs = [("A3-MV", "N0", 0, normal + attack, n0), ("A3-SC", "N0", 0, normal + sc, n0)]
    runs += [("A3-MV", "N2", r, normal + attack, n2[r]) for r in range(NREP)]
    runs += [("A3-MV", "RAW", 0, normal + attack, raw), ("A3-SC", "RAW", 0, normal + sc, raw)]
    allrows = []
    for task, cond, rep, sess, feats in runs:
        for scope in SCOPES:
            for d in lobo(sess, feats, scope, iso_cols, ocpp_cols):
                d.update(task=task, cond=cond, rep=rep)
                allrows.append(d)
        log(f"done {task} {cond} rep{rep} ({time.time() - t0:.0f}s)")
    scores = pd.DataFrame(allrows)
    front = ["task", "cond", "rep", "direction", "scope", "session_id", "batch", "label", "attack", "k_or_offset"]
    scores = scores[front + [c for c in scores.columns if c not in front]]
    scores.to_csv(os.path.join(OUT, "lobo_session_scores.csv"), index=False)

    gcols = ["task", "cond", "rep", "direction", "scope"]
    main_t = summarize(scores, gcols)
    main_t.to_csv(os.path.join(OUT, "lobo_main_pooled.csv"), index=False)
    summarize(scores, gcols, subgroup=True).to_csv(os.path.join(OUT, "lobo_aux_per_strength.csv"), index=False)
    n2m = main_t[main_t.cond == "N2"].groupby(["task", "direction", "scope"], sort=False)[
        ["recall", "fpr", "auroc", "tp", "fp"]].agg(["mean", "min", "max"])
    n2m.columns = ["_".join(c) for c in n2m.columns]
    n2m.reset_index().to_csv(os.path.join(OUT, "lobo_n2_rep_mean.csv"), index=False)

    # reproduction check: exact old recipe (a4mv_train_eval.lobo_check: RF random_state=42,
    # single fit, meta row order, csv column order, S-CROSS)
    feats_csv = pd.read_csv(os.path.join(RESULTS_ROOT, "A3-MV-SC", "a4mv_features.csv"))
    df = pd.read_csv(os.path.join(RESULTS_ROOT, "A3-MV-SC", "a4mv_meta.csv")).merge(feats_csv, on="session_id")
    feat_csv = [c for c in feats_csv.columns if c != "session_id"]
    cols_o = ([c for c in feat_csv if c.startswith("iso_") or c.startswith("n_iso")]
              + [c for c in feat_csv if c.startswith("ocpp_") or c.startswith("n_ocpp")]
              + [c for c in feat_csv if c.startswith("cross_")])
    rep_rows = []
    for task, lab in (("A3-MV", 1), ("A3-SC", 2)):
        sub = df[df.label.isin([0, lab])]
        for train_on, test_on in DIRS:
            tr, te = sub[sub.batch == train_on], sub[sub.batch == test_on]
            ytr, yte = (tr.label == lab).astype(int).to_numpy(), (te.label == lab).astype(int).to_numpy()
            clf = build_models(42, 1.0)["RandomForest"].fit(tr[cols_o].to_numpy(float), ytr)
            p = clf.predict(te[cols_o].to_numpy(float))
            rep_rows.append(dict(task=task, direction=f"{train_on}->{test_on}", recipe="old (seed42, csv order)",
                                 recall=p[yte == 1].mean(), fpr=p[yte == 0].mean()))
    rep = pd.DataFrame(rep_rows)
    rep.to_csv(os.path.join(OUT, "lobo_repro_check.csv"), index=False)
    log("repro (old recipe): " + "; ".join(f"{r.task} {r.direction} rec={r.recall:.3f} fpr={r.fpr:.3f}" for r in rep.itertuples()))
    log(f"done total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
