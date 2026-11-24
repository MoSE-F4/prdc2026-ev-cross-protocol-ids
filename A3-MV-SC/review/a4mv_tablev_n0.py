#!/usr/bin/env python3
"""Table V replacement with leak-removed (N0) values + ISO-only k=0.90 diagnosis.
Request 6 from 03-evids-53. Pre-registered: results/tableV_n0/preregistration.md (16:33 KST).

No new collection. Reuses a4mv_leakfix (load_all/transform/features) and
a4mv_train_eval (build_models/eval_kfold/summarize) unchanged.

Usage: python A3-MV-SC/review/a4mv_tablev_n0.py
"""
import csv
import datetime
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

A4 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
add_path("A3-MV-SC/models")
add_path("A3-MV-SC/review")
import a4mv_leakfix as L  # noqa: E402
from a4mv_train_eval import build_models, eval_kfold, summarize  # noqa: E402

OUT = results_dir("A3-MV-SC", "tableV_n0")
K_REAL = [0.95, 0.90, 0.85, 0.80]
B_RAMP = 2.4558
MODELS = ("LogisticRegression", "RandomForest", "XGBoost")
META_DIRS = {"batchA": "a4mv_full_batchA", "batchB": "a4mv_full_batchB"}


def log(msg):
    line = f"[{datetime.datetime.now():%F %T}] {msg}"
    print(line, flush=True)
    with open(os.path.join(OUT, "progress.log"), "a") as f:
        f.write(line + "\n")


def write(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def boot_ci(pos, neg, seed=0, n=1000):
    rng = np.random.default_rng(seed)
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    b = [L.auroc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(n)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def oof_rf(X, y, seeds=(0, 1, 2)):
    s = np.zeros(len(y))
    for seed in seeds:
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            clf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=1)
            clf.fit(X[tr], y[tr])
            s[te] += clf.predict_proba(X[te])[:, 1] / 3
    return s


def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 0 else 0.0


def greedy_match(attack_vals, normal_vals, normal_ids, k=2, seed=0):
    """Same recipe as a4mv_sv_diagnostics.greedy_match: seeded random attack order,
    nearest not-yet-used normal sessions by |value difference|."""
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(attack_vals))
    remaining = list(zip(normal_vals, normal_ids))
    used = []
    for i in order:
        remaining.sort(key=lambda t: abs(t[0] - attack_vals[i]))
        pick = remaining[:k]
        used += [sid for _, sid in pick]
        remaining = remaining[k:]
        if not remaining:
            break
    return used


def main():
    os.makedirs(OUT, exist_ok=True)
    log("start (request 6)")
    sessions = L.load_all()
    normal = [s for s in sessions if s["label"] == 0]
    attack = [s for s in sessions if s["label"] == 1]
    log(f"sessions: normal={len(normal)} A4-MV={len(attack)}")

    rng0 = np.random.default_rng(0)
    raw_f = {s["sid"]: L.features(s["events"], s["row"]) for s in sessions}
    n0_f = {}
    for s in normal:
        n0_f[s["sid"]] = L.features(L.transform(s["events"], L.session_I(s["events"]), 1.0, 1.0, "fix", 0.0, B_RAMP, rng0), s["row"])
    for s in attack:
        I_obs = L.session_I(s["events"])
        n0_f[s["sid"]] = L.features(L.transform(s["events"], I_obs, s["k"], s["k"], "fix", 0.0, B_RAMP, rng0), s["row"])

    iso_cols = [c for c in normal[0]["row"] if c.startswith("iso_") or c.startswith("n_iso")]
    cross_cols = ["cross_current_ratio", "cross_energy_ratio", "cross_soc_diff"]

    def X_of(sess, feats, scope):
        rows = []
        for s in sess:
            f = feats[s["sid"]]
            if scope == "S-ISO":
                rows.append([s["row"][c] for c in iso_cols])
            elif scope == "S-OCPP":
                rows.append([f[c] for c in L.OCPP_COLS])
            else:
                rows.append([s["row"][c] for c in iso_cols] + [f[c] for c in L.OCPP_COLS] + [f[c] for c in cross_cols])
        return np.array(rows, float)

    # ---------------- Part 1
    p1, oofrows = [], []
    for k in K_REAL:
        ak = [s for s in attack if abs(s["k"] - k) < 1e-9]
        sess = normal + ak
        y = np.r_[np.zeros(len(normal)), np.ones(len(ak))].astype(int)
        row = dict(k=k, n_attack=len(ak), n_normal=len(normal))
        for scope in ("S-ISO", "S-OCPP", "S-CROSS"):
            Xn0 = X_of(sess, n0_f, scope)
            summ = summarize(eval_kfold(Xn0, y)).set_index("model")
            for mdl in MODELS:
                row[f"{scope}_{mdl}_N0_fold_auroc"] = round(float(summ.loc[mdl, "auroc_mean"]), 4)
                row[f"{scope}_{mdl}_N0_fold_sd"] = round(float(summ.loc[mdl, "auroc_std"]), 4)
            Xraw = X_of(sess, raw_f, scope)
            summ_r = summarize(eval_kfold(Xraw, y)).set_index("model")
            for mdl in MODELS:
                row[f"{scope}_{mdl}_RAW_fold_auroc"] = round(float(summ_r.loc[mdl, "auroc_mean"]), 4)
            row[f"{scope}_RF_N0_vs_RAW_absdiff"] = round(abs(summ.loc["RandomForest", "auroc_mean"] - summ_r.loc["RandomForest", "auroc_mean"]), 6)
            # OOF + CI for ISO and OCPP (RF)
            if scope in ("S-ISO", "S-OCPP"):
                sc = oof_rf(Xn0, y)
                a_ = L.auroc(sc[y == 1], sc[y == 0])
                lo, hi = boot_ci(sc[y == 1], sc[y == 0], seed=int(k * 100))
                row[f"{scope}_RF_N0_oof_auroc"] = round(float(a_), 4)
                row[f"{scope}_RF_N0_oof_ci_lo"], row[f"{scope}_RF_N0_oof_ci_hi"] = round(lo, 4), round(hi, 4)
                scr = oof_rf(Xraw, y)
                ar = L.auroc(scr[y == 1], scr[y == 0])
                lor, hir = boot_ci(scr[y == 1], scr[y == 0], seed=int(k * 100) + 7)
                row[f"{scope}_RF_RAW_oof_auroc"] = round(float(ar), 4)
                row[f"{scope}_RF_RAW_oof_ci_lo"], row[f"{scope}_RF_RAW_oof_ci_hi"] = round(lor, 4), round(hir, 4)
                # per-seed / per-fold detail (Part 2-1, ISO only)
                if scope == "S-ISO":
                    for seed in (0, 1, 2):
                        folds = []
                        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xn0, y):
                            clf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=1)
                            clf.fit(Xn0[tr], y[tr])
                            from sklearn.metrics import roc_auc_score
                            folds.append(roc_auc_score(y[te], clf.predict_proba(Xn0[te])[:, 1]))
                        oofrows.append(dict(k=k, scope=scope, seed=seed, mean_fold_auroc=round(float(np.mean(folds)), 4),
                                            folds=" ".join(f"{v:.3f}" for v in folds)))
        p1.append(row)
        log(f"[P1] k={k} ISO RF {row['S-ISO_RandomForest_N0_fold_auroc']} | OCPP RF {row['S-OCPP_RandomForest_N0_fold_auroc']} "
            f"(OOF {row['S-OCPP_RF_N0_oof_auroc']} [{row['S-OCPP_RF_N0_oof_ci_lo']},{row['S-OCPP_RF_N0_oof_ci_hi']}]) | "
            f"CROSS RF {row['S-CROSS_RandomForest_N0_fold_auroc']} | ISO N0-vs-RAW diff {row['S-ISO_RF_N0_vs_RAW_absdiff']}")
    write("tableV_n0_full.csv", p1)
    write("iso_per_seed_folds.csv", oofrows)

    # Part 1-8: does the N0 transform touch A4-SV sessions?
    sv = [s for s in sessions if s["label"] == 2]
    if sv:
        d = 0.0
        for s in sv:
            f0 = L.features(s["events"], s["row"])
            f1 = L.features(L.transform(s["events"], L.session_I(s["events"]), 1.0, 1.0, "fix", 0.0, B_RAMP, rng0), s["row"])
            d = max(d, max(abs(f0[c] - f1[c]) for c in L.OCPP_COLS))
        log(f"[P1-8] A4-SV sessions (n={len(sv)}) max |N0 - raw| over S-OCPP features = {d:.2e}")
    else:
        log("[P1-8] no A4-SV sessions in the cached parse (label 2 filtered by a4mv_leakfix.load_all) - checked separately")

    # ---------------- Part 2
    meta = {}
    for b, d in META_DIRS.items():
        for r in csv.DictReader(open(os.path.join(DATA_ROOT, "A3-MV-SC", d, "session_metadata.csv"))):
            r["batch"] = b
            meta[r["session_id"]] = r

    def cov(s):
        m = meta[s["sid"]]
        t0 = datetime.datetime.fromisoformat(m["start_time"].replace("Z", "+00:00"))
        t1 = datetime.datetime.fromisoformat(m["end_time"].replace("Z", "+00:00"))
        return dict(target_current_A=float(m["target_current_A"]), initial_soc=float(m["initial_soc"]),
                    target_soc=float(m["target_soc"]), capacity_wh=float(m["capacity_wh"]),
                    duration_s=(t1 - t0).total_seconds(), n_iso_cur_present=float(s["row"]["n_iso_cur_present"]),
                    iso_energy_final=float(s["row"]["iso_energy_final"]), batchA=1.0 if m["batch"] == "batchA" else 0.0)

    covn = [cov(s) for s in normal]
    rows2 = []
    for k in K_REAL:
        ak = [s for s in attack if abs(s["k"] - k) < 1e-9]
        cova = [cov(s) for s in ak]
        for v in covn[0]:
            a_ = [c[v] for c in cova]
            n_ = [c[v] for c in covn]
            if v == "batchA":
                tab = [[sum(a_), len(a_) - sum(a_)], [sum(n_), len(n_) - sum(n_)]]
                p = stats.fisher_exact(np.array(tab, int))[1]
                rows2.append(dict(k=k, var=v, attack_mean=round(float(np.mean(a_)), 3), normal_mean=round(float(np.mean(n_)), 3),
                                  cohens_d=np.nan, p=round(float(p), 4), test="fisher"))
            else:
                rows2.append(dict(k=k, var=v, attack_mean=round(float(np.mean(a_)), 3), normal_mean=round(float(np.mean(n_)), 3),
                                  cohens_d=round(cohens_d(a_, n_), 3),
                                  p=round(float(stats.mannwhitneyu(a_, n_, alternative="two-sided").pvalue), 4), test="mwu"))
    write("part2_covariates.csv", rows2)
    big = [r for r in rows2 if r["k"] == 0.90 and r["test"] == "mwu" and abs(r["cohens_d"]) >= 0.5 and r["p"] < 0.05]
    log(f"[P2-2] k=0.90 biased covariates (|d|>=0.5 and p<0.05): {[(r['var'], r['cohens_d'], r['p']) for r in big]}")
    for r in rows2:
        if r["k"] == 0.90:
            log(f"[P2-2] k=0.90 {r['var']}: attack {r['attack_mean']} normal {r['normal_mean']} d={r['cohens_d']} p={r['p']}")

    # Part 2-3: ISO RF importance at k=0.90
    ak90 = [s for s in attack if abs(s["k"] - 0.90) < 1e-9]
    sess90 = normal + ak90
    y90 = np.r_[np.zeros(len(normal)), np.ones(len(ak90))].astype(int)
    X90 = X_of(sess90, n0_f, "S-ISO")
    clf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=0, n_jobs=1).fit(X90, y90)
    imp = sorted(zip(iso_cols, clf.feature_importances_), key=lambda t: -t[1])[:5]
    improws = []
    for name, val in imp:
        col = np.array([s["row"][name] for s in sess90], float)
        improws.append(dict(feature=name, importance=round(float(val), 4),
                            attack_mean=round(float(col[y90 == 1].mean()), 3), normal_mean=round(float(col[y90 == 0].mean()), 3),
                            direction="attack higher" if col[y90 == 1].mean() > col[y90 == 0].mean() else "attack lower",
                            single_feature_auroc=round(float(L.auroc(col[y90 == 1], col[y90 == 0])), 4)))
    write("part2_iso_importance_k090.csv", improws)
    for r in improws:
        log(f"[P2-3] {r}")

    # Part 2-4: matching on the most biased covariate (if any)
    match_rows = []
    if big:
        var = max(big, key=lambda r: abs(r["cohens_d"]))["var"]
        log(f"[P2-4] matching variable = {var}")
        av = [cov(s)[var] for s in ak90]
        nv = [cov(s)[var] for s in normal]
        ids = greedy_match(av, nv, [s["sid"] for s in normal], k=2, seed=0)
        mn = [s for s in normal if s["sid"] in set(ids)]
        sess_m = mn + ak90
        ym = np.r_[np.zeros(len(mn)), np.ones(len(ak90))].astype(int)
        Xm = X_of(sess_m, n0_f, "S-ISO")
        summ = summarize(eval_kfold(Xm, ym)).set_index("model")
        sc = oof_rf(Xm, ym)
        lo, hi = boot_ci(sc[ym == 1], sc[ym == 0], seed=42)
        match_rows.append(dict(matched_on=var, n_normal=len(mn), n_attack=len(ak90),
                               attack_mean=round(float(np.mean(av)), 3),
                               matched_normal_mean=round(float(np.mean([cov(s)[var] for s in mn])), 3),
                               all_normal_mean=round(float(np.mean(nv)), 3),
                               RF_fold_auroc=round(float(summ.loc["RandomForest", "auroc_mean"]), 4),
                               RF_oof_auroc=round(float(L.auroc(sc[ym == 1], sc[ym == 0])), 4),
                               RF_oof_ci_lo=round(lo, 4), RF_oof_ci_hi=round(hi, 4),
                               LogReg_fold_auroc=round(float(summ.loc["LogisticRegression", "auroc_mean"]), 4),
                               XGB_fold_auroc=round(float(summ.loc["XGBoost", "auroc_mean"]), 4)))
        write("part2_matched_iso.csv", match_rows)
        log(f"[P2-4] {match_rows[0]}")
    else:
        log("[P2-4] no covariate met |d|>=0.5 and p<0.05 at k=0.90 -> matching not run (pre-registered)")
    log("done")


if __name__ == "__main__":
    main()
