#!/usr/bin/env python3
"""PRDC Reviewer 1 Comment 3 - four follow-up checks on the A4-MV OCPP-only bound.

Read-only w.r.t. existing scripts/results: imports functions from a4mv_kbound.py and
a4mv_leakfix.py (never calls their main()/log()), writes only to results/r1c3/.

Checks (criteria fixed here, before any of these numbers were computed):
  1  Coverage of the 7 classifier features that are neither in the 6-variable bound
     nor constants/copies of it (ocpp_voltage_max/min/std, n_ocpp_current/events/
     outbound/voltage). normal 60 vs A4-MV 64 (pooled) and vs each k (16).
       - per feature: continuous -> KS p; count -> permutation chi-square p (5000);
         Holm over the 7 features (pooled). Also rank AUROC with permutation p.
       - RF on the 7 features only, original protocol (RF300 balanced, 5-fold x
         seeds 0,1,2), label-permutation null (200 perms) -> one-sided p.
       criterion: "no extra information" is supported if no Holm-adjusted p < 0.05
       AND pooled RF7 permutation p >= 0.05.
  2  Bandwidth sensitivity of the N0 (leak-removed) bound, sets a and c:
     Scott x {0.5, 1, 2} on both KDEs, m=20000, same seed as a4mv_leakfix (rng(1)).
     x1 must reproduce leakfix_bound_curve_summary.csv.
  3  Bias of the N0 KDE-vs-KDE plug-in estimator, sets a and c:
       3a cross-fitted AUROC (10-fold over sessions, paired pools, 20 repeats):
          densities fitted on train sessions, held-out sessions scored. This is an
          achievable-performance estimate (pessimistic), not an upper bound.
       3b disjoint split-half floor (200 splits): estimator on normal half A vs
          normal half B (truth 0.5) and on A vs T_k(B); n=30 per pool.
       3c subsampling without replacement (48 of 60, paired, 300 reps) to see
          whether the upward shift of the bootstrap CI comes from duplicated rows.
     criterion: plug-in bias is called material if the split-half null (c) exceeds
     0.55 or if plug-in minus cross-fitted exceeds 0.05 at any collected k.
  4  Current-only bound from a single source: re-run a4mv_kbound track E(a)
     (same seeds -> must reproduce a4mv_kbound_table.csv) and tabulate next to the
     N0 (a) values and the raw rank AUROC of normal x k.

Usage: python a4mv_r1c3_checks.py [--jobs 32]
"""
import argparse
import csv
import datetime
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, ks_2samp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
import a4mv_kbound as K  # noqa: E402
import a4mv_leakfix as L  # noqa: E402

OUT = results_dir("A3-MV-SC", "r1c3")
K_REAL = [0.95, 0.90, 0.85, 0.80]
EXTRA7 = ["ocpp_voltage_max", "ocpp_voltage_min", "ocpp_voltage_std",
          "n_ocpp_current", "n_ocpp_events", "n_ocpp_outbound", "n_ocpp_voltage"]
CONT = EXTRA7[:3]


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


# ------------------------------------------------------------------ check 1
def chi2_stat(x, y):
    t = pd.crosstab(x, y).to_numpy(float)
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
    return float(((t - e) ** 2 / e).sum())


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def rf7_job(args):
    X, y, seed = args
    if seed is not None:
        y = np.random.default_rng(seed).permutation(y)
    return L.rf_auroc(X, y)[0]


def check1(df, jobs, nperm_rf=200, nperm=5000):
    rng = np.random.default_rng(101)
    subsets = {"pooled": df} | {f"k={k}": df[(df.label == 0) | (np.isclose(df.scale.astype(float), k))] for k in K_REAL}
    rows = []
    for name, d in subsets.items():
        y = d.label.to_numpy()
        for c in EXTRA7:
            x = d[c].to_numpy(float)
            au = L.auroc(x[y == 1], x[y == 0])
            perm_au = np.array([L.auroc(x[yp == 1], x[yp == 0]) for yp in (rng.permutation(y) for _ in range(nperm))])
            p_au = float((np.sum(np.abs(perm_au - 0.5) >= abs(au - 0.5) - 1e-12) + 1) / (nperm + 1))
            if c in CONT:
                test, p = "KS", float(ks_2samp(x[y == 1], x[y == 0]).pvalue)
            else:
                obs = chi2_stat(x, y)
                pc = np.array([chi2_stat(x, rng.permutation(y)) for _ in range(nperm)])
                test, p = "perm-chi2", float((np.sum(pc >= obs - 1e-12) + 1) / (nperm + 1))
            rows.append(dict(subset=name, feature=c, n_normal=int((y == 0).sum()), n_attack=int((y == 1).sum()),
                             auroc=round(au, 4), p_perm_auroc=round(p_au, 4), test=test, p=round(p, 4)))
        ps = [r["p"] for r in rows if r["subset"] == name]
        for r, a in zip([r for r in rows if r["subset"] == name], holm(ps)):
            r["p_holm"] = round(float(a), 4)
    write("check1_extra7_univariate.csv", rows)

    rf_rows = []
    with Pool(jobs) as pool:
        for name, d in subsets.items():
            X, y = d[EXTRA7].to_numpy(float), d.label.to_numpy()
            res = pool.map(rf7_job, [(X, y, None)] + [(X, y, 5000 + i) for i in range(nperm_rf)])
            obs, null = res[0], np.array(res[1:])
            rf_rows.append(dict(subset=name, rf7_auroc=round(obs, 4), null_mean=round(null.mean(), 4),
                                null_p95=round(float(np.percentile(null, 95)), 4),
                                p_perm_one_sided=round(float((np.sum(null >= obs) + 1) / (nperm_rf + 1)), 4)))
            log(f"[1] RF7 {rf_rows[-1]}")
    write("check1_extra7_rf.csv", rf_rows)
    # batch breakdown of the count features (diagnosis only)
    bt = df.groupby(["batch", "label"])[EXTRA7[3:]].mean().round(3).reset_index()
    bt.to_csv(os.path.join(OUT, "check1_counts_by_batch.csv"), index=False)
    return rows, rf_rows


# ------------------------------------------------------------------ N0 pools
def n0_pools():
    sessions = L.load_all()
    normal = [s for s in sessions if s["label"] == 0]
    nf0 = [L.features(s["events"], s["row"]) for s in normal]
    I0 = np.array([f["kb_I"] for f in nf0])
    E0 = np.array([f["kb_Esoc"] for f in nf0])
    _, b = np.linalg.lstsq(np.c_[I0, np.ones_like(I0)], E0, rcond=None)[0]
    rng = np.random.default_rng(0)  # unused by transform when sigma == 0
    syn = {k: [L.features(L.transform(s["events"], L.session_I(s["events"]), 1.0, k, "fix", 0.0, b, rng), s["row"])
               for s in normal] for k in K_REAL}
    return nf0, syn, b


def kde_est(Zn, Za, rng, m, f=1.0):
    def fit(Z):
        n, d = Z.shape
        return gaussian_kde(Z.T, bw_method=n ** (-1.0 / (d + 4)) * f)
    fn, fa = fit(Zn), fit(Za)
    zn, za = fn.resample(m, seed=rng).T, fa.resample(m, seed=rng).T
    s = lambda z: np.nan_to_num(fa.logpdf(z.T) - fn.logpdf(z.T), nan=0, posinf=700, neginf=-700)  # noqa: E731
    return L.auroc(s(za), s(zn))


def crossfit(Zn, Za, rng, folds=10, reps=20):
    n, out = len(Zn), []
    for _ in range(reps):
        perm = rng.permutation(n)
        sn, sa = np.empty(n), np.empty(n)
        for te in np.array_split(perm, folds):
            tr = np.setdiff1d(perm, te)
            fn, fa = gaussian_kde(Zn[tr].T), gaussian_kde(Za[tr].T)
            s = lambda z: np.nan_to_num(fa.logpdf(z.T) - fn.logpdf(z.T), nan=0, posinf=700, neginf=-700)  # noqa: E731
            sn[te], sa[te] = s(Zn[te]), s(Za[te])
        out.append(L.auroc(sa, sn))
    return float(np.mean(out)), float(np.std(out))


def check2_3(nf, syn):
    ref = {(r["set"], float(r["k"])): float(r["bound_mean"])
           for r in csv.DictReader(open(os.path.join(RESULTS_ROOT, "A3-MV-SC", "leakfix", "leakfix_bound_curve_summary.csv")))
           if r["cond"] == "N0"}
    r2, r3 = [], []
    for st, (cols, logm) in L.KB.items():
        Zn = L.zmat(nf, cols, logm)
        for k in K_REAL:
            Za = L.zmat(syn[k], cols, logm)
            # check 2
            bw = {f: kde_est(Zn, Za, np.random.default_rng(1), 20000, f) for f in (0.5, 1.0, 2.0)}
            r2.append(dict(set=st, k=k, leakfix_reported=ref[(st, k)], scott_x1=round(bw[1.0], 4),
                           scott_x0_5=round(bw[0.5], 4), scott_x2=round(bw[2.0], 4)))
            # check 3a
            cf, cf_sd = crossfit(Zn, Za, np.random.default_rng(31))
            # check 3b
            g = np.random.default_rng(32)
            null, att = [], []
            for _ in range(200):
                p = g.permutation(len(Zn))
                A, B = p[:30], p[30:]
                try:
                    null.append(kde_est(Zn[A], Zn[B], g, 5000))
                    att.append(kde_est(Zn[A], Za[B], g, 5000))
                except np.linalg.LinAlgError:
                    pass
            null, att = np.array(null), np.array(att)
            # check 3c
            g = np.random.default_rng(33)
            sub = []
            for _ in range(300):
                idx = g.choice(len(Zn), 48, replace=False)
                sub.append(kde_est(Zn[idx], Za[idx], g, 3000))
            sub = np.array(sub)
            r3.append(dict(set=st, k=k, plugin_n60=round(bw[1.0], 4),
                           crossfit_mean=round(cf, 4), crossfit_sd_over_repeats=round(cf_sd, 4),
                           plugin_minus_crossfit=round(bw[1.0] - cf, 4),
                           splithalf_null_mean=round(null.mean(), 4), splithalf_null_p95=round(float(np.percentile(null, 95)), 4),
                           splithalf_attack_mean=round(att.mean(), 4),
                           splithalf_attack_p2_5=round(float(np.percentile(att, 2.5)), 4),
                           splithalf_attack_p97_5=round(float(np.percentile(att, 97.5)), 4),
                           n_splits_ok=len(null),
                           subsample48_mean=round(sub.mean(), 4), subsample48_p2_5=round(float(np.percentile(sub, 2.5)), 4),
                           subsample48_p97_5=round(float(np.percentile(sub, 97.5)), 4)))
            log(f"[2] {r2[-1]}")
            log(f"[3] {r3[-1]}")
    write("check2_n0_bandwidth.csv", r2)
    write("check3_n0_bias.csv", r3)
    return r2, r3


# ------------------------------------------------------------------ check 4
def check4(nf, syn, nboot=1000):
    normal = [r for r in K.load_sessions() if r["label"] == 0]
    cols, scaled, logm = K.SETS["a_current"]
    Z = K.to_z(normal, cols, logm)
    pt = K.kde_bound(Z, scaled, K.K_GRID, np.random.default_rng(1), m=20000)
    rng = np.random.default_rng(12345)  # a_current is the first set in a4mv_kbound.main -> same stream
    boots = np.empty((nboot, len(K.K_GRID)))
    for bi in range(nboot):
        boots[bi] = K.kde_bound(Z[rng.integers(0, len(Z), len(Z))], scaled, K.K_GRID, rng, m=2000)
    lo, hi = np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)
    old = {float(r["k"]): r for r in csv.DictReader(open(os.path.join(RESULTS_ROOT, "A3-MV-SC", "kbound", "a4mv_kbound_table.csv")))}
    n0 = {float(r["k"]): r for r in csv.DictReader(open(os.path.join(RESULTS_ROOT, "A3-MV-SC", "leakfix", "leakfix_bound_curve_summary.csv")))
          if r["cond"] == "N0" and r["set"] == "a"}
    In = np.array([r["I"] for r in normal])
    rows = []
    for k in K_REAL:
        i = K.K_GRID.index(k)
        o = old[k]
        rows.append(dict(k=k, kbound_rerun=round(pt[i], 4), kbound_rerun_ci_lo=round(float(lo[i]), 4),
                         kbound_rerun_ci_hi=round(float(hi[i]), 4),
                         kbound_stored=o["emp_a_current"], kbound_stored_ci_lo=o["emp_a_current_ci_lo"],
                         kbound_stored_ci_hi=o["emp_a_current_ci_hi"],
                         n0_a=n0[k]["bound_mean"], n0_a_ci_lo=n0[k]["ci_lo_mean"], n0_a_ci_hi=n0[k]["ci_hi_mean"],
                         raw_rank_normal_x_k=round(L.auroc(-In * k, -In), 4),
                         raw_rank_n0_rounded=round(L.auroc(-np.array([f["kb_I"] for f in syn[k]]),
                                                           -np.array([f["kb_I"] for f in nf])), 4)))
        log(f"[4] {rows[-1]}")
    write("check4_current_only_sources.csv", rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=32)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    log(f"start jobs={args.jobs}")
    feats = pd.read_csv(os.path.join(RESULTS_ROOT, "A3-MV-SC", "a4mv_features.csv"))
    meta = pd.read_csv(os.path.join(RESULTS_ROOT, "A3-MV-SC", "a4mv_meta.csv"))
    df = meta.merge(feats, on="session_id")
    df = df[df.label.isin([0, 1])].reset_index(drop=True)
    log(f"sessions: normal={int((df.label == 0).sum())} attack={int((df.label == 1).sum())}")

    u, _ = check1(df, args.jobs)
    for r in u:
        if r["subset"] == "pooled":
            log(f"[1] {r}")
    nf, syn, b = n0_pools()
    log(f"N0 pools rebuilt, ramp part b={b:.4f}")
    check2_3(nf, syn)
    check4(nf, syn)
    log("done")


if __name__ == "__main__":
    main()
