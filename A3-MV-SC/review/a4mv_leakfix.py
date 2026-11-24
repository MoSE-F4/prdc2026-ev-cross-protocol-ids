#!/usr/bin/env python3
"""A4-MV leak-removal post-hoc re-evaluation (request 2 from 03-evids-53).

Pre-registered protocol: results/leakfix/preregistration.md (written 15:12 KST
before any transformed metric was computed). No new collection; the original
148-session logs are only read (60 normal + 64 A4-MV used).

Attack OCPP samples are regenerated as a grey-box attacker that keeps the OCPP
channel internally consistent:
  current  : round(k * I_true)            (N0)   /  k * I_true (noise conds)
  energy   : fixed ramp part b (intercept of normal E_at_SoC ~ a*I + b) kept,
             proportional part re-scaled by I_new / I_true
  power    : I_new * (P / I) of the original sample (charger's 400 V)
  voltage / SoC / timestamps untouched
Noise conditions add N(0, sigma) relative noise to current/energy/power samples
of BOTH classes (OCPP side only) and quantise to 0.01 A / 1 Wh / 1 W.

Usage (baseline_venv: numpy/scipy/pandas/sklearn):
  python a4mv_leakfix.py --boot 1000 --jobs 17
  /usr/bin/python3 a4mv_leakfix_plot.py
"""
import argparse
import datetime
import glob
import os
import pickle
import re
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, rankdata, ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
add_path("A3-MV-SC/features")
from a4_gate_check import parse_ocpp_transaction_events  # noqa: E402

DATA = os.path.join(DATA_ROOT, "A3-MV-SC")
OUT = results_dir("A3-MV-SC", "leakfix")
K_REAL = [0.95, 0.90, 0.85, 0.80]
K_CURVE = [0.95, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50, 0.30]
CONDS = {"RAW": None, "N0": 0.0, "N0.5": 0.005, "N1": 0.01, "N2": 0.02}
COND_NO = {"N0.5": 1, "N1": 2, "N2": 3}
NREP = 5
SEEDS = (0, 1, 2)


def log(msg):
    line = f"[{datetime.datetime.now():%F %T}] {msg}"
    print(line, flush=True)
    with open(os.path.join(OUT, "progress.log"), "a") as f:
        f.write(line + "\n")


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    r = rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def boot_auroc_ci(pos, neg, n, rng):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    b = [auroc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(n)]
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def ts(s):
    return datetime.datetime.strptime(s, "%Y-%m-%dT%H:%M:%S.%fZ").timestamp()


# ------------------------------------------------------------------ loading
def load_all():
    cache = os.path.join(OUT, "_parsed_cache.pkl")
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    feats = pd.read_csv(os.path.join(RESULTS_ROOT, "A3-MV-SC", "a4mv_features.csv"))
    meta = pd.read_csv(os.path.join(RESULTS_ROOT, "A3-MV-SC", "a4mv_meta.csv"))
    df = meta.merge(feats, on="session_id")
    df = df[df.label.isin([0, 1])].reset_index(drop=True)
    paths = {}
    for b in ("a4mv_full_batchA", "a4mv_full_batchB"):
        for f in glob.glob(os.path.join(DATA, b, "*_ocpp.log")):
            sid = re.sub(r"^a4full_\d+_|_ocpp\.log$", "", os.path.basename(f))
            paths[sid] = f
    sessions = []
    for _, r in df.iterrows():
        ev = parse_ocpp_transaction_events(paths[r.session_id])
        sessions.append(dict(sid=r.session_id, label=int(r.label), k=float(r.scale) if r.label == 1 else 1.0,
                             batch=r.batch, events=ev, row=r.to_dict()))
    pickle.dump(sessions, open(cache, "wb"))
    return sessions


def session_I(ev):
    cur = [v for _, s in ev for m, c, v, t in s if m == "Current.Import" and v is not None and v > 0.3]
    return float(np.mean(cur))


# ------------------------------------------------------------------ transform
def transform(ev, I_obs, k_obs, k_new, mode, sigma, b, rng):
    """ev: parsed events. I_obs/k_obs: session reported current and the scale already
    applied to it (1.0 for normal). k_new: scale to apply (1.0 = keep class).
    mode: 'raw' (plain k scaling, no ramp fix, no rounding), 'fix' (grey-box consistent)."""
    I_true = I_obs / k_obs
    if k_new == 1.0 and k_obs == 1.0:
        I_new = I_true
    elif mode == "raw":
        I_new = k_new * I_true
    else:
        I_new = round(k_new * I_true) if sigma == 0 else k_new * I_true
    r = I_new / I_true
    noise = {}

    def nz(meas, t, x, q):
        if sigma is None or sigma == 0 or x == 0:
            return x
        key = (meas, t)
        if key not in noise:
            noise[key] = rng.normal(0.0, sigma)
        return float(np.round(x * (1 + noise[key]) / q) * q)

    out = []
    for et, samples in ev:
        ns = []
        for m, c, v, t in samples:
            if v is None:
                ns.append((m, c, v, t))
                continue
            if m == "Current.Import":
                x = I_new if v > 0.3 else v / k_obs * r  # steady samples are constant = I_obs
                x = nz(m, t, x, 0.01)
            elif m == "Energy.Active.Import.Register":
                e_true = v / k_obs
                if mode == "raw" or (k_new == 1.0 and k_obs == 1.0):
                    x = e_true * k_new if mode == "raw" else e_true
                else:
                    fixed = min(b, e_true)
                    x = fixed + max(e_true - b, 0.0) * r
                x = nz(m, t, x, 1.0)
            elif m == "Power.Active.Import":
                x = (v / k_obs) * r
                x = nz(m, t, x, 1.0)
            else:
                x = v
            ns.append((m, c, x, t))
        out.append((et, ns))
    return out


def _stats(vals, prefix, out):
    a = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
    for s in ("mean", "std", "min", "max"):
        out[f"{prefix}_{s}"] = float(getattr(np, s)(a)) if a.size else 0.0
    out[f"n_{prefix}"] = float(a.size)


def features(ev, row):
    """S-OCPP features exactly as a4mv_feature_extract.extract_ocpp_features, plus
    kbound variables and recomputed cross ratios."""
    cur, power, volt, soc_ts, energy = [], [], [], [], []
    for et, samples in ev:
        for m, c, v, t in samples:
            if v is None:
                continue
            if m == "Current.Import":
                cur.append(v)
            elif m == "Power.Active.Import":
                power.append(v)
            elif m == "Energy.Active.Import.Register":
                energy.append(v)
            elif m == "Voltage" and v > 200:
                volt.append(v)
            elif m == "SoC":
                soc_ts.append((t, v))
    out = {}
    _stats([v for v in cur if v > 0.3], "ocpp_current", out)
    _stats([v for v in power if v > 0.3], "ocpp_power", out)
    _stats(volt, "ocpp_voltage", out)
    out["ocpp_energy_final"] = float(max(energy)) if energy else 0.0
    out["ocpp_soc_last"] = float(soc_ts[-1][1]) if soc_ts else 0.0
    out["n_ocpp_events"] = row["n_ocpp_events"]
    out["n_ocpp_outbound"] = row["n_ocpp_outbound"]
    # kbound variables (Ended event holds the full sample history)
    ended = [s for et, s in ev if et == "Ended"]
    smp = ended[0] if ended else [x for _, s in ev for x in s]
    en = [(ts(t), v) for m, c, v, t in smp if m == "Energy.Active.Import.Register"]
    st = ts(soc_ts[-1][0])
    out["kb_I"] = out["ocpp_current_mean"]
    out["kb_E"] = out["ocpp_energy_final"]
    out["kb_T"] = max(t for t, _ in en) - min(t for t, _ in en)
    out["kb_V"] = out["ocpp_voltage_mean"]
    out["kb_SoC"] = out["ocpp_soc_last"]
    out["kb_Esoc"] = max(v for t, v in en if t <= st + 1e-3)
    out["cur_samples"] = [v for v in cur if v > 0.3]
    # cross (ISO side untouched)
    out["cross_current_ratio"] = out["ocpp_current_mean"] / row["iso_cur_present_mean"] if row["iso_cur_present_mean"] else 0.0
    out["cross_energy_ratio"] = out["ocpp_energy_final"] / row["iso_energy_final"] if row["iso_energy_final"] else 0.0
    out["cross_soc_diff"] = row["cross_soc_diff"]
    return out


OCPP_COLS = ["n_ocpp_current", "n_ocpp_events", "n_ocpp_outbound", "n_ocpp_power", "n_ocpp_voltage",
             "ocpp_current_max", "ocpp_current_mean", "ocpp_current_min", "ocpp_current_std",
             "ocpp_energy_final", "ocpp_power_max", "ocpp_power_mean", "ocpp_power_min", "ocpp_power_std",
             "ocpp_soc_last", "ocpp_voltage_max", "ocpp_voltage_mean", "ocpp_voltage_min", "ocpp_voltage_std"]
KB = {"a": (["kb_I"], [1]), "c": (["kb_I", "kb_E", "kb_T", "kb_V", "kb_SoC", "kb_Esoc"], [1, 1, 1, 1, 0, 1])}


def zmat(fl, cols, logm):
    X = np.array([[f[c] for c in cols] for f in fl], float)
    for j, lg in enumerate(logm):
        if lg:
            X[:, j] = np.log(np.maximum(X[:, j], 1e-6))
    return X


def kde_auroc(Zn, Za, rng, m=3000):
    try:
        fn, fa = gaussian_kde(Zn.T), gaussian_kde(Za.T)
    except np.linalg.LinAlgError:
        return np.nan
    zn, za = fn.resample(m, seed=rng).T, fa.resample(m, seed=rng).T
    s = lambda z: np.nan_to_num(fa.logpdf(z.T) - fn.logpdf(z.T), nan=0, posinf=700, neginf=-700)  # noqa: E731
    return auroc(s(za), s(zn))


def rf_auroc(X, y, want_importance=False, cols=None):
    aucs = []
    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for tr, te in skf.split(X, y):
            clf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=1)
            clf.fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
    imp = None
    if want_importance:
        clf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=0, n_jobs=1).fit(X, y)
        order = np.argsort(clf.feature_importances_)[::-1][:5]
        imp = "; ".join(f"{cols[i]}={clf.feature_importances_[i]:.3f}" for i in order)
    return float(np.mean(aucs)), float(np.std(aucs)), imp


# ------------------------------------------------------------------ one (condition, rep) job
def run_job(args):
    cond, rep, nboot, sessions, b = args
    sigma = CONDS[cond]
    mode = "raw" if cond == "RAW" else "fix"
    seed = 0 if cond in ("RAW", "N0") else 1000 * COND_NO[cond] + rep
    rng = np.random.default_rng(seed)
    normal = [s for s in sessions if s["label"] == 0]
    attack = [s for s in sessions if s["label"] == 1]
    res = dict(cond=cond, rep=rep, seed=seed, rows=[], curve=[], transform=[])

    # real dataset: normal (noise only) + attack re-generated at its own k
    nf = []
    for s in normal:
        ev = transform(s["events"], session_I(s["events"]), 1.0, 1.0, mode, sigma, b, rng)
        nf.append(features(ev, s["row"]))
    af = []
    for s in attack:
        I_obs = session_I(s["events"])
        k = s["k"]
        if mode == "raw":
            ev = transform(s["events"], I_obs, 1.0, 1.0, mode, sigma, b, rng)  # original reported values
        else:
            ev = transform(s["events"], I_obs, k, k, mode, sigma, b, rng)
        f = features(ev, s["row"])
        f["k"] = k
        f["I_true"] = I_obs / k
        af.append(f)

    # synthetic attack pools from normal sessions, all curve k (independent noise draws)
    syn = {}
    for k in K_CURVE:
        syn[k] = [features(transform(s["events"], session_I(s["events"]), 1.0, k, mode, sigma, b, rng), s["row"])
                  for s in normal]

    # --- Bayes bound curve with bootstrap
    brng = np.random.default_rng(seed + 777)
    n = len(nf)
    for set_name, (cols, logm) in KB.items():
        Zn = zmat(nf, cols, logm)
        pt = {k: kde_auroc(Zn, zmat(syn[k], cols, logm), np.random.default_rng(seed + 1), m=20000) for k in K_CURVE}
        boots = {k: [] for k in K_CURVE}
        Zs = {k: zmat(syn[k], cols, logm) for k in K_CURVE}
        for _ in range(nboot):
            idx = brng.integers(0, n, n)
            for k in K_CURVE:
                boots[k].append(kde_auroc(Zn[idx], Zs[k][idx], brng, m=3000))
        for k in K_CURVE:
            bb = np.array(boots[k], float)
            res["curve"].append(dict(cond=cond, rep=rep, set=set_name, k=k, bound=pt[k],
                                     ci_lo=float(np.nanpercentile(bb, 2.5)), ci_hi=float(np.nanpercentile(bb, 97.5)),
                                     n_nan_boot=int(np.isnan(bb).sum())))

    # --- per real k metrics
    In = np.array([f["kb_I"] for f in nf])
    En = np.array([f["kb_Esoc"] for f in nf])
    A_ = np.c_[In, np.ones_like(In)]
    loo = np.array([En[i] - A_[i] @ np.linalg.lstsq(np.delete(A_, i, 0), np.delete(En, i), rcond=None)[0]
                    for i in range(len(In))])
    coef = np.linalg.lstsq(A_, En, rcond=None)[0]
    offgrid = lambda f: float(np.mean([abs(v - round(v)) > 0.005 for v in f["cur_samples"]]))  # noqa: E731
    og_n = np.array([offgrid(f) for f in nf])
    # RV04 (amendment 1): steady-state ISO present current (session max) vs OCPP mean
    rv_n = np.array([abs(s["row"]["iso_cur_present_max"] - f["kb_I"]) / f["kb_I"] for f, s in zip(nf, normal)])
    rvm_n = np.array([abs(s["row"]["iso_cur_present_mean"] - f["kb_I"]) / f["kb_I"] for f, s in zip(nf, normal)])
    tol_matched = 0.02 if not sigma else max(0.02, 3 * sigma)
    for k in K_REAL:
        ak = [f for f in af if abs(f["k"] - k) < 1e-6]
        ask = [s for s in attack if abs(s["k"] - k) < 1e-6]
        # transform stats
        cs = np.concatenate([f["cur_samples"] for f in ak])
        it = np.concatenate([[f["I_true"]] * len(f["cur_samples"]) for f in ak])
        eff = np.array([f["kb_I"] / f["I_true"] for f in ak])
        res["transform"].append(dict(cond=cond, rep=rep, k=k,
                                     frac_samples_equal_true=float(np.mean(np.abs(cs - it) < 1e-3)),
                                     frac_sessions_equal_true=float(np.mean([abs(f["kb_I"] - f["I_true"]) < 1e-3 for f in ak])),
                                     eff_ratio_mean=float(eff.mean()), eff_ratio_min=float(eff.min()), eff_ratio_max=float(eff.max()),
                                     ks_p_I_over_k=float(ks_2samp([f["kb_I"] / k for f in ak], In).pvalue),
                                     ks_p_E_over_k=float(ks_2samp([f["kb_E"] / k for f in ak], [f["kb_E"] for f in nf]).pvalue)))
        # leak rules
        og_a = np.array([offgrid(f) for f in ak])
        er_a = np.array([f["kb_Esoc"] - (coef[0] * f["kb_I"] + coef[1]) for f in ak])
        og_auc = auroc(og_a, og_n)
        og_ci = boot_auroc_ci(og_a, og_n, nboot, np.random.default_rng(seed + 11))
        er_auc = auroc(-er_a, -loo)
        er_ci = boot_auroc_ci(-er_a, -loo, nboot, np.random.default_rng(seed + 12))
        # cross RV04
        rv_a = np.array([abs(s["row"]["iso_cur_present_max"] - f["kb_I"]) / f["kb_I"] for f, s in zip(ak, ask)])
        rv_auc = auroc(rv_a, rv_n)
        rvm_a = np.array([abs(s["row"]["iso_cur_present_mean"] - f["kb_I"]) / f["kb_I"] for f, s in zip(ak, ask)])
        rvm_auc = auroc(rvm_a, rvm_n)
        rule = {}
        for tag, tau in (("tol2", 0.02), ("tolm", tol_matched)):
            tpr, fpr = float(np.mean(rv_a > tau)), float(np.mean(rv_n > tau))
            rule[tag] = (tau, tpr, fpr, (tpr + 1 - fpr) / 2)
        # RF
        y = np.r_[np.zeros(len(nf)), np.ones(len(ak))].astype(int)
        Xo = np.array([[f[c] for c in OCPP_COLS] for f in nf + ak], float)
        iso_cols = [c for c in normal[0]["row"] if c.startswith("iso_") or c.startswith("n_iso")]
        cross_cols = ["cross_current_ratio", "cross_energy_ratio", "cross_soc_diff"]
        rows_all = [s["row"] for s in normal] + [s["row"] for s in ask]
        Xc = np.array([[r[c] for c in iso_cols] + [f[c] for c in OCPP_COLS] + [f[c] for c in cross_cols]
                       for r, f in zip(rows_all, nf + ak)], float)
        rfo, rfo_sd, imp = rf_auroc(Xo, y, True, OCPP_COLS)
        rfc, rfc_sd, _ = rf_auroc(Xc, y)
        res["rows"].append(dict(cond=cond, rep=rep, k=k,
                                offgrid_auroc=og_auc, offgrid_ci_lo=og_ci[0], offgrid_ci_hi=og_ci[1],
                                eresid_auroc=er_auc, eresid_ci_lo=er_ci[0], eresid_ci_hi=er_ci[1],
                                rf_ocpp_auroc=rfo, rf_ocpp_sd=rfo_sd, rf_ocpp_top5=imp,
                                rf_cross_auroc=rfc, rf_cross_sd=rfc_sd,
                                rv04_score_auroc=rv_auc, rv04_meanISO_score_auroc=rvm_auc,
                                rv04_tol2=rule["tol2"][0], rv04_tol2_tpr=rule["tol2"][1], rv04_tol2_fpr=rule["tol2"][2],
                                rv04_tol2_auroc=rule["tol2"][3],
                                rv04_tolm=rule["tolm"][0], rv04_tolm_tpr=rule["tolm"][1], rv04_tolm_fpr=rule["tolm"][2],
                                rv04_tolm_auroc=rule["tolm"][3]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=17)
    ap.add_argument("--only", default=None, help="comma list of conditions (debug)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    log(f"start boot={args.boot} jobs={args.jobs}")
    sessions = load_all()
    normal = [s for s in sessions if s["label"] == 0]
    # fixed ramp part b: intercept of E_at_SoC ~ a*I + b on ORIGINAL normal sessions
    nf0 = [features(s["events"], s["row"]) for s in normal]
    I0 = np.array([f["kb_I"] for f in nf0])
    E0 = np.array([f["kb_Esoc"] for f in nf0])
    a_, b = np.linalg.lstsq(np.c_[I0, np.ones_like(I0)], E0, rcond=None)[0]
    log(f"ramp fit on original normal: E_at_SoC = {a_:.4f}*I + {b:.4f}  -> fixed ramp part b={b:.4f} Wh")
    # identity check: reconstructed S-OCPP features == a4mv_features.csv
    maxdiff = 0.0
    for s in sessions:
        f = features(s["events"], s["row"])
        maxdiff = max(maxdiff, max(abs(f[c] - s["row"][c]) for c in OCPP_COLS))
    log(f"identity check reconstructed S-OCPP vs a4mv_features.csv: max abs diff = {maxdiff:.2e}")
    at = [s for s in sessions if s["label"] == 1]
    itrue = np.array([session_I(s["events"]) / s["k"] for s in at])
    log(f"I_true = reported/k integer check: max |I_true - round| = {np.abs(itrue - np.round(itrue)).max():.2e}; "
        f"ISO present mean vs I_true max abs diff = {max(abs(s['row']['iso_cur_present_max'] - i) for s, i in zip(at, itrue)):.3f}")

    conds = args.only.split(",") if args.only else list(CONDS)
    jobs = []
    for c in conds:
        reps = [0] if c in ("RAW", "N0") else list(range(NREP))
        jobs += [(c, r, args.boot, sessions, b) for r in reps]
    from multiprocessing import Pool
    results = []
    with Pool(min(args.jobs, len(jobs))) as pool:
        for r in pool.imap_unordered(run_job, jobs):
            log(f"job done: {r['cond']} rep{r['rep']} (seed {r['seed']})")
            results.append(r)
    rows = pd.DataFrame([x for r in results for x in r["rows"]]).sort_values(["cond", "rep", "k"])
    curve = pd.DataFrame([x for r in results for x in r["curve"]]).sort_values(["cond", "set", "rep", "k"])
    tr = pd.DataFrame([x for r in results for x in r["transform"]]).sort_values(["cond", "rep", "k"])
    sfx = "" if not args.only else "_" + args.only.replace(",", "_")
    rows.to_csv(os.path.join(OUT, f"leakfix_metrics_per_rep{sfx}.csv"), index=False)
    curve.to_csv(os.path.join(OUT, f"leakfix_bound_curve_per_rep{sfx}.csv"), index=False)
    tr.to_csv(os.path.join(OUT, f"leakfix_transform_stats{sfx}.csv"), index=False)
    log("done")


if __name__ == "__main__":
    main()
