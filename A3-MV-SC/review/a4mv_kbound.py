#!/usr/bin/env python3
"""A4-MV OCPP-only Bayes upper bound vs scale factor k (k = 1.00 .. 0.30).

Answers professor review items 1/2: is OCPP-only detection "impossible in
principle" or merely "buried in the width of the normal distribution", and at
which k does OCPP-only detection become possible (k* = first k with bound >=
0.80, criterion fixed before computing)?

Tracks
  D  design-analytic : the distributions a4_full_plan.py samples from
                       (current ~ U(6,25), capacity ~ U(1000,18000), no per-k
                       compensation). Reproduces table V (0.54/0.58/0.62/0.66
                       current-only, 0.566/0.628/0.685/0.736 current+capacity).
                       NOTE: `a4mv_plan.py --check-overlap` in this directory
                       still encodes the ABANDONED v4 per-k-compensated design
                       and prints ~0.50 - it is NOT the source of table V.
  E  empirical       : attack = (60 real normal sessions) x k on the scaled
                       OCPP quantities; Bayes AUROC of a Gaussian-KDE model of
                       the normal pool fitted in log space (scaling by k is a
                       shift by log k on scaled dims). 1000-rep bootstrap over
                       normal sessions -> 95% CI.
                         (a) current            : log I
                         (b) current + energy   : log I, log E_final
                         (c) all OCPP values    : log I, log E_final, log T_tx,
                             log V_mean, SoC, log(E_at_SoC)
                             (P = 400*I exactly and E/T, E/P are deterministic
                             functions of these -> redundant, dropped)
                       KDE treats values as continuous, i.e. it deliberately
                       IGNORES the integer-grid artifact (track G).
  G  integer grid    : SIL target current is integer (EvManager manifest) and
                       has zero noise, so a normal session's OCPP Current.Import
                       is always an integer while k*I usually is not. Rule
                       "flag if reported current is off-integer" -> AUROC =
                       0.5 + 0.5 * P(k*I off-grid). SIL artifact, reported
                       separately.
  V  validation      : at the 4 collected k, compare the "normal x k" bound
                       with the same statistic computed from the real attack
                       sessions (16 per k).

Usage: python3 a4mv_kbound.py [--boot 1000]   (system python3: numpy/scipy/matplotlib)
"""
import argparse
import csv
import datetime
import glob
import os
import re
import sys

import numpy as np
from scipy.stats import gaussian_kde, rankdata, ks_2samp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
add_path("A3-MV-SC/features")
from a4_gate_check import parse_ocpp_transaction_events  # noqa: E402

DATA = os.path.join(DATA_ROOT, "A3-MV-SC")
OUT = results_dir("A3-MV-SC", "kbound")
K_GRID = [round(1.00 - 0.05 * i, 2) for i in range(15)]  # 1.00 .. 0.30
K_REAL = [0.95, 0.90, 0.85, 0.80]
RF_OCPP = {0.95: 0.508, 0.90: 0.614, 0.85: 0.584, 0.80: 0.642}  # a4mv_intensity_breakdown.csv, S-OCPP RF
THRESH = 0.80


def log(msg):
    line = f"[{datetime.datetime.now():%F %T}] {msg}"
    print(line, flush=True)
    with open(os.path.join(OUT, "progress.log"), "a") as f:
        f.write(line + "\n")


def auroc(pos, neg):
    """Rank AUROC with ties counted 1/2 (P(pos>neg)+0.5P(=))."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    r = rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


# ---------------------------------------------------------------- data
def ts(s):
    return datetime.datetime.strptime(s, "%Y-%m-%dT%H:%M:%S.%fZ").timestamp()


def session_features(ocpp_log):
    ev = parse_ocpp_transaction_events(ocpp_log)
    ended = [s for et, s in ev if et == "Ended"]
    samples = ended[0] if ended else [x for _, s in ev for x in s]
    cur = [v for m, c, v, t in samples if m == "Current.Import" and v > 0.3]
    volt = [v for m, c, v, t in samples if m == "Voltage" and v > 200]
    energy = [(ts(t), v) for m, c, v, t in samples if m == "Energy.Active.Import.Register"]
    all_s = [x for _, s in ev for x in s]
    soc = [(ts(t), v) for m, c, v, t in all_s if m == "SoC"]
    power = [v for m, c, v, t in all_s if m == "Power.Active.Import" and v > 0.3]
    t0 = min(t for t, _ in energy)
    t1 = max(t for t, _ in energy)
    e_final = max(v for _, v in energy)
    soc_t, soc_v = soc[-1]
    e_at_soc = max(v for t, v in energy if t <= soc_t + 1e-3)
    return dict(I=float(np.mean(cur)), P=float(np.mean(power)), V=float(np.mean(volt)),
                E=e_final, T=t1 - t0, SoC=soc_v, Esoc=e_at_soc)


def load_sessions():
    meta = {}
    for b in ("a4mv_full_batchA", "a4mv_full_batchB"):
        for r in csv.DictReader(open(os.path.join(RESULTS_ROOT, "A3-MV-SC", "a4mv_meta.csv"))):
            meta[r["session_id"]] = r
    rows = []
    for b in ("a4mv_full_batchA", "a4mv_full_batchB"):
        for f in sorted(glob.glob(os.path.join(DATA, b, "*_ocpp.log"))):
            sid = re.sub(r"^a4full_\d+_|_ocpp\.log$", "", os.path.basename(f))
            m = meta.get(sid)
            if m is None or m["label"] == "2":
                continue
            d = session_features(f)
            d.update(session_id=sid, batch=m["batch"], label=int(m["label"]), k=float(m["scale"]))
            rows.append(d)
    return rows


# feature sets: (name, columns, scaled-by-k mask, log-transform mask)
SETS = {
    "a_current": (["I"], [1], [1]),
    "b_current_energy": (["I", "E"], [1, 1], [1, 1]),
    "c_all_ocpp": (["I", "E", "T", "V", "SoC", "Esoc"], [1, 1, 0, 0, 0, 1], [1, 1, 1, 1, 0, 1]),
}


def to_z(rows, cols, logm):
    X = np.array([[r[c] for c in cols] for r in rows], float)
    for j, lg in enumerate(logm):
        if lg:
            X[:, j] = np.log(X[:, j])
    return X


def kde_bound(Z, scaled, ks, rng, m=3000, bw=None):
    """Bayes AUROC of model f=KDE(Z) (normal) vs g(z)=f(z - log k * scaled) (attack)."""
    kde = gaussian_kde(Z.T, bw_method=bw)
    zn = kde.resample(m, seed=rng).T
    za0 = kde.resample(m, seed=rng).T
    lf_n = kde.logpdf(zn.T)
    out = []
    for k in ks:
        d = np.log(k) * np.asarray(scaled, float)
        za = za0 + d
        s_a = kde.logpdf((za - d).T) - kde.logpdf(za.T)
        s_n = kde.logpdf((zn - d).T) - lf_n
        s_a = np.nan_to_num(s_a, nan=0, posinf=700, neginf=-700)
        s_n = np.nan_to_num(s_n, nan=0, posinf=700, neginf=-700)
        out.append(auroc(s_a, s_n))
    return out


# ---------------------------------------------------------------- tracks
def track_design(ks, n=400000, seed=0):
    rng = np.random.default_rng(seed)
    res = {}
    for k in ks:
        xn, xa = rng.uniform(6, 25, n), k * rng.uniform(6, 25, n)
        cn, ca = rng.uniform(1000, 18000, n), k * rng.uniform(1000, 18000, n)

        def llr(x, lo, hi):
            fn = ((x >= lo) & (x <= hi)) / (hi - lo)
            fa = ((x >= k * lo) & (x <= k * hi)) / (k * (hi - lo))
            with np.errstate(divide="ignore"):
                return np.clip(np.log(fa) - np.log(fn), -50, 50)
        a = auroc(llr(xa, 6, 25), llr(xn, 6, 25))
        b = auroc(llr(xa, 6, 25) + llr(ca, 1000, 18000), llr(xn, 6, 25) + llr(cn, 1000, 18000))
        res[k] = (a, b)
    return res


def track_grid(I_normal, ks, tol=1e-2):
    I = np.asarray(I_normal)
    Iu = np.arange(6, 26)
    res = {}
    for k in ks:
        off_emp = np.mean(np.abs(k * I - np.round(k * I)) > tol)
        off_u = np.mean(np.abs(k * Iu - np.round(k * Iu)) > tol)
        res[k] = (0.5 + 0.5 * off_emp, 0.5 + 0.5 * off_u)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    log(f"start: boot={args.boot}, k grid={K_GRID}")

    rows = load_sessions()
    normal = [r for r in rows if r["label"] == 0]
    attack = [r for r in rows if r["label"] == 1]
    log(f"sessions: normal={len(normal)} attack(A4-MV)={len(attack)}")
    pr = np.array([r["P"] / r["I"] for r in rows])
    log(f"redundancy check P/I: min={pr.min():.4f} max={pr.max():.4f} (constant 400 -> P dropped)")

    # sanity: real attack reported values / k should reproduce the normal pool's integer grid
    for k in K_REAL:
        a = [r for r in attack if abs(r["k"] - k) < 1e-6]
        off = np.mean([abs(r["I"] - round(r["I"])) > 1e-2 for r in a])
        back = np.mean([abs(r["I"] / k - round(r["I"] / k)) < 1e-2 for r in a])
        log(f"k={k}: real attack off-integer current {off:.3f}, I_rep/k integer {back:.3f}")
    log(f"normal off-integer current: {np.mean([abs(r['I'] - round(r['I'])) > 1e-2 for r in normal]):.3f}")

    # --- D
    D = track_design(K_GRID)
    for k in K_REAL:
        log(f"[D] k={k}: current={D[k][0]:.3f} current+capacity={D[k][1]:.3f}")

    # --- G
    G = track_grid([r["I"] for r in normal], K_GRID)

    # --- E point estimates + bootstrap
    rng = np.random.default_rng(12345)
    E_pt, E_ci = {}, {}
    for name, (cols, scaled, logm) in SETS.items():
        Z = to_z(normal, cols, logm)
        E_pt[name] = kde_bound(Z, scaled, K_GRID, np.random.default_rng(1), m=20000)
        boots = np.empty((args.boot, len(K_GRID)))
        for bi in range(args.boot):
            idx = rng.integers(0, len(Z), len(Z))
            Zb = Z[idx]
            # a bootstrap resample of an integer-valued feature can be rank-deficient; jitter-free fallback
            try:
                boots[bi] = kde_bound(Zb, scaled, K_GRID, rng, m=2000)
            except np.linalg.LinAlgError:
                boots[bi] = np.nan
        E_ci[name] = (np.nanpercentile(boots, 2.5, axis=0), np.nanpercentile(boots, 97.5, axis=0))
        log(f"[E] {name}: done ({np.isnan(boots[:, 0]).sum()} singular boots dropped)")

    # bandwidth sensitivity (point estimate only)
    bw_sens = {}
    for name, (cols, scaled, logm) in SETS.items():
        Z = to_z(normal, cols, logm)
        n, d = Z.shape
        scott = n ** (-1.0 / (d + 4))
        bw_sens[name] = {f: kde_bound(Z, scaled, K_GRID, np.random.default_rng(2), m=20000, bw=scott * f)
                         for f in (0.5, 2.0)}

    # --- V validation at the 4 collected k
    val = []
    for k in K_REAL:
        a = [r for r in attack if abs(r["k"] - k) < 1e-6]
        In = np.array([r["I"] for r in normal])
        En = np.array([r["E"] for r in normal])
        Ia = np.array([r["I"] for r in a])
        Ea = np.array([r["E"] for r in a])
        # (a) current-only: raw value is monotone in the LR -> rank AUROC (normal side high)
        real_a = auroc(-Ia, -In)
        syn_a = auroc(-In * k, -In)
        # bootstrap CI of the real-attack statistic (resample both classes)
        rb = np.random.default_rng(7)
        bs = [auroc(-rb.choice(Ia, len(Ia)), -rb.choice(In, len(In))) for _ in range(args.boot)]
        # "normal x k" assumption test: real attack / k vs normal
        ks_I = ks_2samp(Ia / k, In).pvalue
        ks_E = ks_2samp(Ea / k, En).pvalue
        # (b)/(c) with the real attack pool. Statistic = Bayes AUROC of KDE(attack pool)
        # vs KDE(normal). A 16-session KDE is biased vs a 60-session one, so the real
        # value is compared with an n-matched null: 16 random NORMAL sessions x k.
        vb = {}
        for name in ("b_current_energy", "c_all_ocpp"):
            cols, scaled, logm = SETS[name]
            d = np.log(k) * np.asarray(scaled, float)
            Zn = to_z(normal, cols, logm)
            kn = gaussian_kde(Zn.T)

            def stat(Zpool, seed):
                ka = gaussian_kde(Zpool.T)
                g = np.random.default_rng(seed)
                zn, za = kn.resample(4000, seed=g).T, ka.resample(4000, seed=g).T
                s = lambda z: ka.logpdf(z.T) - kn.logpdf(z.T)  # noqa: E731
                return auroc(s(za), s(zn))
            real = stat(to_z(a, cols, logm), 3)
            nr = np.random.default_rng(11)
            null = []
            for _ in range(200):
                idx = nr.choice(len(Zn), len(a), replace=False)
                try:
                    null.append(stat(Zn[idx] + d, int(nr.integers(1 << 30))))
                except np.linalg.LinAlgError:
                    pass
            null = np.array(null)
            vb[name] = (real, null.mean(), np.percentile(null, 2.5), np.percentile(null, 97.5),
                        np.mean(null >= real))
        # (c) mechanism, rule on real sessions: energy at the SoC sample per amp, Esoc/I,
        # falls with TRUE current (non-proportional ramp energy). Fit Esoc ~ I on normal
        # (leave-one-out residual for normal); attack residual is shifted negative.
        In_, Es_ = np.array([r["I"] for r in normal]), np.array([r["Esoc"] for r in normal])
        A_ = np.c_[In_, np.ones_like(In_)]
        loo = np.array([Es_[i] - A_[i] @ np.linalg.lstsq(np.delete(A_, i, 0), np.delete(Es_, i), rcond=None)[0]
                        for i in range(len(In_))])
        c_ = np.linalg.lstsq(A_, Es_, rcond=None)[0]
        ra = np.array([r["Esoc"] - (c_[0] * r["I"] + c_[1]) for r in a])
        rule_c = auroc(-ra, -loo)
        # same rule on synthetic normal x k (leave-one-out fit, attack = held-out normal x k)
        syn_r = np.array([k * Es_[i] - np.array([k * In_[i], 1.0]) @
                          np.linalg.lstsq(np.delete(A_, i, 0), np.delete(Es_, i), rcond=None)[0]
                          for i in range(len(In_))])
        rule_c_syn = auroc(-syn_r, -loo)
        val.append(dict(k=k, n_attack=len(a),
                        a_synthetic_normal_x_k=round(syn_a, 4), a_kde_bound=round(E_pt["a_current"][K_GRID.index(k)], 4),
                        a_real_attack=round(real_a, 4),
                        a_real_ci_lo=round(np.percentile(bs, 2.5), 4), a_real_ci_hi=round(np.percentile(bs, 97.5), 4),
                        b_kde_bound=round(E_pt["b_current_energy"][K_GRID.index(k)], 4),
                        b_real_attack_kde=round(vb["b_current_energy"][0], 4),
                        b_null16_mean=round(vb["b_current_energy"][1], 4),
                        b_null16_lo=round(vb["b_current_energy"][2], 4), b_null16_hi=round(vb["b_current_energy"][3], 4),
                        b_null_p=round(vb["b_current_energy"][4], 3),
                        c_kde_bound=round(E_pt["c_all_ocpp"][K_GRID.index(k)], 4),
                        c_real_attack_kde=round(vb["c_all_ocpp"][0], 4),
                        c_null16_mean=round(vb["c_all_ocpp"][1], 4),
                        c_null16_lo=round(vb["c_all_ocpp"][2], 4), c_null16_hi=round(vb["c_all_ocpp"][3], 4),
                        c_null_p=round(vb["c_all_ocpp"][4], 3),
                        c_rule_esoc_per_amp_real=round(rule_c, 4), c_rule_esoc_per_amp_synthetic=round(rule_c_syn, 4),
                        grid_rule_real=round(0.5 + 0.5 * np.mean([abs(r["I"] - round(r["I"])) > 1e-2 for r in a]), 4),
                        grid_rule_synthetic=round(G[k][0], 4),
                        ks_p_current=round(ks_I, 4), ks_p_energy=round(ks_E, 4),
                        design_a=round(D[k][0], 4), design_b=round(D[k][1], 4),
                        rf_ocpp_measured=RF_OCPP[k]))
        log(f"[V] {val[-1]}")

    # --- write table
    tab = []
    for i, k in enumerate(K_GRID):
        row = dict(k=k, design_a_current=round(D[k][0], 4), design_b_current_capacity=round(D[k][1], 4))
        for name in SETS:
            row[f"emp_{name}"] = round(E_pt[name][i], 4)
            row[f"emp_{name}_ci_lo"] = round(float(E_ci[name][0][i]), 4)
            row[f"emp_{name}_ci_hi"] = round(float(E_ci[name][1][i]), 4)
            row[f"emp_{name}_bw0.5"] = round(bw_sens[name][0.5][i], 4)
            row[f"emp_{name}_bw2.0"] = round(bw_sens[name][2.0][i], 4)
        row["grid_rule_empirical_I"] = round(G[k][0], 4)
        row["grid_rule_uniform_int_6_25"] = round(G[k][1], 4)
        tab.append(row)
    with open(os.path.join(OUT, "a4mv_kbound_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tab[0].keys()))
        w.writeheader()
        w.writerows(tab)
    with open(os.path.join(OUT, "a4mv_kbound_validation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(val[0].keys()))
        w.writeheader()
        w.writerows(val)

    # --- k*
    def kstar(vals):
        for k, v in zip(K_GRID, vals):
            if v >= THRESH:
                return k
        return None
    ks_lines = []
    for label, vals in [("design (a) current", [D[k][0] for k in K_GRID]),
                        ("design (b) current+capacity", [D[k][1] for k in K_GRID])] + \
            [(f"empirical {n} point", E_pt[n]) for n in SETS] + \
            [(f"empirical {n} CI-lower", E_ci[n][0]) for n in SETS] + \
            [("integer-grid rule (empirical I)", [G[k][0] for k in K_GRID])]:
        ks_lines.append(f"k* ({label}) = {kstar(vals)}")
        log(ks_lines[-1])
    with open(os.path.join(OUT, "a4mv_kstar.txt"), "w") as f:
        f.write(f"criterion: first k (1.00 -> 0.30, step 0.05) with bound AUROC >= {THRESH}\n")
        f.write("\n".join(ks_lines) + "\n")

    # --- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    colors = {"a_current": "#1f77b4", "b_current_energy": "#2ca02c", "c_all_ocpp": "#9467bd"}
    labels = {"a_current": "(a) current", "b_current_energy": "(b) current + energy",
              "c_all_ocpp": "(c) all OCPP values"}
    for n in SETS:
        ax.plot(K_GRID, E_pt[n], "-o", ms=3, color=colors[n], label=f"{labels[n]} — normal×k, KDE")
        ax.fill_between(K_GRID, E_ci[n][0], E_ci[n][1], color=colors[n], alpha=0.15)
    ax.plot(K_GRID, [D[k][0] for k in K_GRID], "--", color=colors["a_current"], lw=1, label="design U(6,25): current")
    ax.plot(K_GRID, [D[k][1] for k in K_GRID], "--", color=colors["b_current_energy"], lw=1,
            label="design: current + capacity")
    ax.plot(K_GRID, [G[k][0] for k in K_GRID], ":", color="#d62728", lw=1.5, label="integer-grid rule (SIL artifact)")
    ax.scatter(K_REAL, [RF_OCPP[k] for k in K_REAL], marker="s", s=40, color="black", zorder=5,
               label="measured S-OCPP RF AUROC")
    ax.axhline(1.0, color="gray", lw=1.5, label="measured S-CROSS (≈1.00)")
    ax.axhline(THRESH, color="gray", lw=0.8, ls="-.")
    ax.set_xlim(1.01, 0.29)
    ax.set_ylim(0.45, 1.03)
    ax.set_xlabel("scale factor k (reported = k × true)")
    ax.set_ylabel("AUROC")
    ax.set_title("A4-MV: OCPP-only Bayes upper bound vs k")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"a4mv_kbound_curve.{ext}"), dpi=200)
    log("done")


if __name__ == "__main__":
    main()
