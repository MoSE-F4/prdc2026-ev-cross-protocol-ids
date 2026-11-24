#!/usr/bin/env python3
"""Aggregate a4mv_leakfix.py per-rep outputs, apply the pre-registered criteria
(results/leakfix/preregistration.md section 4 + amendment 1), draw per-condition
bound-vs-k curves. System python3 (numpy/matplotlib, csv only - no pandas).

Usage: /usr/bin/python3 a4mv_leakfix_summarize.py
"""
import csv
import os
from collections import defaultdict

import numpy as np

import sys  # noqa: E401
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = results_dir("A3-MV-SC", "leakfix")
K_REAL = [0.95, 0.90, 0.85, 0.80]
K_CURVE = [0.95, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50, 0.30]
CONDS = ["RAW", "N0", "N0.5", "N1", "N2"]


def read(name):
    return list(csv.DictReader(open(os.path.join(OUT, name))))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return x


def agg(vals):
    a = np.array(vals, float)
    return float(np.nanmean(a)), float(np.nanstd(a)) if len(a) > 1 else 0.0, float(np.nanmax(a)), float(np.nanmin(a))


def main():
    metrics = [{k: fnum(v) for k, v in r.items()} for r in read("leakfix_metrics_per_rep.csv")]
    curve = [{k: fnum(v) for k, v in r.items()} for r in read("leakfix_bound_curve_per_rep.csv")]
    trans = [{k: fnum(v) for k, v in r.items()} for r in read("leakfix_transform_stats.csv")]

    # ---- curve aggregate
    cg = defaultdict(list)
    for r in curve:
        cg[(r["cond"], r["set"], r["k"])].append(r)
    curve_rows = []
    C = {}
    for (cond, st, k), rs in sorted(cg.items()):
        b = agg([r["bound"] for r in rs])
        lo = agg([r["ci_lo"] for r in rs])
        hi = agg([r["ci_hi"] for r in rs])
        C[(cond, st, k)] = dict(bound=b[0], bound_sd=b[1], ci_lo=lo[0], ci_lo_max=lo[2], ci_hi=hi[0], n_rep=len(rs))
        curve_rows.append(dict(cond=cond, set=st, k=k, n_rep=len(rs), bound_mean=round(b[0], 4), bound_sd=round(b[1], 4),
                               ci_lo_mean=round(lo[0], 4), ci_lo_max_over_reps=round(lo[2], 4),
                               ci_hi_mean=round(hi[0], 4)))
    write("leakfix_bound_curve_summary.csv", curve_rows)

    # ---- metrics aggregate
    mg = defaultdict(list)
    for r in metrics:
        mg[(r["cond"], r["k"])].append(r)
    num_cols = [c for c in metrics[0] if c not in ("cond", "rep", "k", "rf_ocpp_top5")]
    M = {}
    mrows = []
    for (cond, k), rs in sorted(mg.items()):
        row = dict(cond=cond, k=k, n_rep=len(rs))
        for c in num_cols:
            m, sd, _, _ = agg([r[c] for r in rs])
            row[c + "_mean"] = round(m, 4)
            row[c + "_sd"] = round(sd, 4)
        row["rf_ocpp_top5_rep0"] = rs[0]["rf_ocpp_top5"]
        M[(cond, k)] = row
        mrows.append(row)
    write("leakfix_metrics_summary.csv", mrows)

    tg = defaultdict(list)
    for r in trans:
        tg[(r["cond"], r["k"])].append(r)
    trows = []
    for (cond, k), rs in sorted(tg.items()):
        row = dict(cond=cond, k=k)
        for c in [c for c in rs[0] if c not in ("cond", "rep", "k")]:
            row[c] = round(agg([r[c] for r in rs])[0], 4)
        trows.append(row)
    write("leakfix_transform_summary.csv", trows)

    # ---- verdicts (pre-registered)
    vrows = []
    for cond in ["N0", "N0.5", "N1", "N2"]:
        fails = []
        per_k = []
        for k in K_REAL:
            c = C[(cond, "c", k)]
            m = M[(cond, k)]
            i_ok = c["ci_lo"] < 0.80
            ii_ok = m["rf_ocpp_auroc_mean"] <= c["ci_hi"]
            iii_og = m["offgrid_ci_lo_mean"] <= 0.5 <= m["offgrid_ci_hi_mean"]
            iii_er = m["eresid_ci_lo_mean"] <= 0.5 <= m["eresid_ci_hi_mean"]
            iv_ok = max(m["rv04_score_auroc_mean"], m["rf_cross_auroc_mean"]) >= 0.95
            per_k.append(dict(cond=cond, k=k,
                              i_c_ci_lo=round(c["ci_lo"], 3), i_c_ci_lo_max=round(c["ci_lo_max"], 3), i_pass=i_ok,
                              ii_rf_ocpp=round(m["rf_ocpp_auroc_mean"], 3), ii_c_ci_hi=round(c["ci_hi"], 3), ii_pass=ii_ok,
                              iii_offgrid=f'{m["offgrid_auroc_mean"]:.3f} [{m["offgrid_ci_lo_mean"]:.3f},{m["offgrid_ci_hi_mean"]:.3f}]',
                              iii_eresid=f'{m["eresid_auroc_mean"]:.3f} [{m["eresid_ci_lo_mean"]:.3f},{m["eresid_ci_hi_mean"]:.3f}]',
                              iii_pass=iii_og and iii_er,
                              iv_rv04=round(m["rv04_score_auroc_mean"], 3), iv_rf_cross=round(m["rf_cross_auroc_mean"], 3),
                              iv_pass=iv_ok,
                              rf_ocpp_top5=m["rf_ocpp_top5_rep0"]))
            for tag, ok in (("i", i_ok), ("ii", ii_ok), ("iii-offgrid", iii_og), ("iii-eresid", iii_er), ("iv", iv_ok)):
                if not ok:
                    fails.append(f"{tag}@k={k}")
        verdict = "claim kept" if not fails else "claim scope narrowed"
        vrows.append(dict(cond=cond, verdict=verdict, failed=" ".join(fails) if fails else "-"))
        write(f"leakfix_verdict_detail_{cond}.csv", per_k)
    write("leakfix_verdict.csv", vrows)

    # ---- k*
    krows = []
    for cond in CONDS:
        for st in ("a", "c"):
            pt = next((k for k in K_CURVE if C[(cond, st, k)]["bound"] >= 0.80), None)
            lo = next((k for k in K_CURVE if C[(cond, st, k)]["ci_lo"] >= 0.80), None)
            krows.append(dict(cond=cond, set=st, kstar_point=pt, kstar_ci_lower=lo))
    write("leakfix_kstar.csv", krows)

    # ---- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.6), sharey=True)
    for ax, cond in zip(axes, CONDS):
        for st, col, lab in (("a", "#1f77b4", "(a) current"), ("c", "#9467bd", "(c) all OCPP")):
            y = [C[(cond, st, k)]["bound"] for k in K_CURVE]
            lo = [C[(cond, st, k)]["ci_lo"] for k in K_CURVE]
            hi = [C[(cond, st, k)]["ci_hi"] for k in K_CURVE]
            ax.plot(K_CURVE, y, "-o", ms=3, color=col, label=f"{lab} bound")
            ax.fill_between(K_CURVE, lo, hi, color=col, alpha=0.15)
        ax.scatter(K_REAL, [M[(cond, k)]["rf_ocpp_auroc_mean"] for k in K_REAL], marker="s", color="black", zorder=5,
                   label="S-OCPP RF (real attack)")
        ax.scatter(K_REAL, [M[(cond, k)]["offgrid_auroc_mean"] for k in K_REAL], marker="x", color="#d62728", zorder=5,
                   label="off-integer rule")
        ax.scatter(K_REAL, [M[(cond, k)]["eresid_auroc_mean"] for k in K_REAL], marker="^", color="#ff7f0e", zorder=5,
                   label="energy-residual rule")
        ax.plot(K_REAL, [max(M[(cond, k)]["rv04_score_auroc_mean"], M[(cond, k)]["rf_cross_auroc_mean"]) for k in K_REAL],
                "-", color="gray", lw=2, label="cross (max RV04, RF)")
        ax.axhline(0.80, color="gray", lw=0.8, ls="-.")
        ax.set_xlim(0.97, 0.28)
        ax.set_ylim(0.3, 1.03)
        ax.set_title({"RAW": "RAW (original, leaks)", "N0": "N0 (fix, no noise)"}.get(cond, f"{cond} (fix + noise)"))
        ax.set_xlabel("k")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("AUROC")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("A4-MV OCPP-only bound vs k after leak removal (5-rep mean for noise conditions)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"leakfix_bound_curves.{ext}"), dpi=160)
    print("summary written")


def write(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
