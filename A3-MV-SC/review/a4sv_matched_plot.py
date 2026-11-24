#!/usr/bin/env python3
"""Distribution overlay for request 3 (system python3: numpy/matplotlib, csv only).
Usage: /usr/bin/python3 a4sv_matched_plot.py"""
import csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys  # noqa: E401
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
OUT = results_dir("A3-MV-SC", "sc_matched")
rows = list(csv.DictReader(open(os.path.join(OUT, "per_session_soc.csv"))))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
bins = np.arange(12, 58, 3)
for ax, basis in zip(axes, ("full", "matched")):
    rs = [r for r in rows if basis == "full" or r["matched"] == "True"]
    nrm = [float(r["ocpp_soc_last"]) for r in rs if r["group"] == "normal"]
    a_true = [float(r["true_initial_soc"]) for r in rs if r["group"] == "attack"]
    a_rep = [float(r["ocpp_soc_last"]) for r in rs if r["group"] == "attack"]
    ax.hist(nrm, bins=bins, density=True, alpha=0.35, color="#1f77b4", label=f"normal SoC (reported = true), n={len(nrm)}")
    ax.hist(a_true, bins=bins, density=True, histtype="step", lw=2, color="#d62728", label=f"attack TRUE initial SoC (ISO), n={len(a_true)}")
    ax.hist(a_rep, bins=bins, density=True, histtype="step", lw=2, ls="--", color="#ff7f0e", label="attack REPORTED SoC (OCPP)")
    for v, c in ((np.mean(nrm), "#1f77b4"), (np.mean(a_true), "#d62728"), (np.mean(a_rep), "#ff7f0e")):
        ax.axvline(v, color=c, lw=1)
    ax.set_title(f"{basis}: normal {np.mean(nrm):.1f}±{np.std(nrm, ddof=1):.1f} | attack true {np.mean(a_true):.1f} -> reported {np.mean(a_rep):.1f}")
    ax.set_xlabel("SoC (%)  [OCPP sample == ISO initial SoC in all 84 sessions]")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("density")
axes[0].legend(fontsize=8, loc="upper left")
fig.suptitle("A4-SV (paper A3-SC): SoC distributions, full vs initial-SoC-matched (1:2)")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"a4sv_soc_distributions.{ext}"), dpi=170)
print("ok")
