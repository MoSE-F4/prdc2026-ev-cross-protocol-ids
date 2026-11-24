#!/usr/bin/env python3
"""Diagnostic (added after results, NOT a pre-registered criterion): estimator null
calibration. For each condition, attack pool = the same 60 normal sessions with
k=1.0 (no attack) but an INDEPENDENT noise draw. A calibrated bound estimator must
give ~0.50; anything above is plug-in/overfitting bias of the KDE-vs-KDE estimate.
Also: off-integer rule on normal-vs-normal(independent noise) and the fraction of
noisy normal current samples that land exactly on an integer, by current level.
Usage: python a4mv_leakfix_nullcheck.py
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a4mv_leakfix as L

sessions = L.load_all()
normal = [s for s in sessions if s["label"] == 0]
b = 2.4558
rows = []
for cond, sigma in [("N0", 0.0), ("N0.5", 0.005), ("N1", 0.01), ("N2", 0.02)]:
    for rep in range(5 if sigma else 1):
        rng = np.random.default_rng(90000 + 100 * int(sigma * 1000) + rep)
        A = [L.features(L.transform(s["events"], L.session_I(s["events"]), 1.0, 1.0, "fix", sigma, b, rng), s["row"]) for s in normal]
        B = [L.features(L.transform(s["events"], L.session_I(s["events"]), 1.0, 1.0, "fix", sigma, b, rng), s["row"]) for s in normal]
        out = dict(cond=cond, rep=rep)
        for st, (cols, logm) in L.KB.items():
            out[f"null_bound_{st}"] = L.kde_auroc(L.zmat(A, cols, logm), L.zmat(B, cols, logm), np.random.default_rng(rep), m=20000)
        og = lambda f: float(np.mean([abs(v - round(v)) > 0.005 for v in f["cur_samples"]]))
        out["null_offgrid"] = L.auroc([og(f) for f in B], [og(f) for f in A])
        lo = [og(f) for f, s in zip(A, normal) if L.session_I(s["events"]) <= 12]
        hi = [og(f) for f, s in zip(A, normal) if L.session_I(s["events"]) > 18]
        out["normal_offgrid_frac_I<=12"] = float(np.mean(lo))
        out["normal_offgrid_frac_I>18"] = float(np.mean(hi))
        rows.append(out)
import csv
p = os.path.join(L.OUT, "leakfix_nullcheck.csv")
with open(p, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for c in ["N0", "N0.5", "N1", "N2"]:
    rs = [r for r in rows if r["cond"] == c]
    print(c, {k: round(float(np.mean([r[k] for r in rs])), 3) for k in rs[0] if k not in ("cond", "rep")})
