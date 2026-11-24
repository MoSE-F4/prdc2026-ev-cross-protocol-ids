#!/usr/bin/env python3
"""RV04/RV06 rule false positives on benign sessions + RV04 rule F1 per k +
S-CROSS RF importance under noise (request 8 from 03-evids-53).

Reuses a4mv_leakfix (load_all/transform/features, same N0/N2 recipe, same seeds:
N2 rep r -> seed 3000+r) and the standard RF recipe. No new collection.

Rule definitions (session level, one verdict per session):
  RV04: |ISO steady-state present current (session max) - OCPP mean Current.Import|
        / OCPP mean  >  tau        (tau = 0.02 paper, 0.06 noise-matched for 2%)
  RV06: |ISO SoC at the OCPP SoC sample time - OCPP reported SoC| / OCPP SoC > 0.03
        (cross_soc_diff is exactly that numerator; SoC is never noised - noise is
        applied to current/energy/power only, per the leakfix pre-registration)
Usage: python A3-MV-SC/review/a4mv_rule_fpr.py
"""
import csv, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
A4 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
add_path("A3-MV-SC/review")
import a4mv_leakfix as L
from sklearn.ensemble import RandomForestClassifier

OUT = results_dir("A3-MV-SC", "rule_fpr_check")
B = 2.4558
K_REAL = [0.95, 0.90, 0.85, 0.80]
sessions = L.load_all()
normal = [s for s in sessions if s["label"] == 0]
attack = [s for s in sessions if s["label"] == 1]
iso_cols = [c for c in normal[0]["row"] if c.startswith("iso_") or c.startswith("n_iso")]
cross_cols = ["cross_current_ratio", "cross_energy_ratio", "cross_soc_diff"]


def build(cond):
    """cond: 'N0' (sigma 0, 1 rep) or 'N2' (sigma .02, 5 reps). Returns list of (nf, af) per rep."""
    sigma, reps = (0.0, [0]) if cond == "N0" else (0.02, list(range(5)))
    out = []
    for r in reps:
        rng = np.random.default_rng(0 if cond == "N0" else 3000 + r)
        nf = [L.features(L.transform(s["events"], L.session_I(s["events"]), 1.0, 1.0, "fix", sigma, B, rng), s["row"]) for s in normal]
        af = []
        for s in attack:
            f = L.features(L.transform(s["events"], L.session_I(s["events"]), s["k"], s["k"], "fix", sigma, B, rng), s["row"])
            f["k"] = s["k"]
            af.append(f)
        out.append((nf, af))
    return out


def rv04(f, row):
    return abs(row["iso_cur_present_max"] - f["kb_I"]) / f["kb_I"]


def rv06(f, row):
    # |ISO SoC - OCPP SoC| / OCPP SoC ; cross_soc_diff = OCPP - ISO (time-matched)
    return abs(row["cross_soc_diff"]) / f["kb_SoC"] if f["kb_SoC"] else 0.0


rows, imp_rows = [], []
for cond in ("N0", "N2"):
    reps = build(cond)
    for tau in (0.02, 0.06):
        fprs, rv06_fprs = [], []
        per_k = {k: {"tp": [], "f1": []} for k in K_REAL}
        for nf, af in reps:
            rn = np.array([rv04(f, s["row"]) for f, s in zip(nf, normal)])
            fprs.append(float(np.mean(rn > tau)))
            rv06_fprs.append(float(np.mean([rv06(f, s["row"]) > 0.03 for f, s in zip(nf, normal)])))
            for k in K_REAL:
                ak = [(f, s) for f, s in zip(af, attack) if abs(f["k"] - k) < 1e-9]
                ra = np.array([rv04(f, s["row"]) for f, s in ak])
                tp, fp, fn = float(np.sum(ra > tau)), float(np.sum(rn > tau)), float(np.sum(ra <= tau))
                prec = tp / (tp + fp) if tp + fp else 0.0
                rec = tp / (tp + fn) if tp + fn else 0.0
                per_k[k]["tp"].append(rec)
                per_k[k]["f1"].append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
        for k in K_REAL:
            rows.append(dict(cond=cond, tau=tau, k=k, n_reps=len(reps),
                             rv04_fpr_normal=round(float(np.mean(fprs)), 4),
                             rv04_fp_sessions=round(float(np.mean(fprs)) * len(normal), 2),
                             rv04_recall=round(float(np.mean(per_k[k]["tp"])), 4),
                             rv04_f1=round(float(np.mean(per_k[k]["f1"])), 4),
                             rv06_fpr_normal=round(float(np.mean(rv06_fprs)), 4)))
            print(rows[-1], flush=True)
    # S-CROSS RF importance (fit on full data, k pooled and per k=0.95)
    nf, af = reps[0]
    for tag, sel in (("pooled", af), ("k=0.95", [f for f in af if abs(f["k"] - 0.95) < 1e-9])):
        ak_s = [s for f, s in zip(af, attack) if f in sel]
        X = np.array([[s["row"][c] for c in iso_cols] + [f[c] for c in L.OCPP_COLS] + [f[c] for c in cross_cols]
                      for f, s in list(zip(nf, normal)) + list(zip(sel, ak_s))], float)
        y = np.r_[np.zeros(len(nf)), np.ones(len(sel))].astype(int)
        cols = iso_cols + L.OCPP_COLS + cross_cols
        clf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=0, n_jobs=1).fit(X, y)
        top = np.argsort(clf.feature_importances_)[::-1][:5]
        imp_rows.append(dict(cond=cond, subset=tag, n_attack=len(sel),
                             top5="; ".join(f"{cols[i]}={clf.feature_importances_[i]:.3f}" for i in top)))
        print(imp_rows[-1], flush=True)

for name, r in (("rv04_rv06_rule_fpr.csv", rows), ("cross_rf_importance.csv", imp_rows)):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(r[0])); w.writeheader(); w.writerows(r)
print("wrote", OUT)
