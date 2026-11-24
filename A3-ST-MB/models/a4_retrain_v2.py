#!/usr/bin/env python3
"""A4 (OCPP command injection) re-train/re-evaluate under the new cross-attack
model standard (2026-09-08), reusing features.csv/meta.csv (197 sessions x 69
features: v0=90, v2=75 normal + a4_20260811=20 + a4_20260820=12 attack = 32
total, RT07=16/RT05=16) produced by feature_extract.py - no re-collection.

2026-09-08 update: feature_extract.py's assemble_a4() was hardcoded to a
single log file (attack_A4_20260811_2250.log), silently excluding a real,
already-collected 2026-08-20 batch of 12 more attack sessions (same device=
ev0/docker environment, confirmed via the runtime "device":"ev0" echo baked
into that log itself - not a different/VM environment). Fixed to glob all
attack_A4_*.log files (same multi-file pattern assemble_v0() already used),
features re-extracted -> 20+12=32 attack sessions total. This ALSO turns the
attack side into two genuine, date-separated batches, making a real
attack-side Leave-One-Batch-Out possible for the first time (see confound
section below) - previously impossible with only one attack batch.

Standard change vs the original train_baseline.py (RF+SVM):
  models:   LogisticRegression + RandomForest + XGBoost (same trio as A1/A2/A3)
  cv:       StratifiedKFold(5) x seed(0,1,2), same as A1/A4's own prior convention
  metrics:  precision/recall/f1/auroc, mean+-std per fold
  threads:  n_jobs=1 everywhere + OMP/OPENBLAS/MKL_NUM_THREADS=1 (48-core
            n_jobs=-1 thread-storm regression already hit and fixed for A1 -
            same fix applied here from the start)

Scopes (feature-column split, same convention as A1's iso/ocpp/combined
3-way split - narrow scopes are a SUBSET of the combined 69, cross/physical-
channel features appear only in the combined scope):
  S-ISO   : iso15118/EV-side internal-bus-derived columns only (PRESENT_TOPIC/
            EVINFO_TOPIC/SEV_TOPIC/V2G_TOPIC in feature_extract.py) - 21 cols
  S-OCPP  : OCPP CSMS-frame-derived columns only (incl. rt05_*/rt07_*/rt09_*,
            which ARE OCPP-only signals by construction) - 17 cols
  S-CROSS : full 69 (ISO + OCPP + powermeter-ground-truth + cross-correlation/
            ratio/delay features) - this is the ORIGINAL, unmodified feature.csv

A4's central claim under test: OCPP alone (S-OCPP) should detect RT05/RT07
about as well as the full cross-protocol set (S-CROSS), since both attacks
are pure OCPP-side forgeries - unlike A1 (ISO-side tampering), cross-protocol
fusion should NOT be load-bearing here.

Confound: now TWO checks are run:
  1. Normal-batch confound (unchanged from the 185-session run): Cohen's d
     between v0 and v2 (both label=0) on all 69 features, plus a re-run of
     the S-CROSS model on the batch-free ("small_only", |d|<0.2) subset.
  2. Attack-side Leave-One-Batch-Out (NEW, now possible with 2 attack
     batches): hold out a4_20260811 (n=20) or a4_20260820 (n=12) entirely,
     train on (the OTHER attack batch + all 165 normal sessions), report
     recall on the held-out batch only - same "Recall-only LOBO" convention
     A1 used for its own batch1/batch2 split. A high recall here means the
     model generalizes to attack sessions from a genuinely different
     collection date, not just memorizing one batch's fingerprint.

Rule-based comparison: reuses the original rule script (a4_rule_detect.py, not included; logic inlined below)'s sessionize()/detect()
(RT05 gap>30s / RT07 Ended-contradicted-by-later-activity) logic, but as an
INLINE COPY (not an import) run entirely on HOST paths ($PRDC_DATA/*/*.log) -
this session is explicitly avoiding any docker/EVerest-container interaction
(a separate A1 overnight collection is using that same container), and
the original rule script's own module hardcodes a container-only path
(/root/data/inject_labels.csv) at import time, which would either fail on
the host or require touching the container. Applied to ALL attack_A4_*.log
files (both batches) + v0 round files + v2's shared CSMS log, joined to
meta.csv's orig_txid/label (NOT inject_labels.csv directly - same reasoning
as before: joining by txid against the exact 197-session set actually in
meta.csv is more robust than trusting the label file's own row count).
RT-union verdict = RT05 OR RT07 (either rule fires -> flagged).

Usage: python3 a4_retrain_v2.py
"""
import glob
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
HERE = os.path.dirname(os.path.abspath(__file__))
# features.csv/meta.csv now ship committed in this worktree's own baseline/
# (185 sessions x 69 features - small enough to track directly, no need to
# regenerate from raw logs just to train).
FEATURES = os.path.join(RESULTS_ROOT, "A3-ST-MB", "features.csv")
META = os.path.join(RESULTS_ROOT, "A3-ST-MB", "meta.csv")
RESULTS_DIR = results_dir("A3-ST-MB", "a4_v2_20260908")
os.makedirs(RESULTS_DIR, exist_ok=True)

SEEDS = (0, 1, 2)
K = 5

# ----------------------------------------------------------------------------
# column scoping (see module docstring for the exact reasoning per bucket)
CROSS_EXPLICIT = {
    "iso_to_ocpp_charge_delay", "rv04_iso_ocpp_ratio_med", "rv04_iso_ocpp_ratio_std",
    "corr_isoI_pmI", "corr_isoV_pmV", "corr_ocppI_pmI",
}


def classify_col(c):
    if c in CROSS_EXPLICIT:
        return "CROSS"
    if c.startswith("iso_") or c.startswith("soc_") or c in (
            "n_iso", "n_soc", "n_sev", "n_sev_types", "n_v2g", "n_v2g_types"):
        return "ISO"
    if c.startswith("ocpp_") or c.startswith("rt05_") or c.startswith("rt07_") \
            or c.startswith("rt09_") or c in ("n_ocpp_events", "n_ocpp_metervalues"):
        return "OCPP"
    return "CROSS"  # pm_*, n_pm, seq_len_total - physical/aggregate, cross-scope only


def load():
    X = pd.read_csv(FEATURES)
    m = pd.read_csv(META)
    assert list(X["session_id"]) == list(m["session_id"]), "feature/meta row misalignment"
    feat_cols = [c for c in X.columns if c != "session_id"]
    assert len(feat_cols) == 69, f"expected 69 features, got {len(feat_cols)}"
    scope_of = {c: classify_col(c) for c in feat_cols}
    iso_cols = [c for c in feat_cols if scope_of[c] == "ISO"]
    ocpp_cols = [c for c in feat_cols if scope_of[c] == "OCPP"]
    assert len(iso_cols) == 21 and len(ocpp_cols) == 17, (len(iso_cols), len(ocpp_cols))
    y = m["label"].to_numpy(dtype=int)
    Xv = X[feat_cols].apply(lambda s: s.fillna(s.median())).to_numpy(dtype=float)
    return X, m, y, feat_cols, iso_cols, ocpp_cols, Xv


# ----------------------------------------------------------------------------
# models (LogReg + RF + XGBoost, n_jobs=1 everywhere - see module docstring)

def build_models(seed, scale_pos_weight):
    return {
        "LogisticRegression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=1),
        "XGBoost": XGBClassifier(
            n_estimators=300, random_state=seed, scale_pos_weight=scale_pos_weight,
            eval_metric="logloss", use_label_encoder=False, verbosity=0, n_jobs=1),
    }


def eval_kfold(X, y, seeds=SEEDS, k=K):
    results = {m: [] for m in ("LogisticRegression", "RandomForest", "XGBoost")}
    for seed in seeds:
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        for tr, te in skf.split(X, y):
            n_pos = int(y[tr].sum()); n_neg = len(tr) - n_pos
            spw = (n_neg / n_pos) if n_pos else 1.0
            for name, clf in build_models(seed, spw).items():
                clf.fit(X[tr], y[tr])
                pred = clf.predict(X[te])
                proba = clf.predict_proba(X[te])[:, 1]
                results[name].append(dict(
                    precision=precision_score(y[te], pred, zero_division=0),
                    recall=recall_score(y[te], pred, zero_division=0),
                    f1=f1_score(y[te], pred, zero_division=0),
                    auroc=roc_auc_score(y[te], proba) if len(set(y[te])) == 2 else float("nan"),
                ))
    return results


def summarize(results):
    rows = []
    for model, folds in results.items():
        d = pd.DataFrame(folds)
        row = {"model": model}
        for metric in ("precision", "recall", "f1", "auroc"):
            row[f"{metric}_mean"] = d[metric].mean()
            row[f"{metric}_std"] = d[metric].std()
        rows.append(row)
    return pd.DataFrame(rows)


def cohens_d(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    pooled_std = np.sqrt(((na - 1) * a.std(ddof=1) ** 2 + (nb - 1) * b.std(ddof=1) ** 2) / (na + nb - 2))
    return float((a.mean() - b.mean()) / pooled_std) if pooled_std else 0.0


# ----------------------------------------------------------------------------
# rule-based (RT05 union RT07) - reuse the original rule script's sessionize/detect
# verbatim, applied directly to the raw logs feature_extract.py already reads,
# joined to meta.csv's orig_txid (NOT inject_labels.csv - see module docstring)

RT05_GAP_THRESHOLD = 30.0  # verbatim from the original rule script - see module docstring for why inlined


def _parse_te(line):
    i = line.find('"TransactionEvent",')
    if i < 0:
        return None
    pl = line[i + len('"TransactionEvent",'):].rstrip()
    if pl.endswith("]"):
        pl = pl[:-1]
    try:
        return json.loads(pl)
    except Exception:
        return None


def _ts(s):
    from datetime import datetime
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


def sessionize(path):
    """Verbatim copy of the original rule script's sessionize() - see module docstring
    for why this is inlined instead of imported (host-only run, no docker)."""
    sess, order = {}, []
    with open(path, errors="replace") as f:
        for line in f:
            if '"TransactionEvent",' not in line:
                continue
            te = _parse_te(line)
            if not te:
                continue
            txid = (te.get("transactionInfo") or {}).get("transactionId")
            if not txid:
                continue
            et = te.get("eventType")
            t = _ts(te.get("timestamp", "")) or None
            s = sess.get(txid)
            if s is None:
                s = {"txid": txid, "ended": [], "updated": [], "periodic": []}
                sess[txid] = s; order.append(txid)
            if et == "Ended" and t:
                s["ended"].append(t)
            if et == "Updated" and t:
                s["updated"].append(t)
            for mv in te.get("meterValue", []):
                ctxs = [sv.get("context") for sv in mv.get("sampledValue", [])]
                if "Sample.Periodic" in ctxs:
                    mt = _ts(mv.get("timestamp", ""))
                    if mt:
                        s["periodic"].append(mt)
    return [sess[t] for t in order]


def detect(s):
    """Verbatim copy of the original rule script's detect()."""
    rt07 = any(any(u > e for u in s["updated"]) for e in s["ended"])
    per = sorted(s["periodic"])
    gaps = [(per[i + 1] - per[i]).total_seconds() for i in range(len(per) - 1)]
    max_gap = max(gaps) if gaps else 0.0
    rt05 = max_gap > RT05_GAP_THRESHOLD
    return rt07, rt05, max_gap


RULE_VERDICTS_CACHE = os.path.join(results_dir("A3-ST-MB"), "_rule_verdicts.csv")


def rule_verdicts_for_all_sessions(meta_df):
    # Cache first: raw logs (v0/v2/A4, 100s of MB) are gitignored and never
    # shipped, so a fresh clone has no way to recompute this from scratch -
    # the cache (committed, 185 rows) is what makes training portable.
    if os.path.exists(RULE_VERDICTS_CACHE):
        cached = pd.read_csv(RULE_VERDICTS_CACHE)
        if set(cached["session_id"]) == set(meta_df["session_id"]):
            return cached, RT05_GAP_THRESHOLD
        print(f"[a4_retrain_v2][WARN] {RULE_VERDICTS_CACHE} session_id set doesn't match "
              f"current meta.csv - recomputing from raw logs instead", file=sys.stderr)

    data = str(DATA_ROOT)
    v0_files = sorted(glob.glob(os.path.join(data, "normal", "normal_20260811_*.log")))
    v2_csms = os.path.join(data, "normal", "_csms_v2.log")
    a4_logs = sorted(glob.glob(os.path.join(data, "A3-ST-MB", "attack_A4_*.log")))  # BOTH batches now

    by_txid = {}
    for path in v0_files + [v2_csms] + a4_logs:
        if not os.path.exists(path):
            continue
        for s in sessionize(path):
            by_txid.setdefault(s["txid"], s)

    rows = []
    unmatched = 0
    for _, r in meta_df.iterrows():
        txid = r["orig_txid"]
        s = by_txid.get(txid)
        if s is None:
            unmatched += 1
            rt07 = rt05 = False
            gap = float("nan")
        else:
            rt07, rt05, gap = detect(s)
        rows.append(dict(session_id=r["session_id"], batch=r["batch"], label=int(r["label"]),
                          rt07_rule=int(rt07), rt05_rule=int(rt05), rt_union_rule=int(rt07 or rt05),
                          max_gap_s=gap))
    if unmatched:
        print(f"[a4_retrain_v2][WARN] {unmatched}/{len(meta_df)} sessions had no matching "
              f"txid in the raw logs for rule verdicts (treated as rule-negative)", file=sys.stderr)
    out = pd.DataFrame(rows)
    out.to_csv(RULE_VERDICTS_CACHE, index=False)  # refresh the committed cache for the next run
    return out, RT05_GAP_THRESHOLD


def rule_metrics(df, pred_col="rt_union_rule"):
    y = df["label"].to_numpy()
    pred = df[pred_col].to_numpy()
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    n_pos = int(y.sum()); n_neg = int((y == 0).sum())
    return dict(precision=precision, recall=recall, f1=f1,
                tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
                recall_str=f"{tp}/{n_pos}", fpr_str=f"{fp}/{n_neg}",
                fpr=fp / n_neg if n_neg else 0.0)


# ----------------------------------------------------------------------------

def main():
    print("=" * 88)
    print("A4 re-train/re-eval - new model standard (LogReg+RF+XGBoost, 2026-09-08)")
    print("=" * 88)
    X, m, y, feat_cols, iso_cols, ocpp_cols, Xv = load()
    print(f"sessions: {len(y)} (normal={int((y==0).sum())}, attack={int(y.sum())}) | "
          f"features: full={len(feat_cols)} S-ISO={len(iso_cols)} S-OCPP={len(ocpp_cols)}")
    print(f"batches: {dict(m['batch'].value_counts())}")

    # ---- 3-scope model comparison ----
    scopes = {"S-ISO": iso_cols, "S-OCPP": ocpp_cols, "S-CROSS": feat_cols}
    scope_summaries = {}
    for name, cols in scopes.items():
        idx = [feat_cols.index(c) for c in cols]
        Xs = Xv[:, idx]
        print(f"\n----- scope: {name} ({len(cols)} features) -----")
        res = eval_kfold(Xs, y)
        summ = summarize(res)
        print(summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        summ.insert(0, "scope", name)
        scope_summaries[name] = summ
    scope_table = pd.concat(scope_summaries.values(), ignore_index=True)
    scope_table.to_csv(os.path.join(RESULTS_DIR, "a4_scope_model_comparison.csv"), index=False)

    # ---- normal-batch confound check (v0 vs v2, NOT LOBO - see module docstring) ----
    print("\n" + "=" * 88)
    print("Normal-batch confound check (v0 vs v2, Cohen's d + ablation) -- NOT attack-LOBO")
    print("=" * 88)
    normal = X[m["label"] == 0].copy()
    normal["batch"] = m.loc[m["label"] == 0, "batch"].values
    v0 = normal[normal["batch"] == "v0"]
    v2 = normal[normal["batch"] == "v2"]
    d_rows = []
    for c in feat_cols:
        d_rows.append({"feature": c, "cohens_d": cohens_d(v0[c].values, v2[c].values)})
    d_df = pd.DataFrame(d_rows).assign(abs_d=lambda x: x["cohens_d"].abs()).sort_values("abs_d", ascending=False)
    d_df["bin"] = pd.cut(d_df["abs_d"], bins=[-0.01, 0.2, 0.5, 0.8, np.inf],
                          labels=["small", "medium", "medium_large", "large"])
    n_large = int((d_df["abs_d"] >= 0.8).sum())
    print(f"v0(n={len(v0)}) vs v2(n={len(v2)}) Cohen's d: {n_large}/{len(feat_cols)} features |d|>=0.8 (large)")
    print(d_df.head(10).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    d_df.to_csv(os.path.join(RESULTS_DIR, "a4_normal_batch_cohens_d.csv"), index=False)

    small_only = d_df.loc[d_df["bin"] == "small", "feature"].tolist()
    print(f"\nbatch-free (small_only, |d|<0.2) subset: n={len(small_only)}")
    idx = [feat_cols.index(c) for c in small_only]
    res_small = eval_kfold(Xv[:, idx], y)
    summ_small = summarize(res_small)
    summ_small.insert(0, "scope", f"S-CROSS_small_only(n={len(small_only)})")
    print(summ_small.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    summ_small.to_csv(os.path.join(RESULTS_DIR, "a4_ablation_small_only.csv"), index=False)
    pd.Series(small_only, name="feature").to_csv(
        os.path.join(RESULTS_DIR, "a4_small_only_feature_list.csv"), index=False)

    # ---- attack-side Leave-One-Batch-Out (NEW: 2 real attack batches now) ----
    print("\n" + "=" * 88)
    print("Attack-LOBO: a4_20260811(n=20) vs a4_20260820(n=12) - held-out batch recall")
    print("=" * 88)
    attack = X[m["label"] == 1].copy()
    attack["batch"] = m.loc[m["label"] == 1, "batch"].values
    normal_X = X[m["label"] == 0][feat_cols].apply(lambda s: s.fillna(s.median()))
    lobo_rows = []
    for held_out, train_on in (("a4_20260811", "a4_20260820"), ("a4_20260820", "a4_20260811")):
        tr_attack = attack[attack["batch"] == train_on][feat_cols]
        te_attack = attack[attack["batch"] == held_out][feat_cols]
        Xtr = pd.concat([normal_X, tr_attack]).apply(lambda s: s.fillna(s.median())).to_numpy(dtype=float)
        ytr = np.concatenate([np.zeros(len(normal_X)), np.ones(len(tr_attack))])
        Xte = te_attack.apply(lambda s: s.fillna(s.median())).to_numpy(dtype=float)
        n_pos, n_neg = int(ytr.sum()), int((ytr == 0).sum())
        spw = n_neg / n_pos if n_pos else 1.0
        for name, clf in build_models(42, spw).items():
            clf.fit(Xtr, ytr)
            pred = clf.predict(Xte)
            recall = float((pred == 1).mean())
            lobo_rows.append(dict(held_out_batch=held_out, trained_on=f"{train_on}+all_normal",
                                   model=name, n_test=len(Xte), recall=recall))
    lobo_df = pd.DataFrame(lobo_rows)
    print(lobo_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    lobo_df.to_csv(os.path.join(RESULTS_DIR, "a4_attack_lobo.csv"), index=False)

    # ---- rule-based (RT05 union RT07) comparison ----
    print("\n" + "=" * 88)
    print("Rule-based (RT05 ∪ RT07) vs ML comparison")
    print("=" * 88)
    rule_df, gap_thr = rule_verdicts_for_all_sessions(m)
    rule_df.to_csv(os.path.join(RESULTS_DIR, "a4_rule_verdicts_per_session.csv"), index=False)
    rm = rule_metrics(rule_df, "rt_union_rule")
    print(f"RT05_GAP_THRESHOLD={gap_thr}s")
    print(f"rule RT05∪RT07: precision={rm['precision']:.4f} recall={rm['recall']:.4f} "
          f"f1={rm['f1']:.4f}  recall(N/M)={rm['recall_str']}  FP(N/M)={rm['fpr_str']}")
    rt07_m = rule_metrics(rule_df, "rt07_rule")
    rt05_m = rule_metrics(rule_df, "rt05_rule")
    print(f"  (ref) rule RT07 only: recall={rt07_m['recall_str']}  FP={rt07_m['fpr_str']}")
    print(f"  (ref) rule RT05 only: recall={rt05_m['recall_str']}  FP={rt05_m['fpr_str']}")

    combined_rows = [dict(method="rule_RT05_union_RT07", scope="OCPP-only(rule)",
                           precision=rm["precision"], recall=rm["recall"], f1=rm["f1"],
                           auroc=float("nan"), recall_NM=rm["recall_str"], fp_NM=rm["fpr_str"])]
    for scope_name, summ in scope_summaries.items():
        for _, r in summ.iterrows():
            n_pos = int(y.sum())
            recall_n = round(r["recall_mean"] * n_pos)
            combined_rows.append(dict(
                method=r["model"], scope=scope_name,
                precision=r["precision_mean"], recall=r["recall_mean"], f1=r["f1_mean"],
                auroc=r["auroc_mean"], recall_NM=f"~{recall_n}/{n_pos} (CV mean)", fp_NM="-"))
    final_table = pd.DataFrame(combined_rows)
    final_table.to_csv(os.path.join(RESULTS_DIR, "a4_final_rule_vs_ml_comparison.csv"), index=False)

    print("\n" + "=" * 88)
    print(f"Saved to: {os.path.abspath(RESULTS_DIR)}/")
    for fn in sorted(os.listdir(RESULTS_DIR)):
        print(f"  - {fn}")
    print("=" * 88)
    print("[update] retrained on 32 sessions (2026-08-11 20 + 2026-08-20 12) - the attack side now also has 2 batches,")
    print("       so a real attack-LOBO was run (table above). The normal-batch (v0 vs v2) confound check is also kept.")


if __name__ == "__main__":
    main()
