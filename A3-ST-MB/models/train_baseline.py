#!/usr/bin/env python3
"""EV-IDS baseline trainer: RandomForest + SVM(RBF), 2-class (normal=0 / A4=1).

Design guarantees:
  - features come from baseline/features.csv (A+B layers only); meta.csv holds
    the C-layer / identity columns and is NEVER concatenated into X.
  - StratifiedKFold(k=5) over SESSIONS (each row is one whole session, so a
    session is never split across train/test) -> no intra-session leakage.
  - repeated with 3 seeds; metrics reported as mean +/- std.
  - SVM in a StandardScaler pipeline; RF unscaled (separate pipelines).
  - RF feature_importance top-10 tagged with layer A/B; a batch-noise sentinel
    warns if a suspiciously batch-specific feature dominates.

Reproducibility: all randomness is seeded; re-running yields identical numbers.
"""
import argparse
import json
import os
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, accuracy_score)

warnings.filterwarnings("ignore")
import sys  # noqa: E401
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
add_path("A3-ST-MB/features")
HERE = os.path.dirname(os.path.abspath(__file__))
FEATURES = os.path.join(RESULTS_ROOT, "A3-ST-MB", "features.csv")
META = os.path.join(RESULTS_ROOT, "A3-ST-MB", "meta.csv")
RESULTS_DIR = results_dir("A3-ST-MB")

# Empirical batch-confounding threshold. A4 is a SINGLE collection batch, so any
# feature that separates the two NORMAL batches (v0 vs v2) from each other is
# capturing batch identity, not attack semantics - and its usefulness for
# normal-vs-A4 is confounded. We measure that with Cohen's d between v0 and v2
# (both label=0); |d| above this is flagged as batch-noise-suspect.
BATCH_D_THRESHOLD = 0.8  # conventional "large effect" cut


def cohens_d(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return 0.0
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1))
                 / max(na + nb - 2, 1))
    if sp == 0:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / sp)


def load():
    from feature_extract import feature_layers, build_all  # reuse the layer map
    X = pd.read_csv(FEATURES)
    m = pd.read_csv(META)
    assert list(X["session_id"]) == list(m["session_id"]), "feature/meta row misalignment"
    y = m["label"].to_numpy()
    feat_names = [c for c in X.columns if c != "session_id"]
    layers = feature_layers()  # populated on import of feature_extract
    # If layers empty (module not yet built in this process), rebuild once.
    if not layers:
        build_all()
        layers = feature_layers()
    return X, m, y, feat_names, layers


def assert_no_leakage(feat_names, layers, meta_cols):
    """Explicitly confirm no C-layer / identity column leaked into features."""
    banned_exact = {"attack_type", "label", "session_id", "id_token",
                    "orig_txid", "batch", "target_soc", "stop_reason"}
    hits = [f for f in feat_names if f in banned_exact]
    # also ensure no feature literally equals a meta column name
    hits += [f for f in feat_names if f in set(meta_cols) - {"session_id"}]
    layer_c = [f for f in feat_names if layers.get(f) == "C"]
    return hits, layer_c


def eval_model(build_fn, X, y, seeds=(0, 1, 2), k=5):
    """Run k-fold for each seed; return per-fold metric arrays."""
    metrics = {mname: [] for mname in ("precision", "recall", "f1", "auroc", "accuracy")}
    for seed in seeds:
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        for tr, te in skf.split(X, y):
            clf = build_fn(seed)
            clf.fit(X[tr], y[tr])
            pred = clf.predict(X[te])
            if hasattr(clf, "predict_proba"):
                score = clf.predict_proba(X[te])[:, 1]
            else:
                score = clf.decision_function(X[te])
            metrics["precision"].append(precision_score(y[te], pred, zero_division=0))
            metrics["recall"].append(recall_score(y[te], pred, zero_division=0))
            metrics["f1"].append(f1_score(y[te], pred, zero_division=0))
            # AUROC needs both classes in y_true of the fold
            if len(set(y[te])) == 2:
                metrics["auroc"].append(roc_auc_score(y[te], score))
            metrics["accuracy"].append(accuracy_score(y[te], pred))
    return {kk: (float(np.mean(v)), float(np.std(v))) for kk, v in metrics.items() if v}


def rf_builder(seed):
    return RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                  random_state=seed, n_jobs=-1)


def svm_builder(seed):
    return Pipeline([("scaler", StandardScaler()),
                     ("svc", SVC(kernel="rbf", class_weight="balanced",
                                 probability=True, random_state=seed))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    Xdf, meta, y, feat_names, layers = load()
    X = Xdf[feat_names].to_numpy(dtype=float)
    # impute any residual NaN with per-column median (feature preprocessing;
    # not label-derived) - most columns have none.
    col_med = np.nanmedian(X, axis=0)
    inds = np.where(np.isnan(X))
    X[inds] = np.take(col_med, inds[1])

    print("=" * 76)
    print("EV-IDS baseline (normal=0 vs A4=1)")
    print("sessions: %d | features: %d | class balance: %s"
          % (len(y), len(feat_names), dict(pd.Series(y).value_counts().sort_index())))
    print("batches:", dict(meta["batch"].value_counts()))
    print("=" * 76)

    # ---- leakage / layer checks ----
    hits, layer_c = assert_no_leakage(feat_names, layers, list(meta.columns))
    ca = sum(1 for f in feat_names if layers.get(f) == "A")
    cb = sum(1 for f in feat_names if layers.get(f) == "B")
    cu = [f for f in feat_names if f not in layers]
    print("\n[layer audit]")
    print("  A-layer features : %d" % ca)
    print("  B-layer features : %d" % cb)
    print("  C-layer features : %d  (must be 0)" % len(layer_c))
    print("  untagged         : %d %s" % (len(cu), cu if cu else ""))
    print("  identity/meta leaked into X: %s" % (hits if hits else "NONE (ok)"))
    assert not hits and not layer_c, "LABEL-LEAKAGE: C-layer/identity feature present!"

    # ---- session-level split confirmation ----
    print("\n[cv] StratifiedKFold k=%d over %d session-rows (1 row = 1 whole "
          "session => no intra-session leakage); seeds=%s"
          % (args.k, len(y), args.seeds))

    results = {}
    for name, builder in (("RandomForest", rf_builder), ("SVM_RBF", svm_builder)):
        results[name] = eval_model(builder, X, y, seeds=tuple(args.seeds), k=args.k)

    def fmt(d):
        order = ["precision", "recall", "f1", "auroc", "accuracy"]
        return {k: {"mean": round(d[k][0], 4), "std": round(d[k][1], 4)}
                for k in order if k in d}

    print("\n[metrics] mean +/- std over %d folds x %d seeds"
          % (args.k, len(args.seeds)))
    hdr = "%-14s %-16s %-16s %-16s %-16s %-16s" % (
        "model", "precision", "recall", "f1", "auroc", "accuracy(ref)")
    print(hdr)
    for name in results:
        d = results[name]
        cells = []
        for mkey in ("precision", "recall", "f1", "auroc", "accuracy"):
            if mkey in d:
                cells.append("%.3f+/-%.3f" % (d[mkey][0], d[mkey][1]))
            else:
                cells.append("-")
        print("%-14s %-16s %-16s %-16s %-16s %-16s" % (name, *cells))

    # ---- RF feature importance + layer tagging + batch-noise diagnostic ----
    # per-feature batch sensitivity: Cohen's d between the two NORMAL batches.
    v0mask = (meta["batch"] == "v0").to_numpy()
    v2mask = (meta["batch"] == "v2").to_numpy()
    batch_d = {feat_names[j]: cohens_d(X[v0mask, j], X[v2mask, j])
               for j in range(len(feat_names))}

    rf = rf_builder(args.seeds[0]).fit(X, y)
    imp = rf.feature_importances_
    order = np.argsort(imp)[::-1]
    print("\n[RF feature_importance top-10 | layer | batch-sensitivity d(v0,v2)]")
    top = []
    warned = []
    for rank, idx in enumerate(order[:10], 1):
        fn = feat_names[idx]
        lyr = layers.get(fn, "?")
        d = batch_d[fn]
        noise = abs(d) >= BATCH_D_THRESHOLD
        flag = "  <-- BATCH-CONFOUNDED (separates v0/v2)" if noise else ""
        if noise:
            warned.append(fn)
        print("  %2d. %-26s imp=%.4f  [%s]  d=%+.2f%s" % (rank, fn, imp[idx], lyr, d, flag))
        top.append({"rank": rank, "feature": fn, "importance": float(imp[idx]),
                    "layer": lyr, "batch_sensitivity_d": round(d, 3),
                    "batch_confounded": bool(noise)})
    # robust attack-signal subset: high importance AND low batch sensitivity
    robust = [t["feature"] for t in top if not t["batch_confounded"]]
    if warned:
        print("\n  [WARNING] A4 single-batch confounding detected.")
        print("            %d of the top-10 features separate the two NORMAL batches"
              % len(warned))
        print("            (v0 vs v2, |Cohen's d|>=%.1f) => they encode batch identity,"
              % BATCH_D_THRESHOLD)
        print("            not attack semantics: %s" % warned)
        print("            Because A4 is one batch, the perfect scores are partly")
        print("            batch-separation, not pure attack detection.")
        print("            TRUSTWORTHY attack-signal features in top-10 (low d): %s" % robust)
    else:
        print("\n  [ok] no batch-confounded feature dominates the top-10.")

    # ---- persist ----
    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    out = os.path.join(RESULTS_DIR, "baseline_%s.json" % stamp)
    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "n_sessions": int(len(y)),
        "n_features": len(feat_names),
        "class_balance": {int(k): int(v) for k, v in pd.Series(y).value_counts().items()},
        "batches": {k: int(v) for k, v in meta["batch"].value_counts().items()},
        "cv": {"scheme": "StratifiedKFold_session_level", "k": args.k, "seeds": args.seeds},
        "layer_counts": {"A": ca, "B": cb, "C": len(layer_c)},
        "leakage_check": {"identity_in_X": hits, "c_layer_in_X": layer_c,
                          "passed": (not hits and not layer_c)},
        "metrics": {name: fmt(d) for name, d in results.items()},
        "rf_importance_top10": top,
        "batch_confound_warning": {"threshold_cohens_d": BATCH_D_THRESHOLD,
                                   "confounded_in_top10": warned,
                                   "robust_attack_signals_in_top10": robust},
        "feature_layers": {fn: layers.get(fn, "?") for fn in feat_names},
    }
    with open(out, "w") as f:
        json.dump(payload, f, indent=2)
    print("\n[saved]", out)


if __name__ == "__main__":
    main()
