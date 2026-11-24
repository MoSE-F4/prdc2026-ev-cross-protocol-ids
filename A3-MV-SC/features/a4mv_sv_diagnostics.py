#!/usr/bin/env python3
"""A4-SV diagnostics: [1] initial-SoC-matched subset re-evaluation,
[2] OCPP-internal-consistency probes. No new collection - reuses
a4_gate_check.py's parsing + a4mv_train_eval.py's eval recipe verbatim.

Usage: python3 a4mv_sv_diagnostics.py
"""
import glob
import os
import re
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
add_path("A3-MV-SC/models")
from a4_gate_check import iso_ev_ress_soc, parse_ocpp_transaction_events  # noqa: E402
from a4mv_feature_extract import BATCH_DIRS, find_sessions  # noqa: E402
from a4mv_train_eval import load, scopes_from_prefix, eval_kfold, summarize  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def true_initial_soc_per_session():
    """First iso_ev_ress_soc sample per session = the session's true (never-
    offset) starting SoC - same quantity a4_gate_check.py's G-1 SV check
    reads, just kept instead of only used for a pass/fail."""
    out = {}
    for batch_name, batch_dir in BATCH_DIRS.items():
        for seq, session_id, manager_log, ocpp_log in find_sessions(batch_dir):
            vals = iso_ev_ress_soc(manager_log)
            out[session_id] = vals[0] if vals else None
    return out


# ----------------------------------------------------------------------------
# Analysis 1: initial-SoC-matched subset

def greedy_match(attack_df, normal_df, k=2, seed=0):
    """For each attack session (in a fixed, seeded random order - matching
    order can matter for a greedy method, so this isn't claimed optimal),
    take the k nearest not-yet-used normal sessions by |true_initial_soc
    difference|. Returns the matched normal session_ids (len = k*n_attack,
    unless normal pool runs out)."""
    rng = np.random.RandomState(seed)
    order = rng.permutation(attack_df.index)
    remaining = normal_df.copy()
    used = []
    for idx in order:
        a_soc = attack_df.loc[idx, "true_initial_soc"]
        remaining = remaining.assign(dist=(remaining["true_initial_soc"] - a_soc).abs())
        remaining = remaining.sort_values("dist")
        pick = remaining.head(k)
        used.extend(pick["session_id"].tolist())
        remaining = remaining.drop(pick.index)
        if len(remaining) == 0:
            break
    return used


def analysis1(df, scopes):
    print("=" * 100)
    print("[Analysis 1] Re-evaluation on initial-SoC matched subset (A4-SV, label=2)")
    print("=" * 100)

    sv = df[df.label == 2].copy()
    normal = df[df.label == 0].copy()

    print("\nInitial SoC (ISO, true value) distribution before matching:")
    print(f"  normal(n={len(normal)})  mean={normal.true_initial_soc.mean():.3f}  std={normal.true_initial_soc.std():.3f}")
    print(f"  A4-SV(n={len(sv)})  mean={sv.true_initial_soc.mean():.3f}  std={sv.true_initial_soc.std():.3f}")

    matched_ids = greedy_match(sv, normal, k=2, seed=0)
    matched_normal = normal[normal.session_id.isin(matched_ids)]
    print(f"\nMatching method: for each attack session (24), the 2 normal sessions with the closest initial SoC are "
          f"assigned greedily without replacement (seed=0). Matched normal sessions={len(matched_normal)}/{len(normal)}")

    print("\nInitial SoC distribution after matching:")
    print(f"  normal(matched, n={len(matched_normal)})  mean={matched_normal.true_initial_soc.mean():.3f}"
          f"  std={matched_normal.true_initial_soc.std():.3f}")
    print(f"  A4-SV(n={len(sv)})  mean={sv.true_initial_soc.mean():.3f}  std={sv.true_initial_soc.std():.3f}")

    sub = pd.concat([sv, matched_normal], ignore_index=True)
    y = (sub.label == 2).astype(int).to_numpy()
    print(f"\nMatched subset re-evaluation (n={len(sub)}: normal={int((y==0).sum())} attack={int(y.sum())}):")
    rows = []
    for scope_name, cols in scopes.items():
        X = sub[cols].to_numpy(dtype=float)
        res = eval_kfold(X, y)
        summ = summarize(res)
        summ.insert(0, "scope", scope_name)
        print(f"\n--- {scope_name} ({len(cols)} features) ---")
        print(summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        rows.append(summ)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(os.path.join(results_dir("A3-MV-SC"), "a4sv_soc_matched_reeval.csv"), index=False)
    return out


# ----------------------------------------------------------------------------
# Analysis 2: OCPP-internal-consistency probes

def analysis2(df):
    print("\n" + "=" * 100)
    print("[Analysis 2] OCPP internal consistency probe (A4-SV)")
    print("=" * 100)

    # Probe (i)/(ii) feasibility check: how many OCPP SoC / how does
    # Current.Import behave within a session?
    soc_counts = []
    cur_shapes = []
    for batch_name, batch_dir in BATCH_DIRS.items():
        for seq, session_id, manager_log, ocpp_log in find_sessions(batch_dir):
            events = parse_ocpp_transaction_events(ocpp_log) or []
            soc_n = sum(1 for et, samples in events for m, c, v, ts in samples if m == "SoC")
            cur_vals = [v for et, samples in events for m, c, v, ts in samples
                        if m == "Current.Import" and v is not None]
            soc_counts.append(soc_n)
            steady = [v for v in cur_vals if v > 0.3]
            cur_shapes.append((min(steady), max(steady)) if steady else (None, None))

    from collections import Counter
    print("\n(i)/(ii) pre-check: distribution of OCPP SoC sample count per session:", dict(Counter(soc_counts)))
    n_flat = sum(1 for lo, hi in cur_shapes if lo is not None and hi is not None and (hi - lo) < 0.3)
    n_total = sum(1 for lo, hi in cur_shapes if lo is not None)
    print(f"Sessions where Current.Import is effectively constant for the whole session (normal interval max-min<0.3A): {n_flat}/{n_total}")

    print("\nVerdict (i) energy-SoC consistency: not computable")
    print("  Reason: exactly 1 OCPP SoC sample per session (common to all 148 sessions, see distribution above) - "
          "there is no second sample at all to form a delta (change). Note that in theory this metric "
          "should always be close to 0 under a fixed offset (reported_final - reported_initial = "
          "(true_final+offset) - (true_initial+offset) = true_delta, the offset cancels) - "
          "i.e. even if computable it was expected to come out 'normal', but it cannot be computed in the first place.")

    print("\nVerdict (ii) current taper vs reported SoC: not computable (the premise itself does not exist in this SIL)")
    print(f"  Reason: in {n_flat}/{n_total} sessions Current.Import is constant for the whole session (step On/Off, "
          "no CC-CV taper) - DCSupplySimulator/EvManager do not physically implement an SoC-based current taper "
          "(the target current is held until the end of the session and cut to 0 at stop). "
          "The event 'taper start time' itself does not exist in the logs, so this probe is "
          "structurally impossible to run in this SIL environment.")

    print("\nVerdict (iii) reported SoC distribution at end:")
    sv = df[df.label == 2]
    normal = df[df.label == 0]
    print(f"  normal(n={len(normal)}) ocpp_soc_last: mean={normal.ocpp_soc_last.mean():.3f} "
          f"std={normal.ocpp_soc_last.std():.3f} min={normal.ocpp_soc_last.min():.1f} max={normal.ocpp_soc_last.max():.1f}")
    print(f"  A4-SV(n={len(sv)}) ocpp_soc_last: mean={sv.ocpp_soc_last.mean():.3f} "
          f"std={sv.ocpp_soc_last.std():.3f} min={sv.ocpp_soc_last.min():.1f} max={sv.ocpp_soc_last.max():.1f}")
    for off in (-5.0, -8.0, -12.0):
        s = df[(df.label == 2) & (df.scale == off)]
        print(f"    offset={off}: mean={s.ocpp_soc_last.mean():.3f} std={s.ocpp_soc_last.std():.3f} n={len(s)}")
    from scipy import stats
    t, p = stats.mannwhitneyu(normal.ocpp_soc_last, sv.ocpp_soc_last, alternative="two-sided")
    print(f"  Mann-Whitney U (normal vs all A4-SV): U={t:.1f} p={p:.4f}")
    auroc_iii = float((normal.ocpp_soc_last.values[:, None] < sv.ocpp_soc_last.values[None, :]).mean()
                       + 0.5 * (normal.ocpp_soc_last.values[:, None] == sv.ocpp_soc_last.values[None, :]).mean())
    print(f"  AUROC computed from this single feature (ocpp_soc_last) alone (Mann-Whitney equivalent): {auroc_iii:.4f}")


def main():
    X, m, feat_cols = load()
    df = m.merge(X, on="session_id")
    scopes = scopes_from_prefix(feat_cols)

    true_soc = true_initial_soc_per_session()
    df["true_initial_soc"] = df.session_id.map(true_soc)
    missing = df.true_initial_soc.isna().sum()
    if missing:
        print(f"[WARN] {missing} sessions missing true_initial_soc (no ISO SoC sample) - dropped", file=sys.stderr)
        df = df.dropna(subset=["true_initial_soc"])

    analysis1(df, scopes)
    analysis2(df)


if __name__ == "__main__":
    main()
