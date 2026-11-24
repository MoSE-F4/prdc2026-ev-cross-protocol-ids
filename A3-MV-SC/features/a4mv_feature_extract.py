#!/usr/bin/env python3
"""A4-MV/A4-SV feature extractor (prompt 4, evaluation step 1/2).

Reuses (imports, does not re-derive) a4_gate_check.py's log-parsing
primitives - the exact functions already validated against every pilot and
all 10-session gates during collection:
  iso_present_current / iso_meterinfo_current / iso_meterinfo_energy /
  iso_ev_ress_soc / iso_ev_ress_soc_timestamped / soc_at_or_before /
  parse_ocpp_transaction_events / outbound_message_count / _parse_ts

3-scope design (same S-ISO/S-OCPP/S-CROSS convention as A1-A4):
  S-ISO   - genuine physical/ISO-side values only. By construction (A4-MV/
            A4-SV only ever touch the OCPP report layer, never the ISO
            side - see A4MV_progress_log.md's A-1/A-2 leak-closure work),
            these should carry NO attack signature at all.
  S-OCPP  - reported OCPP MeterValues/TransactionEvent values only. Self-
            consistent internally (same scale/offset applied everywhere -
            see the B-1..B-5 pilot checks), so a single-channel OCPP-only
            model can only exploit the fact that scaled/offset values pull
            the raw distribution slightly - NOT a clean signature.
  S-CROSS - ISO-vs-OCPP cross features (ratio for MV's multiplicative scale,
            diff for SV's additive offset). This is the deterministic
            attack signature (ratio=k exactly, diff=offset exactly) and is
            the whole point of this being a cross-protocol-only attack.

Two binary detection tasks (both attack types share one normal pool):
  normal(0) vs A4-MV(1), normal(0) vs A4-SV(2) - evaluated separately per
  scope, mirroring how A1/A2/A3/A4 were each single binary attack-vs-normal
  problems.

Usage:
  python3 a4mv_feature_extract.py
  # reads $PRDC_DATA/A3-MV-SC/a4mv_full_batchA and .../batchB, writes
  # a4mv_features.csv + a4mv_meta.csv to RESULTS_ROOT/A3-MV-SC.
"""
import csv
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
from a4_gate_check import (  # noqa: E402 (reused, not re-derived)
    iso_present_current,
    iso_meterinfo_current,
    iso_meterinfo_energy,
    iso_ev_ress_soc,
    iso_ev_ress_soc_timestamped,
    soc_at_or_before,
    parse_ocpp_transaction_events,
    outbound_message_count,
    _parse_ts,
)

DATA_DIR = os.path.join(DATA_ROOT, "A3-MV-SC")
BATCH_DIRS = {
    "batchA": os.path.join(DATA_DIR, "a4mv_full_batchA"),
    "batchB": os.path.join(DATA_DIR, "a4mv_full_batchB"),
}

LAYER = {}  # feature name -> "ISO"/"OCPP"/"CROSS", populated as columns are built


def _stats(vals, prefix, out, layer):
    a = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
    for k in ("mean", "std", "min", "max"):
        out[f"{prefix}_{k}"] = float(getattr(np, k)(a)) if a.size else 0.0
        LAYER[f"{prefix}_{k}"] = layer
    out[f"n_{prefix}"] = float(a.size)
    LAYER[f"n_{prefix}"] = layer


def load_batch_metadata(batch_dir):
    path = os.path.join(batch_dir, "session_metadata.csv")
    rows = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            rows[row["session_id"]] = row
    return rows


def find_sessions(batch_dir):
    """[(seq, session_id, manager_log, ocpp_log), ...] sorted by seq."""
    out = []
    for path in sorted(glob.glob(os.path.join(batch_dir, "a4full_*.log"))):
        base = os.path.basename(path)
        if base.endswith("_ocpp.log"):
            continue
        m = re.match(r"a4full_(\d+)_(.+)\.log$", base)
        if not m:
            continue
        seq = int(m.group(1))
        session_id = m.group(2)
        ocpp_path = os.path.join(batch_dir, f"a4full_{m.group(1)}_{session_id}_ocpp.log")
        out.append((seq, session_id, path, ocpp_path))
    return out


def extract_iso_features(manager_log):
    out = {}
    _stats([v for v in iso_present_current(manager_log) if v > 0.5], "iso_cur_present", out, "ISO")
    _stats([v for v in iso_meterinfo_current(manager_log) if v > 0.5], "iso_cur_meterinfo", out, "ISO")
    energy_vals = iso_meterinfo_energy(manager_log)
    out["iso_energy_final"] = float(max(energy_vals)) if energy_vals else 0.0
    LAYER["iso_energy_final"] = "ISO"
    soc_vals = iso_ev_ress_soc(manager_log)
    _stats(soc_vals, "iso_soc", out, "ISO")
    out["iso_soc_final"] = float(soc_vals[-1]) if soc_vals else 0.0
    LAYER["iso_soc_final"] = "ISO"
    return out


def extract_ocpp_features(ocpp_log):
    out = {}
    events = parse_ocpp_transaction_events(ocpp_log) or []
    cur, power, volt, soc_ts = [], [], [], []
    energy_ctx_vals = []
    for et, samples in events:
        for measurand, context, value, ts in samples:
            if value is None:
                continue
            if measurand == "Current.Import":
                cur.append(value)
            elif measurand == "Power.Active.Import":
                power.append(value)
            elif measurand == "Energy.Active.Import.Register":
                energy_ctx_vals.append(value)
            elif measurand == "Voltage" and value > 200:
                volt.append(value)
            elif measurand == "SoC":
                soc_ts.append((ts, value))

    _stats([v for v in cur if v > 0.3], "ocpp_current", out, "OCPP")
    _stats([v for v in power if v > 0.3], "ocpp_power", out, "OCPP")
    _stats(volt, "ocpp_voltage", out, "OCPP")
    out["ocpp_energy_final"] = float(max(energy_ctx_vals)) if energy_ctx_vals else 0.0
    LAYER["ocpp_energy_final"] = "OCPP"
    out["ocpp_soc_last"] = float(soc_ts[-1][1]) if soc_ts else 0.0
    LAYER["ocpp_soc_last"] = "OCPP"
    out["n_ocpp_events"] = float(len(events))
    LAYER["n_ocpp_events"] = "OCPP"
    n_out = outbound_message_count(ocpp_log)
    out["n_ocpp_outbound"] = float(n_out) if n_out is not None else 0.0
    LAYER["n_ocpp_outbound"] = "OCPP"
    out["_ocpp_soc_ts_last"] = soc_ts[-1][0] if soc_ts else None  # internal, dropped before write
    return out


def extract_cross_features(iso_feat, ocpp_feat, manager_log):
    out = {}
    iso_cur = iso_feat["iso_cur_present_mean"]
    ocpp_cur = ocpp_feat["ocpp_current_mean"]
    out["cross_current_ratio"] = float(ocpp_cur / iso_cur) if iso_cur else 0.0
    LAYER["cross_current_ratio"] = "CROSS"

    iso_e = iso_feat["iso_energy_final"]
    ocpp_e = ocpp_feat["ocpp_energy_final"]
    out["cross_energy_ratio"] = float(ocpp_e / iso_e) if iso_e else 0.0
    LAYER["cross_energy_ratio"] = "CROSS"

    # SoC diff, timestamp-matched exactly like a4_gate_check.py's G-2/G-3
    # (ISO SoC only ticks on-change and is sparse, so "last ISO value" != "ISO
    # value at the moment OCPP's SoC sample was taken" - must pair by time).
    ocpp_ts = ocpp_feat.get("_ocpp_soc_ts_last")
    if ocpp_ts:
        iso_soc_ts = iso_ev_ress_soc_timestamped(manager_log)
        iso_ref = soc_at_or_before(iso_soc_ts, _parse_ts(ocpp_ts))
        out["cross_soc_diff"] = float(ocpp_feat["ocpp_soc_last"] - iso_ref) if iso_ref is not None else 0.0
    else:
        out["cross_soc_diff"] = 0.0
    LAYER["cross_soc_diff"] = "CROSS"
    return out


def main():
    rows = []
    metas = []
    for batch_name, batch_dir in BATCH_DIRS.items():
        meta_rows = load_batch_metadata(batch_dir)
        for seq, session_id, manager_log, ocpp_log in find_sessions(batch_dir):
            mrow = meta_rows.get(session_id)
            if mrow is None:
                print(f"[WARN] no metadata for {session_id} in {batch_name}, skipping", file=sys.stderr)
                continue
            iso_feat = extract_iso_features(manager_log)
            ocpp_feat = extract_ocpp_features(ocpp_log)
            cross_feat = extract_cross_features(iso_feat, ocpp_feat, manager_log)
            ocpp_feat.pop("_ocpp_soc_ts_last", None)

            feats = {**iso_feat, **ocpp_feat, **cross_feat}
            rows.append(feats)
            metas.append(dict(
                session_id=session_id, batch=batch_name, seq=seq,
                label=int(mrow["label"]), scale=mrow["scale"],
                target_current_A=mrow["target_current_A"], id_token=mrow["id_token"],
                stop_reason=mrow["stop_reason"],
            ))

    feat_names = sorted(rows[0].keys())
    dims = {len(r) for r in rows}
    assert len(dims) == 1, f"feature dimension mismatch: {dims}"

    here = results_dir("A3-MV-SC")
    fx = os.path.join(here, "a4mv_features.csv")
    mx = os.path.join(here, "a4mv_meta.csv")
    with open(fx, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["session_id"] + feat_names)
        for meta, r in zip(metas, rows):
            w.writerow([meta["session_id"]] + [r[k] for k in feat_names])
    meta_cols = ["session_id", "batch", "seq", "label", "scale", "target_current_A", "id_token", "stop_reason"]
    with open(mx, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=meta_cols)
        w.writeheader()
        for meta in metas:
            w.writerow(meta)

    from collections import Counter
    n_iso = sum(1 for n in feat_names if LAYER.get(n) == "ISO")
    n_ocpp = sum(1 for n in feat_names if LAYER.get(n) == "OCPP")
    n_cross = sum(1 for n in feat_names if LAYER.get(n) == "CROSS")
    print(f"sessions: {len(rows)} | features: {len(feat_names)} (ISO={n_iso} OCPP={n_ocpp} CROSS={n_cross})")
    print("labels:", dict(Counter(m["label"] for m in metas)))
    print("batches:", dict(Counter(m["batch"] for m in metas)))
    print("wrote", fx, "and", mx)


if __name__ == "__main__":
    main()
