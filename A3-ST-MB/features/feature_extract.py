#!/usr/bin/env python3
"""EV-IDS baseline feature extractor (session-level, 3-layer design).

Layers:
  (A) log statistics  - value series (current/voltage/power/SoC stats+slope,
      ISO-vs-OCPP/powermeter correlation), timing (inter-message gaps, ISO->OCPP
      transition delay, MeterValues periodicity), structure (per-type counts,
      sequence length).
  (B) rule-continuous - RV04 ISO/OCPP current ratio, RT05 OCPP MeterValues gap
      distribution, RT07 end-event count + residual-after-end, RT09 same-idToken
      concurrent active-transaction count. NO binary 0/1 rule verdicts.
  (C) EXCLUDED from features (kept as meta only) - attack_type, session_id
      string, id_token string, orig_txid. target_soc is dropped entirely
      (null in v0, batch-correlated) - meta only.

Timing uniformity: ALL timing is computed from payload-internal timestamps
(powermeter payload `timestamp`, OCPP payload/meterValue `timestamp`,
session_event `timestamp`). The v2 `-F` line timestamps are NEVER used for
features (verification/debug only). => all 185 sessions featurized identically.

OCPP TransactionEvent data (with meterValue) source per batch:
  v0  -> CSMS block appended inside each round log (sliced by session window)
  A4  -> CSMS block inside the master log (sliced by inject_labels txid window)
  v2  -> shared _csms_v2.log, filtered by the session's own OCPP transaction_id
         (that txid is read from the session file's ocpp_transaction_event topic)
"""
import csv
import glob
import json
import os
import re
from collections import defaultdict, Counter

import numpy as np

# ----------------------------------------------------------------------------
# paths
import sys  # noqa: E401
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import REPO_ROOT, DATA_ROOT, RESULTS_ROOT, add_path, results_dir  # noqa: E402,F401
DATA = str(DATA_ROOT)
V2_DIR = os.path.join(DATA, "normal", "normal_v2_20260818")
V2_CSMS = os.path.join(DATA, "normal", "_csms_v2.log")
V0_GLOB = os.path.join(DATA, "normal", "normal_20260811_*.log")
V0_META = os.path.join(DATA, "normal", "normal_20260811_metadata.csv")
V2_META = os.path.join(V2_DIR, "session_metadata.csv")
A4_LOG_GLOB = os.path.join(DATA, "A3-ST-MB", "attack_A4_*.log")
A4_LABELS = os.path.join(DATA, "A3-ST-MB", "inject_labels.csv")

DC_PM_TOPIC = "powersupply_dc/impl/powermeter/var/powermeter"
PRESENT_TOPIC = "update_dc_present_values "
EVINFO_TOPIC = "/var/ev_info "
SEV_TOPIC = "/var/session_event "
V2G_TOPIC = "/var/v2g_messages "
OCPP_TE_MQTT = "var/ocpp_transaction_event "
TE_MARK = '"TransactionEvent",'

# feature-layer registry (filled at import via decorators-free explicit lists);
# a name -> 'A'/'B' map is built in build_feature_row and exported.
LAYER = {}


# ----------------------------------------------------------------------------
# low-level parse helpers

def _iso_to_epoch(s):
    """ISO8601 (…Z or +00:00) -> float epoch seconds. None on failure."""
    if not s:
        return None
    # all sources are UTC ('...Z' or '+00:00'); strip the zone and parse naive
    # so numpy doesn't warn, then treat as UTC epoch (offset is uniform anyway).
    s = s.strip()
    if s.endswith("Z"):
        s = s[:-1]
    elif len(s) >= 6 and s[-6] in "+-" and s[-3] == ":":
        s = s[:-6]
    try:
        return np.datetime64(s).astype("datetime64[ns]").astype("int64") / 1e9
    except Exception:
        return None


def parse_te_payload(line):
    """Extract the OCPP TransactionEvent JSON dict from a CSMS-style log line."""
    i = line.find(TE_MARK)
    if i < 0:
        return None
    pl = line[i + len(TE_MARK):].rstrip()
    if pl.endswith("]"):
        pl = pl[:-1]
    try:
        return json.loads(pl)
    except Exception:
        return None


def _mqtt_json(line):
    """For an MQTT capture line '<...> <topic> <json>' return the parsed json."""
    j = line.find("{")
    if j < 0:
        return None
    try:
        return json.loads(line[j:])
    except Exception:
        return None


def ocpp_events_by_txid(csms_lines):
    """Group OCPP TransactionEvents by transactionId.

    Returns {txid: [frame, ...]} where frame = {
      'ts': epoch, 'event': Started/Updated/Ended, 'charging_state': str|None,
      'stopped_reason': str|None, 'id_token': str|None,
      'meters': [(mv_ts, {measurand: float}, context_of_first_sv), ...] }
    """
    out = defaultdict(list)
    for line in csms_lines:
        if TE_MARK not in line:
            continue
        te = parse_te_payload(line)
        if not te:
            continue
        ti = te.get("transactionInfo", {}) or {}
        txid = ti.get("transactionId")
        if not txid:
            continue
        idt = (te.get("idToken") or {}).get("idToken")
        meters = []
        for mv in te.get("meterValue", []) or []:
            svs = mv.get("sampledValue", []) or []
            ctx = svs[0].get("context") if svs else None
            vals = {}
            for sv in svs:
                m = sv.get("measurand", "Energy.Active.Import.Register")
                try:
                    vals[m] = float(sv.get("value"))
                except (TypeError, ValueError):
                    pass
            meters.append((_iso_to_epoch(mv.get("timestamp")), vals, ctx))
        out[txid].append({
            "ts": _iso_to_epoch(te.get("timestamp")),
            "event": te.get("eventType"),
            "charging_state": ti.get("chargingState"),
            "stopped_reason": ti.get("stoppedReason"),
            "id_token": idt,
            "meters": meters,
        })
    for txid in out:
        out[txid].sort(key=lambda fr: (fr["ts"] if fr["ts"] is not None else 0.0))
    return out


def parse_mqtt_streams(mqtt_lines):
    """Parse the per-session MQTT streams we use. Returns a dict of arrays/lists.

    pm:  list of (ts, i_dc, v_dc, p_total, e_total)     [payload-timestamped]
    iso: list of (pseudo_ts, iso_i, iso_v)              [pseudo-ts = last pm ts]
    soc: list of (pseudo_ts, soc)
    sev: list of (ts, event_name)
    v2g: list of id-strings (no per-msg ts)
    """
    pm, iso, soc, sev, v2g = [], [], [], [], []
    last_pm_ts = None
    for line in mqtt_lines:
        if DC_PM_TOPIC in line:
            j = _mqtt_json(line)
            if not j:
                continue
            try:
                d = j["data"]["data"]
                ts = _iso_to_epoch(d.get("timestamp"))
                last_pm_ts = ts
                pm.append((ts, float(d["current_A"]["DC"]), float(d["voltage_V"]["DC"]),
                           float(d.get("power_W", {}).get("total", "nan")),
                           float(d.get("energy_Wh_import", {}).get("total", "nan"))))
            except (KeyError, TypeError, ValueError):
                pass
        elif PRESENT_TOPIC in line and "/response/" not in line:
            j = _mqtt_json(line)
            if not j:
                continue
            try:
                pv = j["data"]["args"]["present_voltage_current"]
                iso.append((last_pm_ts, float(pv.get("evse_present_current")),
                            float(pv.get("evse_present_voltage"))))
            except (KeyError, TypeError, ValueError):
                pass
        elif EVINFO_TOPIC in line and '"soc"' in line:
            j = _mqtt_json(line)
            if not j:
                continue
            try:
                d = j["data"]["data"]
                if "soc" in d:
                    soc.append((last_pm_ts, float(d["soc"])))
            except (KeyError, TypeError, ValueError):
                pass
        elif SEV_TOPIC in line:
            j = _mqtt_json(line)
            if not j:
                continue
            try:
                dd = j["data"]["data"]
                sev.append((_iso_to_epoch(dd.get("timestamp")), dd.get("event")))
            except (KeyError, TypeError):
                pass
        elif V2G_TOPIC in line:
            m = re.search(r'"id":"([A-Za-z]+)"', line)
            if m:
                v2g.append(m.group(1))
    return {"pm": pm, "iso": iso, "soc": soc, "sev": sev, "v2g": v2g}


# ----------------------------------------------------------------------------
# feature computation

def _stats(vals, prefix, out, layer="A"):
    a = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
    for k in ("mean", "std", "min", "max"):
        out[f"{prefix}_{k}"] = float(getattr(np, k)(a)) if a.size else 0.0
        LAYER[f"{prefix}_{k}"] = layer
    # slope vs sample index (scale-free trend; no absolute time)
    if a.size >= 2:
        x = np.arange(a.size, dtype=float)
        out[f"{prefix}_slope"] = float(np.polyfit(x, a, 1)[0])
    else:
        out[f"{prefix}_slope"] = 0.0
    LAYER[f"{prefix}_slope"] = layer


def _gap_stats(ts_list, prefix, out, layer="A"):
    t = np.asarray(sorted(x for x in ts_list if x is not None), dtype=float)
    if t.size >= 2:
        g = np.diff(t)
        out[f"{prefix}_gap_mean"] = float(np.mean(g))
        out[f"{prefix}_gap_std"] = float(np.std(g))
        out[f"{prefix}_gap_max"] = float(np.max(g))
    else:
        out[f"{prefix}_gap_mean"] = out[f"{prefix}_gap_std"] = out[f"{prefix}_gap_max"] = 0.0
    for k in ("gap_mean", "gap_std", "gap_max"):
        LAYER[f"{prefix}_{k}"] = layer


def _corr(xs, ys):
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    if x.size < 3 or np.std(x) == 0 or np.std(y) == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _asof_pairs(a_list, b_list, tol=3.0):
    """Nearest-timestamp pairing of two (ts,val) sequences within tol seconds."""
    b = [(t, v) for t, v in b_list if t is not None]
    b.sort()
    bt = np.asarray([t for t, _ in b])
    xs, ys = [], []
    for t, v in a_list:
        if t is None or not b:
            continue
        idx = int(np.argmin(np.abs(bt - t)))
        if abs(bt[idx] - t) <= tol:
            xs.append(v)
            ys.append(b[idx][1])
    return xs, ys


def build_feature_row(streams, ocpp_frames, window):
    """Compute the A+B feature dict for one session.

    streams: dict from parse_mqtt_streams (already sliced to this session)
    ocpp_frames: list of OCPP frames for this session's txid (already this session)
    window: (t_start, t_end_or_None) session window in epoch seconds
    """
    out = {}
    pm = streams["pm"]
    iso = streams["iso"]
    soc = streams["soc"]
    sev = streams["sev"]
    v2g = streams["v2g"]

    # ---- (A) value series from DC powermeter ----
    _stats([p[1] for p in pm], "pm_current", out)
    _stats([p[2] for p in pm], "pm_voltage", out)
    _stats([p[3] for p in pm], "pm_power", out)
    _stats([p[4] for p in pm], "pm_energy", out)
    _stats([s[1] for s in soc], "soc", out)

    # ---- (A) ISO present values + cross-source correlation ----
    _stats([s[1] for s in iso], "iso_current", out)
    _stats([s[1] for s in iso if True], "iso_voltage", out) if False else None
    _stats([s[2] for s in iso], "iso_voltage", out)
    xi, xp = _asof_pairs([(t, v) for (t, v, _) in
                          [(a[0], a[1], a[2]) for a in iso]],
                         [(p[0], p[1]) for p in pm])
    out["corr_isoI_pmI"] = _corr(xi, xp); LAYER["corr_isoI_pmI"] = "A"
    yi, yp = _asof_pairs([(a[0], a[2]) for a in iso], [(p[0], p[2]) for p in pm])
    out["corr_isoV_pmV"] = _corr(yi, yp); LAYER["corr_isoV_pmV"] = "A"

    # OCPP MeterValue current series (Current.Import) + corr vs powermeter
    ocpp_cur = []  # (ts, value)
    ocpp_volt = []
    mv_ts_all = []
    for fr in ocpp_frames:
        for (mts, vals, ctx) in fr["meters"]:
            if mts is not None:
                mv_ts_all.append(mts)
            if "Current.Import" in vals:
                ocpp_cur.append((mts, vals["Current.Import"]))
            if "Voltage" in vals:
                ocpp_volt.append((mts, vals["Voltage"]))
    _stats([v for _, v in ocpp_cur], "ocpp_current", out)
    oc_x, oc_p = _asof_pairs(ocpp_cur, [(p[0], p[1]) for p in pm])
    out["corr_ocppI_pmI"] = _corr(oc_x, oc_p); LAYER["corr_ocppI_pmI"] = "A"

    # ---- (A) timing: inter-message gaps, periodicity, ISO->OCPP delay ----
    _gap_stats([p[0] for p in pm], "pm", out)
    _gap_stats(mv_ts_all, "ocpp_mv", out)          # MeterValues periodicity (A view)
    # ISO->OCPP transition delay: session_event ChargingStarted -> first OCPP
    # frame whose charging_state == 'Charging'
    cs_start = next((t for (t, e) in sev if e == "ChargingStarted" and t is not None), None)
    ocpp_charging = next((fr["ts"] for fr in ocpp_frames
                          if fr["charging_state"] == "Charging" and fr["ts"] is not None), None)
    if cs_start is not None and ocpp_charging is not None:
        out["iso_to_ocpp_charge_delay"] = float(ocpp_charging - cs_start)
    else:
        out["iso_to_ocpp_charge_delay"] = 0.0
    LAYER["iso_to_ocpp_charge_delay"] = "A"

    # ---- (A) structure counts ----
    out["n_pm"] = float(len(pm)); LAYER["n_pm"] = "A"
    out["n_iso"] = float(len(iso)); LAYER["n_iso"] = "A"
    out["n_soc"] = float(len(soc)); LAYER["n_soc"] = "A"
    out["n_sev"] = float(len(sev)); LAYER["n_sev"] = "A"
    out["n_v2g"] = float(len(v2g)); LAYER["n_v2g"] = "A"
    out["n_ocpp_events"] = float(len(ocpp_frames)); LAYER["n_ocpp_events"] = "A"
    out["n_ocpp_metervalues"] = float(len(mv_ts_all)); LAYER["n_ocpp_metervalues"] = "A"
    out["n_sev_types"] = float(len(set(e for _, e in sev))); LAYER["n_sev_types"] = "A"
    out["n_v2g_types"] = float(len(set(v2g))); LAYER["n_v2g_types"] = "A"
    out["seq_len_total"] = float(len(pm) + len(iso) + len(soc) + len(sev) + len(v2g) + len(ocpp_frames))
    LAYER["seq_len_total"] = "A"

    # ---- (B) rule-continuous (NO 0/1 verdicts) ----
    # RV04: ISO current / OCPP current ratio (steady, current>0.5A)
    xi2, xo2 = _asof_pairs([(a[0], a[1]) for a in iso], ocpp_cur)
    ratios = [a / b for a, b in zip(xi2, xo2) if b and abs(b) > 0.5]
    out["rv04_iso_ocpp_ratio_med"] = float(np.median(ratios)) if ratios else 0.0
    out["rv04_iso_ocpp_ratio_std"] = float(np.std(ratios)) if ratios else 0.0
    LAYER["rv04_iso_ocpp_ratio_med"] = "B"; LAYER["rv04_iso_ocpp_ratio_std"] = "B"

    # RT05: OCPP MeterValues gap distribution (seconds)
    _gap_stats(mv_ts_all, "rt05_mv", out, layer="B")

    # RT07: number of 'Ended' events + residual messages after last Ended
    ended_ts = [fr["ts"] for fr in ocpp_frames if fr["event"] == "Ended" and fr["ts"] is not None]
    out["rt07_ended_count"] = float(len(ended_ts)); LAYER["rt07_ended_count"] = "B"
    if ended_ts:
        last_end = max(ended_ts)
        resid = sum(1 for p in pm if p[0] is not None and p[0] > last_end + 1.0)
        resid += sum(1 for fr in ocpp_frames if fr["ts"] is not None and fr["ts"] > last_end + 1.0)
        # normalize by session powermeter count so it's a fraction, not a raw batch-size proxy
        out["rt07_residual_after_end"] = float(resid)
        out["rt07_residual_frac"] = float(resid / len(pm)) if pm else 0.0
    else:
        out["rt07_residual_after_end"] = 0.0
        out["rt07_residual_frac"] = 0.0
    LAYER["rt07_residual_after_end"] = "B"; LAYER["rt07_residual_frac"] = "B"

    # RT09: same-idToken concurrent active-transaction count (filled by caller,
    # which has cross-session context); default 0 here.
    out["rt09_concurrent_same_token"] = 0.0
    LAYER["rt09_concurrent_same_token"] = "B"

    return out


# ----------------------------------------------------------------------------
# per-source session assembly

def _read_lines(path):
    with open(path, errors="replace") as f:
        return f.readlines()


def assemble_v2():
    """Yield (meta_dict, streams, ocpp_frames, window) per v2 session."""
    meta_rows = {r["session_id"]: r for r in csv.DictReader(open(V2_META))}
    csms_lines = _read_lines(V2_CSMS)
    ocpp_all = ocpp_events_by_txid(csms_lines)
    for path in sorted(glob.glob(os.path.join(V2_DIR, "normal_v2_*.log"))):
        lines = _read_lines(path)
        # this session's OCPP txid from its own ocpp_transaction_event topic
        txid = None
        for ln in lines:
            if OCPP_TE_MQTT in ln:
                m = re.search(r'"transaction_id":"([^"]+)"', ln)
                if m:
                    txid = m.group(1)
                    break
        frames = ocpp_all.get(txid, [])
        streams = parse_mqtt_streams(lines)
        base = os.path.basename(path)
        sid = base.split("_I")[0].replace("normal_v2_", "v2_")  # e.g. v2_001
        m2 = re.search(r"(nv2_\d+_[0-9a-f]+)", base)
        meta_key = m2.group(1) if m2 else None
        mrow = meta_rows.get(meta_key, {})
        meta = {"session_id": "v2_%s" % base.split("_")[2], "batch": "v2",
                "label": 0, "attack_type": "normal",
                "id_token": mrow.get("id_token", ""), "orig_txid": txid or "",
                "stop_reason": mrow.get("stop_reason", "")}
        pm_ts = [p[0] for p in streams["pm"] if p[0] is not None]
        window = (min(pm_ts) if pm_ts else None, max(pm_ts) if pm_ts else None)
        yield meta, streams, frames, window


def _sessions_from_multisession_file(path, txid_whitelist=None):
    """For v0 round / A4 master: split into per-session (txid) windows and slice
    MQTT streams by [start_i, start_{i+1}) sequential windows."""
    lines = _read_lines(path)
    ocpp_all = ocpp_events_by_txid(lines)
    # session start = first frame ts per txid
    starts = {}
    for txid, frames in ocpp_all.items():
        if txid_whitelist is not None and txid not in txid_whitelist:
            continue
        t0 = next((fr["ts"] for fr in frames if fr["ts"] is not None), None)
        if t0 is not None:
            starts[txid] = t0
    ordered = sorted(starts.items(), key=lambda kv: kv[1])
    # sequential windows
    windows = {}
    for i, (txid, t0) in enumerate(ordered):
        t1 = ordered[i + 1][1] if i + 1 < len(ordered) else None
        windows[txid] = (t0, t1)
    # pre-parse all mqtt with a carried timestamp, tagging each record's ts
    def in_window(ts, w):
        if ts is None:
            return False
        t0, t1 = w
        return ts >= t0 - 1.0 and (t1 is None or ts < t1)

    all_streams = parse_mqtt_streams(lines)
    result = []
    for txid, w in windows.items():
        s = {
            "pm": [r for r in all_streams["pm"] if in_window(r[0], w)],
            "iso": [r for r in all_streams["iso"] if in_window(r[0], w)],
            "soc": [r for r in all_streams["soc"] if in_window(r[0], w)],
            "sev": [r for r in all_streams["sev"] if in_window(r[0], w)],
            # v2g has no ts; approximate by proportional split is unreliable, so
            # attribute none (kept 0) - v2g counts are not used for v0/A4 slicing.
            "v2g": [],
        }
        result.append((txid, ocpp_all[txid], s, w))
    return result


def assemble_v0():
    meta_rows = {r["orig_txid"]: r for r in csv.DictReader(open(V0_META))}
    for path in sorted(glob.glob(V0_GLOB)):
        for txid, frames, streams, window in _sessions_from_multisession_file(path):
            mrow = meta_rows.get(txid, {})
            idt = frames[0].get("id_token") if frames else None
            meta = {"session_id": mrow.get("session_id", "v0_?"), "batch": "v0",
                    "label": 0, "attack_type": "normal",
                    "id_token": idt or mrow.get("id_token", ""),
                    "orig_txid": txid, "stop_reason": mrow.get("stop_reason", "")}
            yield meta, streams, frames, window


def assemble_a4():
    """Iterates ALL attack_A4_*.log files (was hardcoded to the single
    2026-08-11 file - see git history / Phase-1 investigation for why the
    2026-08-20 batch, 12 sessions, was silently excluded from every prior
    run). Same multi-file-loop shape as assemble_v0() above: each file is
    windowed independently via _sessions_from_multisession_file (its own
    Started-marker boundaries), txid_whitelist still scopes to labels.csv's
    32 known-injected txids across both dates. `batch` is tagged by source
    date (not a single "a4" constant anymore) so a genuine attack-side
    Leave-One-Batch-Out (2026-08-11 n=20 vs 2026-08-20 n=12) becomes
    possible - previously impossible since all 20 attack sessions were one
    undifferentiated batch."""
    labels = {r["session_id"]: r for r in csv.DictReader(open(A4_LABELS))}
    wl = set(labels.keys())
    for path in sorted(glob.glob(A4_LOG_GLOB)):
        base = os.path.basename(path)
        if "20260811" in base:
            batch_tag = "a4_20260811"
        elif "20260820" in base:
            batch_tag = "a4_20260820"
        else:
            batch_tag = "a4_other"
        for txid, frames, streams, window in _sessions_from_multisession_file(path, txid_whitelist=wl):
            lab = labels.get(txid, {})
            idt = frames[0].get("id_token") if frames else None
            meta = {"session_id": "a4_%s" % txid[:8], "batch": batch_tag,
                    "label": 1, "attack_type": lab.get("attack_type", "A4"),
                    "id_token": idt or "", "orig_txid": txid,
                    "stop_reason": ""}
            yield meta, streams, frames, window


# ----------------------------------------------------------------------------
# top-level build

def build_all():
    rows = []       # feature dicts
    metas = []      # meta dicts
    # collect for RT09 cross-session (per batch): (batch, idToken, start, end)
    spans = []
    raw = []
    for gen in (assemble_v0(), assemble_v2(), assemble_a4()):
        for meta, streams, frames, window in gen:
            raw.append((meta, streams, frames, window))
            spans.append((meta["batch"], meta.get("id_token", ""), window))

    for idx, (meta, streams, frames, window) in enumerate(raw):
        feats = build_feature_row(streams, frames, window)
        # RT09: concurrent active transactions with the SAME idToken in same batch
        b, tok, (t0, t1) = spans[idx]
        t1e = t1 if t1 is not None else (t0 + 1e9 if t0 is not None else None)
        conc = 0
        if tok and t0 is not None:
            for jdx, (b2, tok2, (u0, u1)) in enumerate(spans):
                if jdx == idx or b2 != b or tok2 != tok or u0 is None:
                    continue
                u1e = u1 if u1 is not None else (u0 + 1e9)
                if u0 < t1e and t0 < u1e:  # overlap
                    conc += 1
        feats["rt09_concurrent_same_token"] = float(conc)
        rows.append(feats)
        metas.append(meta)
    return rows, metas


def feature_layers():
    return dict(LAYER)


def main():
    rows, metas = build_all()
    feat_names = sorted(rows[0].keys())
    # sanity: identical dimension across all sessions
    dims = {len(r) for r in rows}
    assert len(dims) == 1, f"feature dimension mismatch: {dims}"

    os.makedirs(results_dir("A3-ST-MB"), exist_ok=True)
    out_dir = results_dir("A3-ST-MB")
    fx = os.path.join(out_dir, "features.csv")
    mx = os.path.join(out_dir, "meta.csv")
    with open(fx, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["session_id"] + feat_names)
        for meta, r in zip(metas, rows):
            w.writerow([meta["session_id"]] + [r[k] for k in feat_names])
    meta_cols = ["session_id", "batch", "label", "attack_type", "id_token",
                 "orig_txid", "stop_reason"]
    with open(mx, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=meta_cols)
        w.writeheader()
        for meta in metas:
            w.writerow({k: meta.get(k, "") for k in meta_cols})

    layers = feature_layers()
    ca = sum(1 for n in feat_names if layers.get(n) == "A")
    cb = sum(1 for n in feat_names if layers.get(n) == "B")
    from collections import Counter as C
    print("sessions:", len(rows), "| features:", len(feat_names),
          "| batches:", dict(C(m["batch"] for m in metas)),
          "| labels:", dict(C(m["label"] for m in metas)))
    print("feature layers: A=%d, B=%d, C=0 (excluded)" % (ca, cb))
    print("wrote", fx, "and", mx)


if __name__ == "__main__":
    main()
