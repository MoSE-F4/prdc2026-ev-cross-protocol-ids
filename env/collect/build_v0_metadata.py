#!/usr/bin/env python3
"""Build the v0 (20260811, 90-session) metadata CSV to match the v2 schema.

READ-ONLY on the source logs (normal_20260811_*.log). Every non-constant value
is parsed directly from OCPP TransactionEvent payloads - nothing is guessed:
  - id_token   <- TransactionEvent(Started).idToken.idToken  (missing -> 'unknown')
  - stop_reason<- TransactionEvent(Ended).transactionInfo.stoppedReason
  - start_time <- TransactionEvent(Started).timestamp   (payload ISO8601)
  - end_time   <- TransactionEvent(Ended).timestamp     (payload ISO8601)
Constants (per config-sil-dc-ocpp201.yaml / collection design):
  - target_current_A = 20, target_voltage_V = 400, session length 180s
  - initial_soc = 30.0  (config soc:30, confirmed uniform in reconnaissance)
  - target_soc = ''(null): v0 used time-based stop, there is no target-SoC concept
Sessions are numbered v0_001..v0_090 in chronological start_time order; the
original OCPP transactionId is preserved in orig_txid for back-tracing.
"""
import csv, glob, json, os

SRC_GLOB = "/workspace/data/normal_20260811_*.log"
OUT = "/workspace/data/normal_20260811_metadata.csv"

TARGET_CURRENT_A = 20
TARGET_VOLTAGE_V = 400
INITIAL_SOC = 30.0
NOTES = "v0 time-based stop (180s), no target SoC"

MARK = '"TransactionEvent",'


def parse_te(line):
    i = line.find(MARK)
    if i < 0:
        return None
    pl = line[i + len(MARK):].rstrip()
    if pl.endswith("]"):
        pl = pl[:-1]
    try:
        return json.loads(pl)
    except Exception:
        return None


sessions = {}  # txid -> dict
for path in sorted(glob.glob(SRC_GLOB)):
    src = os.path.basename(path)
    with open(path, errors="replace") as f:
        for line in f:
            if MARK not in line:
                continue
            te = parse_te(line)
            if not te:
                continue
            et = te.get("eventType")
            ti = te.get("transactionInfo", {}) or {}
            txid = ti.get("transactionId")
            if not txid:
                continue
            s = sessions.setdefault(txid, {"src": src, "start_time": None,
                                           "end_time": None, "id_token": None,
                                           "stop_reason": None})
            if et == "Started" and s["start_time"] is None:
                s["start_time"] = te.get("timestamp")
                idt = te.get("idToken") or {}
                s["id_token"] = idt.get("idToken")  # None if absent
            elif et == "Ended" and s["end_time"] is None:
                s["end_time"] = te.get("timestamp")
                s["stop_reason"] = ti.get("stoppedReason")

# chronological order by parsed start_time
ordered = sorted(sessions.items(), key=lambda kv: (kv[1]["start_time"] or ""))

fields = ["session_id", "orig_txid", "target_current_A", "target_voltage_V",
          "id_token", "stop_reason", "initial_soc", "target_soc",
          "start_time", "end_time", "notes"]
rows = []
for i, (txid, s) in enumerate(ordered, start=1):
    rows.append({
        "session_id": "v0_%03d" % i,
        "orig_txid": txid,
        "target_current_A": TARGET_CURRENT_A,
        "target_voltage_V": TARGET_VOLTAGE_V,
        "id_token": s["id_token"] if s["id_token"] else "unknown",
        "stop_reason": s["stop_reason"] if s["stop_reason"] else "unknown",
        "initial_soc": INITIAL_SOC,
        "target_soc": "",  # null: no target-SoC concept in v0
        "start_time": s["start_time"] or "",
        "end_time": s["end_time"] or "",
        "notes": NOTES,
    })

with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
try:
    os.chown(OUT, 1003, 1003)
except Exception:
    pass

# ---- summary to stdout ----
from collections import Counter
print("wrote %d rows -> %s" % (len(rows), OUT))
print("id_token   :", dict(Counter(r["id_token"] for r in rows)))
print("stop_reason:", dict(Counter(r["stop_reason"] for r in rows)))
print("initial_soc:", dict(Counter(r["initial_soc"] for r in rows)))
print("target_soc non-empty count:", sum(1 for r in rows if r["target_soc"] != ""))
missing_start = sum(1 for r in rows if not r["start_time"])
missing_end = sum(1 for r in rows if not r["end_time"])
print("rows missing start_time:", missing_start, "| missing end_time:", missing_end)
print("unknown id_token rows:")
for r in rows:
    if r["id_token"] == "unknown":
        print("   ", r["session_id"], r["orig_txid"], "start=", r["start_time"])
