#!/usr/bin/env python3
"""
RT09 - A2 session hijacking (idToken reuse) checker.

A2-specific rule checker, counterpart of A4's rv_rt_verify.py / rt01_04_08_verify.py.
It is a "relational" rule, a different family from RT01-RT08 (timing) and RV01-RV07 (value),
so it gets the new number RT09 (no clash with existing RT/RV numbers).

Rule (RT09):
    For the same idToken, if the active intervals (TransactionEvent eventType=Started time
    ~ eventType=Ended time) of different transaction_ids (= different charging
    stations) overlap in time, it is a violation (HIJACK).
    Normally one token cannot start charging at two places at once, so
    there should be no overlap (CLEAN).

Data source and field paths (fixed against the A2_Attack branch):
    csms_ocpp201.py uses the ChargePoint base class of the python-ocpp library,
    which logs each received CALL message
        "<cp_id>: receive message [2,\"<msg-uuid>\",\"<Action>\",<payload>]"
    in this form (example log line: measured in this lab's earlier A4 collection,
        "2026-08-11 16:09:06,294 [CSMS] cp001: receive message
         [2,\"86b19f98-...\",\"TransactionEvent\",
          {\"eventType\":\"Started\",\"evse\":{...},
           \"idToken\":{\"idToken\":\"VALID1\",\"type\":\"ISO14443\"},
           \"transactionInfo\":{\"transactionId\":\"...\"},
           \"timestamp\":\"...\"}]"
    same format - this line is written automatically by the python-ocpp library,
    not by a logging.info() call in csms_ocpp201.py itself).

    Mapping between the call.TransactionEvent(...) built by send_transaction_event()
    in attack_session_hijack.py (Python snake_case) and the OCPP 2.0.1
    JSON schema (wire camelCase):
        event_type          -> payload["eventType"]            (Started/Updated/Ended)
        timestamp            -> payload["timestamp"]             (ISO8601, top-level)
        transaction_info.transaction_id -> payload["transactionInfo"]["transactionId"]
        transaction_info.charging_state -> payload["transactionInfo"].get("chargingState")
        id_token.id_token    -> payload["idToken"]["idToken"]
    charging_station_id (=cp_id) is not in the TransactionEventRequest payload
    (in OCPP 2.0.1 the CS is identified by the WebSocket connection itself).
    Instead it is parsed from the "<cp_id>: receive message" prefix of the python-ocpp log line
    (csms_ocpp201.py's on_connect() creates
    ChargePoint(cp_id, websocket) -> this cp_id is printed as the logger prefix).

    Note: this repository (A2_Attack) has no real csms.log sample yet
    (Attack_data/sample_data is an empty placeholder). The field paths above were
    fixed from two sources: (a) the actual sending code in attack_session_hijack.py and
    (b) measured samples from this lab's existing A4 csms logs, produced by the same
        python-ocpp/csms_ocpp201.py family of code.
    When a real A2 csms.log exists, pass it with --csms-log
    to check it directly; if parsing breaks, first check which of these two sources
    differs from the real log.

Output: ~/EV-IDS/Attack/A2/data/rt09_hijack_verification_result.csv
    (if data/ is root-owned and not writable, it is saved directly under Attack/A2/
     and a sudo command to move it is printed)
    Columns: id_token, txid_a, txid_b, cp_a, cp_b, overlap_start, overlap_end,
          overlap_sec, verdict(HIJACK/CLEAN)
"""
import argparse
import csv
import itertools
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CSMS_LOG = "/tmp/csms.log"
OUT_REL = Path("data") / "rt09_hijack_verification_result.csv"
OUT_FALLBACK = SCRIPT_DIR / "rt09_hijack_verification_result.csv"

# "<cp_id>: receive message [2,"<uuid>","<Action>",<payload...>]"
# Format written by python-ocpp's ChargePoint._handle_call and similar. From the whole line,
# only cp_id and action are extracted first; the payload is extracted separately with find/rstrip
# (the payload has nested brackets/braces, so capturing it whole with one regex
#  breaks easily - same approach as in A4 rv_rt_verify.py).
CP_PREFIX_RE = re.compile(r'\]\s*(?P<cp_id>\S[^:]*):\s*(?:send|receive) message\s*\[2,')


def parse_transaction_event_line(line: str):
    """Parse a TransactionEvent CALL from one line. Otherwise None."""
    if '"TransactionEvent",' not in line:
        return None
    if "receive message" not in line:
        # A send message going CSMS -> CP is not a TransactionEvent CALL but a
        # CALLRESULT([3,...]), so it has no action name. Skipped defensively.
        return None

    m = CP_PREFIX_RE.search(line)
    cp_id = m.group("cp_id").strip() if m else None

    i = line.find('"TransactionEvent",')
    payload_str = line[i + len('"TransactionEvent",'):].rstrip()
    if payload_str.endswith("]"):
        payload_str = payload_str[:-1]
    import json
    try:
        payload = json.loads(payload_str)
    except Exception:
        return None

    event_type = payload.get("eventType")
    ts_raw = payload.get("timestamp")
    tx_id = payload.get("transactionInfo", {}).get("transactionId")
    id_token = payload.get("idToken", {}).get("idToken") if payload.get("idToken") else None
    # id_token is not required here: the Ended (sometimes Updated) that real EVerest OCPP201
    # sends carries no idToken (in OCPP 2.0.1 the authorization token only has to be sent in
    # Started, with no duty to resend). Dropping it here would make a normal session's
    # Ended disappear entirely so it looks like an "unfinished transaction", and the
    # open-transaction handling in build_intervals (close at last_seen_ts) would flag even
    # normal-normal pairs as mass false alarms (HIJACK) - that was a bug. id_token is filled in
    # later in build_intervals from other records of the same transaction_id (mainly Started).
    if not (event_type and ts_raw and tx_id):
        return None

    try:
        ts = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
    except Exception:
        return None

    return {
        "cp_id": cp_id,
        "event_type": event_type,
        "timestamp": ts,
        "transaction_id": tx_id,
        "id_token": id_token,
    }


def parse_csms_log(path: Path):
    """Extract all TransactionEvent records from a csms log file."""
    records = []
    with open(path, "r", errors="replace") as f:
        for line in f:
            rec = parse_transaction_event_line(line)
            if rec:
                records.append(rec)
    return records


def build_intervals(records):
    """records -> {id_token: {transaction_id: {"start", "end", "cp_id"}}}

    Opens an interval at Started and closes it at Ended. If no Ended is seen,
    it is closed at the last timestamp observed in this log (instruction 2-b).

    [bug fix] id_token is no longer filtered at the parser stage (see above), so
    if any record with the same transaction_id carries an id_token,
    that token is assigned afterwards to the whole transaction_id (Started/Updated/Ended).
    Only when no id_token is ever observed for a transaction_id
    (only the truly undecidable case) is it excluded from comparison - such a case is
    just a fragmented record with neither a normal Started nor Ended, which cannot
    be used for RT09 in the first place.
    """
    if not records:
        return {}
    last_seen_ts = max(r["timestamp"] for r in records)

    # 1) fix the transaction_id -> id_token mapping first (if any record carries a token,
    #    use it. Started usually carries the token, but scan all records
    #    defensively)
    tx_token = {}
    for r in records:
        if r["id_token"] and r["transaction_id"] not in tx_token:
            tx_token[r["transaction_id"]] = r["id_token"]

    skipped_no_token = set()
    by_token = {}
    for r in records:
        tx = r["transaction_id"]
        tok = tx_token.get(tx)
        if tok is None:
            skipped_no_token.add(tx)
            continue
        slot = by_token.setdefault(tok, {}).setdefault(
            tx, {"start": None, "end": None, "cp_id": r["cp_id"], "ended": False}
        )
        if r["cp_id"] and not slot["cp_id"]:
            slot["cp_id"] = r["cp_id"]
        if r["event_type"] == "Started":
            if slot["start"] is None or r["timestamp"] < slot["start"]:
                slot["start"] = r["timestamp"]
        elif r["event_type"] == "Ended":
            slot["end"] = r["timestamp"]
            slot["ended"] = True
        # Updated does not affect interval boundaries (instruction 2-b)

    if skipped_no_token:
        print(f"[RT09] warning: {len(skipped_no_token)} transaction_id(s) have "
              f"no idToken in any record, so no token can be assigned - excluded from comparison: "
              f"{sorted(skipped_no_token)[:5]}{'...' if len(skipped_no_token) > 5 else ''}")

    # A transaction with only Updated/Ended and no Started gets its start set to that
    # transaction's first observed time (defensive handling, e.g. truncated logs).
    for tok, txs in by_token.items():
        for tx, slot in txs.items():
            if slot["start"] is None:
                same_tx_ts = [r["timestamp"] for r in records if r["transaction_id"] == tx]
                slot["start"] = min(same_tx_ts) if same_tx_ts else last_seen_ts
            if slot["end"] is None:
                slot["end"] = last_seen_ts  # open -> close at the last log time

    return by_token


def intervals_overlap(start_a, end_a, start_b, end_b):
    """Exactly the definition in instruction 2-c: start_A < end_B AND start_B < end_A."""
    return start_a < end_b and start_b < end_a


def evaluate(by_token):
    """For every (id_token, txid pair), decide overlap and return a list of rows.
    HIJACK/CLEAN are both kept as rows (for auditing), so it is transparent
    which pairs were checked."""
    rows = []
    for tok, txs in by_token.items():
        tx_ids = sorted(txs.keys())
        if len(tx_ids) < 2:
            continue
        for txid_a, txid_b in itertools.combinations(tx_ids, 2):
            a, b = txs[txid_a], txs[txid_b]
            overlap = intervals_overlap(a["start"], a["end"], b["start"], b["end"])
            if overlap:
                ov_start = max(a["start"], b["start"])
                ov_end = min(a["end"], b["end"])
                ov_sec = (ov_end - ov_start).total_seconds()
                verdict = "HIJACK"
            else:
                ov_start, ov_end, ov_sec = "", "", ""
                verdict = "CLEAN"
            rows.append({
                "id_token": tok,
                "txid_a": txid_a,
                "txid_b": txid_b,
                "cp_a": a["cp_id"] or "",
                "cp_b": b["cp_id"] or "",
                "overlap_start": ov_start.isoformat() if ov_start != "" else "",
                "overlap_end": ov_end.isoformat() if ov_end != "" else "",
                "overlap_sec": round(ov_sec, 3) if ov_sec != "" else "",
                "verdict": verdict,
            })
    return rows


CSV_FIELDS = ["id_token", "txid_a", "txid_b", "cp_a", "cp_b",
              "overlap_start", "overlap_end", "overlap_sec", "verdict"]


def write_csv(rows, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def resolve_output_path(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    preferred = SCRIPT_DIR / OUT_REL
    try:
        preferred.parent.mkdir(parents=True, exist_ok=True)
        probe = preferred.parent / ".write_test"
        probe.touch()
        probe.unlink()
        return preferred
    except (PermissionError, OSError):
        return OUT_FALLBACK


# ============================================================
# self-test (instruction 4)
# ============================================================
def _mk_ts(s):
    return datetime.fromisoformat(s)


def run_self_test():
    print("=" * 70)
    print("RT09 self-test")
    print("=" * 70)

    # case 1 (HIJACK): same token VALID1, txid A/B intervals overlap
    #   A: 10:00:00 ~ 10:00:10   B: 10:00:05 ~ 10:00:20  -> overlap [10:00:05,10:00:10]
    by_token_hijack = {
        "VALID1": {
            "txA": {"start": _mk_ts("2026-01-01T10:00:00+00:00"),
                     "end":   _mk_ts("2026-01-01T10:00:10+00:00"), "cp_id": "cp_normal_01"},
            "txB": {"start": _mk_ts("2026-01-01T10:00:05+00:00"),
                     "end":   _mk_ts("2026-01-01T10:00:20+00:00"), "cp_id": "cp_attacker_001"},
        }
    }
    rows_hijack = evaluate(by_token_hijack)
    assert len(rows_hijack) == 1, f"HIJACK case: expected 1 row, got {len(rows_hijack)}"
    r = rows_hijack[0]
    assert r["verdict"] == "HIJACK", f"HIJACK case: expected verdict=HIJACK, got {r['verdict']}"
    assert r["overlap_sec"] == 5.0, f"HIJACK case: expected overlap_sec=5.0, got {r['overlap_sec']}"
    print("case 1 (HIJACK, overlap) PASS:", r)

    # case 2 (CLEAN): same token, txid A/B intervals are sequential (no overlap)
    #   A: 10:00:00 ~ 10:00:10   B: 10:00:15 ~ 10:00:25  -> gap 5s, no overlap
    by_token_clean = {
        "VALID1": {
            "txA": {"start": _mk_ts("2026-01-01T10:00:00+00:00"),
                     "end":   _mk_ts("2026-01-01T10:00:10+00:00"), "cp_id": "cp_normal_01"},
            "txB": {"start": _mk_ts("2026-01-01T10:00:15+00:00"),
                     "end":   _mk_ts("2026-01-01T10:00:25+00:00"), "cp_id": "cp_normal_02"},
        }
    }
    rows_clean = evaluate(by_token_clean)
    assert len(rows_clean) == 1, f"CLEAN case: expected 1 row, got {len(rows_clean)}"
    r = rows_clean[0]
    assert r["verdict"] == "CLEAN", f"CLEAN case: expected verdict=CLEAN, got {r['verdict']}"
    assert r["overlap_sec"] == "", f"CLEAN case: expected empty overlap_sec, got {r['overlap_sec']}"
    print("case 2 (CLEAN, sequential) PASS:", r)

    # boundary case: intervals only touch exactly, no overlap (endA == startB) -> CLEAN
    #   all inequalities in the instruction are strict (<), so touching endpoints is not an overlap
    by_token_touch = {
        "VALID1": {
            "txA": {"start": _mk_ts("2026-01-01T10:00:00+00:00"),
                     "end":   _mk_ts("2026-01-01T10:00:10+00:00"), "cp_id": "cp_1"},
            "txB": {"start": _mk_ts("2026-01-01T10:00:10+00:00"),
                     "end":   _mk_ts("2026-01-01T10:00:20+00:00"), "cp_id": "cp_2"},
        }
    }
    r = evaluate(by_token_touch)[0]
    assert r["verdict"] == "CLEAN", f"boundary-touch case: expected CLEAN, got {r['verdict']}"
    print("boundary case (endpoints touch, no overlap) PASS:", r)

    # different idTokens are not compared at all (grouping already separates them)
    by_token_diff = {
        "VALID1": {"txA": {"start": _mk_ts("2026-01-01T10:00:00+00:00"),
                             "end": _mk_ts("2026-01-01T10:00:10+00:00"), "cp_id": "cp_1"}},
        "VALID2": {"txB": {"start": _mk_ts("2026-01-01T10:00:00+00:00"),
                             "end": _mk_ts("2026-01-01T10:00:10+00:00"), "cp_id": "cp_2"}},
    }
    rows_diff = evaluate(by_token_diff)
    assert len(rows_diff) == 0, "different idTokens must not form a pair at all"
    print("cross-token case (not compared) PASS: rows=0")

    print("=" * 70)
    print("RT09 self-test: all PASS (4/4)")
    print("=" * 70)


def main():
    ap = argparse.ArgumentParser(description="RT09 A2 session hijacking (concurrent active transactions) checker")
    ap.add_argument("--csms-log", default=DEFAULT_CSMS_LOG, help="path to the csms_ocpp201.py output log")
    ap.add_argument("--output", default=None, help="output CSV path (default: Attack/A2/data/, else Attack/A2/)")
    ap.add_argument("--skip-self-test", action="store_true")
    args = ap.parse_args()

    if not args.skip_self_test:
        run_self_test()

    log_path = Path(args.csms_log)
    if not log_path.exists():
        print()
        print(f"[RT09] no csms log: {log_path} - reporting as waiting for real data.")
        print("[RT09] rule logic is verified by the self-test alone. When a real csms.log exists:")
        print(f"       python3 {Path(__file__).name} --csms-log <path>")
        print("       rerun with that to produce the CSV.")
        sys.exit(0)

    records = parse_csms_log(log_path)
    print(f"[RT09] {log_path}: parsed {len(records)} TransactionEvent records")
    if not records:
        print("[RT09] 0 TransactionEvent records. The log format may differ from what is expected"
              " (see the parsing notes in the docstring).")
        sys.exit(1)

    by_token = build_intervals(records)
    n_tokens_multi = sum(1 for txs in by_token.values() if len(txs) >= 2)
    print(f"[RT09] {len(by_token)} idTokens, of which {n_tokens_multi} have 2+ transactions (compared)")

    rows = evaluate(by_token)
    out_path = resolve_output_path(args.output)
    write_csv(rows, out_path)

    n_hijack = sum(1 for r in rows if r["verdict"] == "HIJACK")
    n_clean = sum(1 for r in rows if r["verdict"] == "CLEAN")
    print(f"[RT09] {len(rows)} pairs checked -> HIJACK {n_hijack} / CLEAN {n_clean}")
    print(f"[RT09] saved: {out_path}")
    if out_path == OUT_FALLBACK:
        print("[RT09] no write permission on data/, saved to Attack/A2/ instead.")
        print("       to move it to data/:")
        print(f"       sudo install -o $(whoami) -g $(whoami) -m 644 {out_path} "
              f"{SCRIPT_DIR / OUT_REL}")


if __name__ == "__main__":
    main()
