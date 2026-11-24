#!/usr/bin/env python3
"""Post-collection summary for the v2 multi-axis normal-data sweep.

Reads <OUT_DIR>/session_metadata.csv and reports:
  - per-axis distributions (current, id_token, stop_reason, SoC)
  - cross-tabs between current and each of the other 3 axes, to check that
    the independent-shuffle design actually avoided concentration
  - completeness check (row count vs expected, all 8 required columns filled)
  - -F per-line timestamp presence check on each session log (first line
    after the # EVIDS_META header must start with an ISO8601 timestamp)

Usage: python3 scripts/summarize_sweep_v2.py <OUT_DIR> [--expected N]
"""
import argparse, csv, glob, os, re, sys
from collections import Counter, defaultdict

REQUIRED_COLS = ["session_id", "target_current_A", "id_token", "stop_reason",
                  "initial_soc", "target_soc", "start_time", "end_time"]
TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")


def crosstab(rows, a, b):
    ct = defaultdict(lambda: defaultdict(int))
    for r in rows:
        ct[r[a]][r[b]] += 1
    keys_b = sorted({r[b] for r in rows})
    keys_a = sorted(ct, key=lambda x: (len(x), x))
    print("  %-12s" % a + "".join("%12s" % k for k in keys_b))
    for ka in keys_a:
        print("  %-12s" % ka + "".join("%12d" % ct[ka].get(k, 0) for k in keys_b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--expected", type=int, default=75)
    args = ap.parse_args()

    meta_path = os.path.join(args.out_dir, "session_metadata.csv")
    if not os.path.exists(meta_path):
        sys.exit("ERROR: not found: %s" % meta_path)

    rows = list(csv.DictReader(open(meta_path)))
    print("=" * 72)
    print("EVIDS normal-data sweep v2 summary")
    print("out_dir :", args.out_dir)
    print("metadata:", meta_path)
    print("=" * 72)

    print("\n[completeness] rows=%d (expected %d)" % (len(rows), args.expected))
    missing = 0
    for r in rows:
        for c in REQUIRED_COLS:
            if not r.get(c, "").strip():
                missing += 1
    print("  missing required-column values across all rows:", missing)

    print("\n[per-axis distribution]")
    print("  current_A   :", dict(sorted(Counter(r["target_current_A"] for r in rows).items(), key=lambda x: int(x[0]))))
    print("  id_token    :", dict(Counter(r["id_token"] for r in rows)))
    print("  stop_reason :", dict(Counter(r["stop_reason"] for r in rows)))
    print("  initial_soc :", dict(sorted(Counter(r["initial_soc"] for r in rows).items(), key=lambda x: int(x[0]))))
    print("  target_soc  :", dict(sorted(Counter(r["target_soc"] for r in rows).items(), key=lambda x: int(x[0]))))

    print("\n[cross-tabs: target_current_A vs other axes]")
    crosstab(rows, "target_current_A", "id_token")
    print()
    crosstab(rows, "target_current_A", "stop_reason")

    print("\n[-F per-line timestamp check]")
    logs = sorted(glob.glob(os.path.join(args.out_dir, "normal_v2_*.log")))
    ok, bad = 0, []
    for lf in logs:
        with open(lf, errors="replace") as f:
            lines = f.readlines()
        data_line = next((l for l in lines if not l.startswith("#")), None)
        if data_line and TS_RE.match(data_line):
            ok += 1
        else:
            bad.append(lf)
    print("  session logs checked: %d | with leading ISO8601 timestamp: %d | missing: %d" % (len(logs), ok, len(bad)))
    if bad:
        print("  files missing timestamp prefix:", bad[:5], "..." if len(bad) > 5 else "")

    print("\n[verdict]")
    v1 = "PASS" if len(rows) == args.expected else "CHECK"
    v2 = "PASS" if missing == 0 else "FAIL"
    v3 = "PASS" if logs and not bad else ("CHECK" if not logs else "FAIL")
    print("  session count == expected      : %s (%d/%d)" % (v1, len(rows), args.expected))
    print("  metadata completeness          : %s" % v2)
    print("  -F line-level timestamps       : %s" % v3)
    print("=" * 72)


if __name__ == "__main__":
    main()
