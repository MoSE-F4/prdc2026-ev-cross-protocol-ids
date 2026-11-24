#!/usr/bin/env python3
"""A3-ST/MB rule timing (paper: RT07 median delay, RT05 max Sample.Periodic gap).

Reuses the RT07/RT05 parsing of a4_retrain_v2.py (sessionize(), detect())
unchanged; only the timing summary is new.

RT07: for each injected RT07 session, delay (s) from the forged
      TransactionEvent(Ended) to the first later TransactionEvent of the same
      transactionId (the first message that contradicts the Ended).
RT05: for each injected RT05 session, the largest gap (s) between
      consecutive Sample.Periodic meter values.

Reported for (a) the 2026-08-11 batch only and (b) all 32 sessions.
Reproduces the RT07 median delay 4.4 s; the 2026-09-17 one-off computation used the 08-11 batch only.

Usage:
  python A3-ST-MB/rules/a3_rule_latency.py
Output: RESULTS_ROOT/A3-ST-MB/a3_rule_latency_per_session.csv, a3_rule_latency_summary.csv
"""
import csv
import glob
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from common.paths import DATA_ROOT, add_path, results_dir  # noqa: E402

add_path("A3-ST-MB/models")
import numpy as np  # noqa: E402
from a4_retrain_v2 import sessionize, detect  # noqa: E402  (reused, not re-derived)

LOG_DIR = os.path.join(DATA_ROOT, "A3-ST-MB")


def main():
    labels = {r["session_id"]: r for r in csv.DictReader(open(os.path.join(LOG_DIR, "inject_labels.csv")))}
    rows = []
    for path in sorted(glob.glob(os.path.join(LOG_DIR, "attack_A4_*.log"))):
        batch = os.path.basename(path)[len("attack_A4_"):len("attack_A4_") + 8]
        for s in sessionize(path):
            lab = labels.get(s["txid"])
            if lab is None:
                continue
            rt07, rt05, max_gap = detect(s)
            later = [(u - e).total_seconds() for e in s["ended"] for u in s["updated"] if u > e]
            rows.append(dict(session_id=s["txid"], batch=batch, attack_type=lab["attack_type"],
                             rt07_fired=int(rt07), rt05_fired=int(rt05),
                             rt07_delay_s=min(later) if later else float("nan"),
                             rt05_max_gap_s=max_gap))
    out = results_dir("A3-ST-MB")
    with open(os.path.join(out, "a3_rule_latency_per_session.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = []
    for scope, sel in (("(a) 20260811 only", lambda r: r["batch"] == "20260811"), ("(b) all", lambda r: True)):
        r07 = [r["rt07_delay_s"] for r in rows if sel(r) and r["attack_type"] == "A4_RT07" and r["rt07_fired"]]
        r05 = [r["rt05_max_gap_s"] for r in rows if sel(r) and r["attack_type"] == "A4_RT05" and r["rt05_fired"]]
        n07 = sum(1 for r in rows if sel(r) and r["attack_type"] == "A4_RT07")
        n05 = sum(1 for r in rows if sel(r) and r["attack_type"] == "A4_RT05")
        for rule, v, n in (("RT07 delay to first later event (s)", r07, n07), ("RT05 max Sample.Periodic gap (s)", r05, n05)):
            summary.append(dict(scope=scope, rule=rule, n_fired=len(v), n_injected=n,
                                median=float(np.median(v)) if v else float("nan"),
                                min=min(v) if v else float("nan"), max=max(v) if v else float("nan")))
    with open(os.path.join(out, "a3_rule_latency_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    for s in summary:
        print(f"{s['scope']:18s} {s['rule']:38s} fired {s['n_fired']}/{s['n_injected']}  "
              f"median {s['median']:.1f}  min {s['min']:.1f}  max {s['max']:.1f}")


if __name__ == "__main__":
    main()
