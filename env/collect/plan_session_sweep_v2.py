#!/usr/bin/env python3
"""Generate the randomized 75-session plan for the multi-axis normal-data
sweep (current x idToken x stopReason x SoC), independent of each other.

Design (see task discussion / scripts/collect_v2.sh):
  - 4 axes are built as length-75 lists (stratified/cycled to the requested
    proportions), each shuffled INDEPENDENTLY with its own RNG draw, then
    zipped by session index. Because each axis's shuffle is independent of
    the others, the joint assignment is uncorrelated - e.g. current=6A does
    not systematically co-occur with any particular idToken or stop_reason.
  - duration_s is DERIVED (not an axis of its own): this EVerest build's EV
    simulator has no code path that ties SoC to charge termination (verified
    against modules/EV/EvManager/main/car_simulation.cpp - simulate_soc()
    tracks SoC for reporting only). So (target_soc - initial_soc) at a small
    fixed simulated battery capacity is used to compute a physically-derived
    session duration, which is what actually varies "naturally" across
    sessions - the simulator itself is still just running a fixed-duration
    auto_exec_commands script (iso_wait_for_stop <duration_s>), just with a
    duration computed per-session instead of the original constant 180.
  - stop_reason=Natural: EV's own iso_wait_for_stop <duration_s> ends the
    session (unplug follows immediately after).
  - stop_reason=RemoteStop: CSMS (scripts/csms_ocpp201_v2.py) sends a real
    OCPP RequestStopTransaction at t=duration_s, which cascades to a real
    ISO15118 PowerDeliveryReq(Stop)+SessionStopReq (verified working -- see
    Attack/A4/csms_ocpp201_attack.py's RT07 comment). The EV's own
    iso_wait_for_stop is set to duration_s+60 as a backstop that should not
    normally fire first.
  - TxUpdatedInterval/AlignedInterval (RT05's target, in
    device_model_storage.db) is never touched anywhere in this script or in
    collect_v2.sh / csms_ocpp201_v2.py.

Output: CSV with columns
  seq,session_id,target_current_A,id_token,stop_reason,initial_soc,
  target_soc,capacity_wh,duration_s,ev_wait_for_stop_s
"""
import argparse, csv, random, uuid

CURRENTS = [6, 10, 16, 20, 32]          # 15 sessions each -> 75
ID_TOKENS = ["VALID1", "VALID2", "VALID3", "VALID4"]
STOP_REASONS = ["Natural", "RemoteStop"]
INITIAL_SOC_POOL = [20, 30, 40, 50, 60]
TARGET_SOC_POOL = [40, 50, 60, 70, 80]
CAPACITY_WH = 1500          # fixed, small simulated pack so durations stay short (not an axis)
MIN_GAP_PCT = 5
DURATION_MIN_S = 45
DURATION_MAX_S = 200
REMOTE_STOP_MARGIN_S = 60


def cycle_to(pool, n):
    out = []
    i = 0
    while len(out) < n:
        out.append(pool[i % len(pool)])
        i += 1
    return out


def build_plan(n, seed):
    rng = random.Random(seed)

    currents = cycle_to(CURRENTS, n)  # already exactly 15x each for n=75
    rng.shuffle(currents)

    tokens = cycle_to(ID_TOKENS, n)
    rng.shuffle(tokens)

    stop_reasons = cycle_to(STOP_REASONS, n)
    rng.shuffle(stop_reasons)

    initial_socs = cycle_to(INITIAL_SOC_POOL, n)
    rng.shuffle(initial_socs)

    target_socs = cycle_to(TARGET_SOC_POOL, n)
    rng.shuffle(target_socs)

    rows = []
    for i in range(n):
        cur = currents[i]
        tok = tokens[i]
        sr = stop_reasons[i]
        i_soc = initial_socs[i]
        t_soc = target_socs[i]
        if t_soc <= i_soc:
            i_soc, t_soc = t_soc, i_soc
        gap = max(MIN_GAP_PCT, t_soc - i_soc)
        t_soc = i_soc + gap

        energy_wh = gap / 100.0 * CAPACITY_WH
        power_w = cur * 400.0  # voltage fixed at 400V for this sweep
        duration_s = int(round(energy_wh / power_w * 3600.0))
        duration_s = max(DURATION_MIN_S, min(DURATION_MAX_S, duration_s))
        ev_wait = duration_s + (REMOTE_STOP_MARGIN_S if sr == "RemoteStop" else 0)

        rows.append({
            "seq": i + 1,
            "session_id": "nv2_%03d_%s" % (i + 1, uuid.uuid4().hex[:8]),
            "target_current_A": cur,
            "id_token": tok,
            "stop_reason": sr,
            "initial_soc": i_soc,
            "target_soc": t_soc,
            "capacity_wh": CAPACITY_WH,
            "duration_s": duration_s,
            "ev_wait_for_stop_s": ev_wait,
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=75)
    ap.add_argument("--seed", type=int, default=20260818)
    ap.add_argument("--out", default="/root/data/sweep_plan_v2.csv")
    args = ap.parse_args()

    rows = build_plan(args.n, args.seed)
    fields = ["seq", "session_id", "target_current_A", "id_token", "stop_reason",
              "initial_soc", "target_soc", "capacity_wh", "duration_s", "ev_wait_for_stop_s"]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # quick sanity print: per-axis counts
    from collections import Counter
    print("wrote %d rows -> %s" % (len(rows), args.out))
    print("current counts   :", dict(Counter(r["target_current_A"] for r in rows)))
    print("id_token counts  :", dict(Counter(r["id_token"] for r in rows)))
    print("stop_reason counts:", dict(Counter(r["stop_reason"] for r in rows)))
    print("initial_soc counts:", dict(Counter(r["initial_soc"] for r in rows)))
    print("target_soc counts :", dict(Counter(r["target_soc"] for r in rows)))
    durs = [r["duration_s"] for r in rows]
    print("duration_s range :", min(durs), "-", max(durs))


if __name__ == "__main__":
    main()
