#!/usr/bin/env python3
"""Generate a per-session EVerest config from config-sil-dc-ocpp201.yaml with
the ev_manager_1 (EvManager) and token_provider_1 (DummyTokenProvider)
sections overridden for one sweep session.

Only touches: ev_manager_1.config_module.{dc_target_current, dc_target_voltage,
soc, dc_energy_capacity, auto_exec_commands (iso_wait_for_stop N substitution)}
and token_provider_1.config_implementation.main.token.

Deliberately does NOT touch anything under `ocpp:` or any device-model-storage
concept - TxUpdatedInterval/AlignedInterval (RT05's target) live in
device_model_storage.db, which this script never opens.
"""
import argparse, json, re, sys
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="source config-sil-dc-ocpp201.yaml")
    ap.add_argument("out", help="output path for the generated config")
    ap.add_argument("--current", type=float, required=True)
    ap.add_argument("--voltage", type=int, default=400)
    ap.add_argument("--soc", type=float, required=True, help="initial SoC")
    ap.add_argument("--capacity-wh", type=float, required=True)
    ap.add_argument("--wait-for-stop", type=int, required=True, help="iso_wait_for_stop seconds")
    ap.add_argument("--token", required=True)
    args = ap.parse_args()

    with open(args.src) as f:
        cfg = yaml.safe_load(f)

    # EvManager/manifest.yaml declares dc_target_current/dc_target_voltage/soc/
    # dc_energy_capacity as `type: integer` - a hard module-schema constraint,
    # not a parsing choice - so round HERE (at config-write time) rather than
    # in the plan generator (a4mv_plan.py samples truly continuous floats;
    # only the applied value is quantized to the nearest integer). Even at
    # integer granularity this is 27 possible current values (6-32A) and 1200
    # possible capacity values (1000-2200Wh) instead of the archived v1
    # design's 5 and 3 - the discrete-grid detectability problem was about a
    # TINY fixed set of exact values, not about integers per se.
    # NOTE: evse_manager_1_api_sink/grid_connection_point's fuse_limit_A was
    # temporarily raised to 250A here as a candidate fix for the ~32A/55.2A
    # silent current clamp seen during A4-MV collection. Empirically ruled
    # out (a 100A test session still clamped to evse_present_current=55.200
    # with this override in place) - reverted to the SIL default (untouched)
    # since it has no effect and only adds an unnecessary config diff. The
    # actual mitigation is CURRENT_HI=25.0 in a4mv_plan.py (keeps the
    # worst-case per-k attack current safely under the empirically-confirmed-
    # safe ~32A ceiling). See A4MV_progress_log.md for the full clamp
    # investigation history.

    ev = cfg["active_modules"]["ev_manager_1"]["config_module"]
    ev["dc_target_current"] = round(args.current)
    ev["dc_target_voltage"] = round(args.voltage)
    ev["soc"] = round(args.soc)
    ev["dc_energy_capacity"] = round(args.capacity_wh)

    cmds = ev["auto_exec_commands"]
    new_cmds, n = re.subn(r"iso_wait_for_stop \d+", "iso_wait_for_stop %d" % args.wait_for_stop, cmds)
    if n != 1:
        sys.exit("ERROR: expected exactly one iso_wait_for_stop <N> in auto_exec_commands, found %d" % n)
    ev["auto_exec_commands"] = new_cmds

    tok = cfg["active_modules"]["token_provider_1"]["config_implementation"]["main"]
    tok["token"] = args.token

    with open(args.out, "w") as f:
        yaml.safe_dump(cfg, f, default_flow_style=False, sort_keys=False)

    # sanity echo, consumed by the caller for logging
    print(json.dumps({
        "dc_target_current": ev["dc_target_current"],
        "dc_target_voltage": ev["dc_target_voltage"],
        "soc": ev["soc"],
        "dc_energy_capacity": ev["dc_energy_capacity"],
        "auto_exec_commands": ev["auto_exec_commands"],
        "token": tok["token"],
    }))


if __name__ == "__main__":
    main()
