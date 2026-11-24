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
    ap.add_argument("--current", type=int, required=True)
    ap.add_argument("--voltage", type=int, default=400)
    ap.add_argument("--soc", type=int, required=True, help="initial SoC")
    ap.add_argument("--capacity-wh", type=int, required=True)
    ap.add_argument("--wait-for-stop", type=int, required=True, help="iso_wait_for_stop seconds")
    ap.add_argument("--token", required=True)
    args = ap.parse_args()

    with open(args.src) as f:
        cfg = yaml.safe_load(f)

    ev = cfg["active_modules"]["ev_manager_1"]["config_module"]
    ev["dc_target_current"] = args.current
    ev["dc_target_voltage"] = args.voltage
    ev["soc"] = args.soc
    ev["dc_energy_capacity"] = args.capacity_wh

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
