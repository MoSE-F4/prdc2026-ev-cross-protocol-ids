#!/usr/bin/env bash
# EVIDS normal-session collector v2: multi-axis randomized sweep.
# Drives one real charging session per row of a plan CSV (see
# scripts/plan_session_sweep_v2.py), varying target_current_A / id_token /
# stop_reason / initial+target SoC independently per session. Each session
# gets its own log file (-F capture, per-line ISO8601 timestamps) plus a row
# in a metadata CSV.
#
# Separate from scripts/collect.sh / collect_current_sweep.sh on purpose -
# different config-generation mechanism (PyYAML, not sed), different CSMS
# (csms_ocpp201_v2.py, supports a real RequestStopTransaction), different
# output layout and file numbering. Never touches device_model_storage.db
# (TxUpdatedInterval/AlignedInterval - RT05's target - is out of scope here).
#
# Usage:
#   bash scripts/collect_v2.sh [PLAN_CSV] [OUT_DIR] [START_SEQ] [END_SEQ]
# Defaults: PLAN_CSV=/root/data/sweep_plan_v2.csv
#           OUT_DIR=<HOSTDIR>/normal_v2_<YYYYMMDD>
#           START_SEQ=1 END_SEQ=<last row in plan>
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA=/root/data
HOSTDIR=${HOSTDIR:-/workspace/data}
DIST=/workspace/EV-IDS/everest-core/build/dist
SRC_CFG="$DIST/etc/everest/config-sil-dc-ocpp201.yaml"
CSMS_V2="$SCRIPT_DIR/csms_ocpp201_v2.py"
GEN_CFG_PY="$SCRIPT_DIR/gen_session_config.py"
CYCLE_CAP=${CYCLE_CAP:-260}   # hard safety cap per session; plan durations are <=200s+60s margin
CTRL_FILE=$DATA/_normalv2_session_ctrl
LIVE_MGR=$DATA/_live_manager.log
CSMS_LOG=$DATA/_csms_v2.log
mkdir -p "$DATA"

PLAN_CSV=${1:-$DATA/sweep_plan_v2.csv}
DATE_TAG=$(date +%Y%m%d)
OUT_DIR=${2:-$HOSTDIR/normal_v2_${DATE_TAG}}
START_SEQ=${3:-1}
END_SEQ=${4:-0}   # 0 = until end of plan

META_CSV="$OUT_DIR/session_metadata.csv"

log(){ echo "[collect_v2 $(date '+%F %T')] $*"; }

[ -f "$PLAN_CSV" ] || { echo "ERROR: plan CSV not found: $PLAN_CSV" >&2; exit 1; }
[ -f "$GEN_CFG_PY" ] || { echo "ERROR: missing $GEN_CFG_PY" >&2; exit 1; }
[ -f "$CSMS_V2" ] || { echo "ERROR: missing $CSMS_V2" >&2; exit 1; }
mkdir -p "$OUT_DIR"

if [ ! -f "$META_CSV" ]; then
  echo "timestamp,session_id,attack_type,detail,target_current_A,id_token,stop_reason,initial_soc,target_soc,start_time,end_time" > "$META_CSV"
fi

ensure_ev0(){
  if ! ip link show ev0 >/dev/null 2>&1; then
    ip link add ev0 type dummy 2>/dev/null && ip link set ev0 up 2>/dev/null
  fi
}

ensure_broker(){
  if ! mosquitto_pub -h 127.0.0.1 -t collect/ping -m x >/dev/null 2>&1; then
    cat > /root/.mosquitto.conf <<EOF
listener 1883 0.0.0.0
allow_anonymous true
listener 1883 ::1
allow_anonymous true
max_connections -1
EOF
    mosquitto -c /root/.mosquitto.conf -d
    sleep 1
  fi
}

ensure_csms_v2(){
  if ! pgrep -f csms_ocpp201_v2.py >/dev/null 2>&1; then
    NORMAL_V2_CTRL_FILE="$CTRL_FILE" nohup python3 "$CSMS_V2" >> "$CSMS_LOG" 2>&1 &
    sleep 2
    pgrep -f csms_ocpp201_v2.py >/dev/null 2>&1 && log "csms_v2 up (ws://0.0.0.0:9000)" \
      || { log "ERROR: csms_v2 failed to start"; exit 1; }
  fi
}

kill_manager(){
  pkill -f 'build/dist/bin/manager' 2>/dev/null
  pkill -f 'libexec/everest/modules' 2>/dev/null
  sleep 2
}

trap 'log "collector v2 exiting; cleanup"; kill_manager' EXIT

log "=== EVIDS normal-session collector v2 START: plan=$PLAN_CSV out=$OUT_DIR seq=[$START_SEQ..${END_SEQ:-end}] ==="
ensure_ev0; ensure_broker; ensure_csms_v2

n=0
while IFS=, read -r seq session_id current token stop_reason init_soc tgt_soc capacity_wh duration_s ev_wait; do
  [ "$seq" = "seq" ] && continue  # header
  [ -n "$seq" ] || continue
  if [ "$seq" -lt "$START_SEQ" ]; then continue; fi
  if [ "$END_SEQ" -gt 0 ] && [ "$seq" -gt "$END_SEQ" ]; then continue; fi
  n=$((n+1))

  log "########## session seq=$seq id=$session_id current=${current}A token=$token stop=$stop_reason soc=${init_soc}->${tgt_soc} dur=${duration_s}s ##########"

  GEN_CFG="$DATA/_gen_config_v2_${session_id}.yaml"
  gen_out=$(python3 "$GEN_CFG_PY" "$SRC_CFG" "$GEN_CFG" \
    --current "$current" --voltage 400 --soc "$init_soc" \
    --capacity-wh "$capacity_wh" --wait-for-stop "$ev_wait" --token "$token" 2>&1) \
    || { log "ERROR: gen_session_config.py failed: $gen_out"; exit 1; }
  log "  config generated: $gen_out"

  echo "$stop_reason $duration_s" > "$CTRL_FILE"

  ensure_ev0; ensure_broker; ensure_csms_v2

  ROUND_LOG="$OUT_DIR/normal_v2_$(printf '%03d' "$seq")_I${current}A_${session_id}.log"
  echo "# EVIDS_META session_id=${session_id} target_current_A=${current} target_voltage_V=400 id_token=${token} stop_reason=${stop_reason} initial_soc=${init_soc} target_soc=${tgt_soc} capacity_wh=${capacity_wh} planned_duration_s=${duration_s} capture_format='-F %I %t %p'" > "$ROUND_LOG"

  timeout "$CYCLE_CAP" mosquitto_sub -h localhost -t 'everest/#' -F '%I %t %p' >> "$ROUND_LOG" 2>&1 &
  cap_pid=$!

  start_time=$(date -u +%Y-%m-%dT%H:%M:%S.%3NZ)
  : > "$LIVE_MGR"
  ( cd "$DIST" && ./bin/manager --prefix "$DIST" --config "$GEN_CFG" ) >> "$LIVE_MGR" 2>&1 &
  mpid=$!
  t=0
  while [ "$t" -lt "$CYCLE_CAP" ]; do
    kill -0 "$mpid" 2>/dev/null || { log "  manager exited on its own at ${t}s"; break; }
    if grep -qiE 'unplug|Car unplugged|SessionFinished|V2G session stopped|Charging session finished' "$LIVE_MGR" 2>/dev/null; then
      log "  session finished (~${t}s)"
      sleep 3; break
    fi
    sleep 2; t=$((t+2))
  done
  end_time=$(date -u +%Y-%m-%dT%H:%M:%S.%3NZ)
  kill_manager
  kill "$cap_pid" 2>/dev/null
  wait "$cap_pid" 2>/dev/null

  echo "${start_time},${session_id},normal,\"cur=${current}A token=${token} stop=${stop_reason} soc=${init_soc}->${tgt_soc} planned_dur=${duration_s}s\",${current},${token},${stop_reason},${init_soc},${tgt_soc},${start_time},${end_time}" >> "$META_CSV"

  size=$(du -h "$ROUND_LOG" 2>/dev/null | cut -f1)
  log "  saved -> $ROUND_LOG ($size)"
  rm -f "$GEN_CFG"

  sleep 2
done < "$PLAN_CSV"

log "=== collector v2 DONE: $n session(s) -> $OUT_DIR ==="
