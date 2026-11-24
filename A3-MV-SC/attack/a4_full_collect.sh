#!/usr/bin/env bash
# A4-MV + A4-SV full-collection collector (plan A, 148 sessions). Copied from
# a4sv_collect.sh (itself copied from a4mv_collect.sh; neither touched) and
# extended with two things prompt 3 requires that the pilot collectors
# didn't need:
#   1. per-session raw OCPP log capture into OUT_DIR (E: "keep raw logs... per session
#      as they are") - /tmp/everest_ocpp_logs/*.log is ephemeral (lost across
#      the batchA->batchB container restart), so it's copied out here.
#   2. an automatic integrity gate every 10 sessions (C) - runs
#      a4_gate_check.py on the just-collected chunk and STOPS the whole
#      collection (does not touch the remaining plan rows) if it fails.
#
# label column: 0=normal, 1=A4-MV, 2=A4-SV (same convention as
# a4sv_collect.sh). `scale` is MV's k for label=1, SV's offset (pp) for
# label=2, unused for label=0.
#
# Usage:
#   bash a4_full_collect.sh PLAN_CSV OUT_DIR COMMIT_HASH [START_SEQ]
# START_SEQ (default 1) resumes an interrupted/validated run without
# re-collecting already-good sessions - gate chunk boundaries are anchored
# to absolute seq numbers, not to how many rows this invocation processes,
# so resuming at e.g. 11 still gates on [11..20], [21..30], ... correctly.
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA=/root/data
DIST=/workspace/a4mv-work/everest-core/build/dist
SRC_CFG="$DIST/etc/everest/config-sil-dc-ocpp201.yaml"
CSMS_A4MV="$SCRIPT_DIR/csms_ocpp201_a4mv.py"
GEN_CFG_PY="$SCRIPT_DIR/a4mv_gen_session_config.py"
GATE_PY="$SCRIPT_DIR/a4_gate_check.py"
CYCLE_CAP=${CYCLE_CAP:-260}
CTRL_FILE=$DATA/_a4mv_session_ctrl
LIVE_MGR=$DATA/_a4mv_live_manager.log
CSMS_LOG=$DATA/_a4mv_csms.log
STAMP=$DATA/_a4full_stamp
DB="$DIST/share/everest/modules/OCPP201/device_model_storage.db"
OCPP_LOG_DIR=/tmp/everest_ocpp_logs
mkdir -p "$DATA"

reset_interval(){
  python3 - "$DB" <<'PY'
import sqlite3, sys
db = sys.argv[1]; c = sqlite3.connect(db); cur = c.cursor()
cur.execute("""UPDATE VARIABLE_ATTRIBUTE SET VALUE='10' WHERE ID IN (
 SELECT va.ID FROM VARIABLE_ATTRIBUTE va JOIN VARIABLE v ON va.VARIABLE_ID=v.ID
 JOIN COMPONENT co ON v.COMPONENT_ID=co.ID JOIN VARIABLE_ATTRIBUTE_TYPE t ON va.TYPE_ID=t.ID
 WHERE ((co.NAME='SampledDataCtrlr' AND v.NAME='TxUpdatedInterval')
     OR (co.NAME='AlignedDataCtrlr' AND v.NAME='Interval')) AND t.TYPE='Actual')""")
c.commit()
PY
}

PLAN_CSV=${1:?PLAN_CSV required}
OUT_DIR=${2:?OUT_DIR required}
COMMIT_HASH=${3:?COMMIT_HASH required}
START_SEQ=${4:-1}

INJECT_LOG="$OUT_DIR/a4full_inject_log.csv"
META_CSV="$OUT_DIR/session_metadata.csv"
GATE_LOG="$OUT_DIR/gate_log.txt"

log(){ echo "[a4full-collect $(date '+%F %T')] $*"; }

[ -f "$PLAN_CSV" ] || { echo "ERROR: plan CSV not found: $PLAN_CSV" >&2; exit 1; }
[ -x "$DIST/bin/manager" ] || { echo "ERROR: manager binary not found at $DIST/bin/manager - build first" >&2; exit 1; }
mkdir -p "$OUT_DIR"

if [ ! -f "$META_CSV" ]; then
  echo "timestamp,session_id,label,scale,target_current_A,id_token,stop_reason,initial_soc,target_soc,capacity_wh,start_time,end_time,commit" > "$META_CSV"
fi
if [ ! -f "$INJECT_LOG" ]; then
  echo "session_id,label,scale,manager_launch_time" > "$INJECT_LOG"
fi
if [ ! -f "$GATE_LOG" ]; then
  echo "chunk_start,chunk_end,timestamp,result,details" > "$GATE_LOG"
fi

ensure_ev0(){ ip link show ev0 >/dev/null 2>&1 || { ip link add ev0 type dummy 2>/dev/null && ip link set ev0 up 2>/dev/null; }; }
ensure_broker(){
  if ! mosquitto_pub -h 127.0.0.1 -t collect/ping -m x >/dev/null 2>&1; then
    printf 'listener 1883 0.0.0.0\nallow_anonymous true\nlistener 1883 ::1\nallow_anonymous true\nmax_connections -1\n' > /root/.mosquitto.conf
    mosquitto -c /root/.mosquitto.conf -d; sleep 1
  fi
}
ensure_csms(){
  if ! pgrep -f csms_ocpp201_a4mv.py >/dev/null 2>&1; then
    NORMAL_V2_CTRL_FILE="$CTRL_FILE" nohup python3 "$CSMS_A4MV" >> "$CSMS_LOG" 2>&1 &
    sleep 2
    pgrep -f csms_ocpp201_a4mv.py >/dev/null 2>&1 && log "csms up (ws://0.0.0.0:9000)" \
      || { log "ERROR: csms failed to start"; exit 1; }
  fi
}
kill_manager(){ pkill -f 'a4mv-work/everest-core/build/dist/bin/manager' 2>/dev/null; pkill -f 'a4mv-work.*libexec/everest/modules' 2>/dev/null; sleep 2; }

trap 'log "collector exiting; cleanup"; kill_manager' EXIT

log "=== A4-full collector START: plan=$PLAN_CSV out=$OUT_DIR commit=$COMMIT_HASH ==="
ensure_ev0; ensure_broker; ensure_csms

n=0
chunk_start=$START_SEQ
while IFS=, read -r seq session_id label scale current token stop init_soc tgt_soc cap_wh dur ev_wait; do
  [ "$seq" = "seq" ] && continue
  [ -n "$seq" ] || continue
  if [ "$seq" -lt "$START_SEQ" ]; then continue; fi
  n=$((n+1))
  last_seq=$seq

  log "########## seq=$seq id=$session_id label=$label scale=$scale current=${current}A token=$token stop=$stop soc=${init_soc}->${tgt_soc} cap=${cap_wh}Wh dur=${dur}s ##########"

  GEN_CFG="$DATA/_gen_config_a4full_${session_id}.yaml"
  gen_out=$(python3 "$GEN_CFG_PY" "$SRC_CFG" "$GEN_CFG" \
    --current "$current" --voltage 400 --soc "$init_soc" \
    --capacity-wh "$cap_wh" --wait-for-stop "$ev_wait" --token "$token" 2>&1) \
    || { log "ERROR: gen_session_config.py failed: $gen_out"; exit 1; }

  echo "$stop $dur" > "$CTRL_FILE"
  ensure_ev0; ensure_broker; ensure_csms
  reset_interval

  ROUND_LOG="$OUT_DIR/a4full_$(printf '%03d' "$seq")_${session_id}.log"
  echo "# EVIDS_META session_id=${session_id} label=${label} scale=${scale} target_current_A=${current} id_token=${token} stop_reason=${stop} initial_soc=${init_soc} target_soc=${tgt_soc} capacity_wh=${cap_wh} planned_duration_s=${dur} commit=${COMMIT_HASH}" > "$ROUND_LOG"

  timeout "$CYCLE_CAP" mosquitto_sub -h localhost -t 'everest/#' -F '%I %t %p' >> "$ROUND_LOG" 2>&1 &
  cap_pid=$!

  touch "$STAMP"; sleep 0.3
  start_time=$(date -u +%Y-%m-%dT%H:%M:%S.%3NZ)
  : > "$LIVE_MGR"
  unset A4MV_SCALE A4SV_SOC_OFFSET
  if [ "$label" = "1" ]; then
    export A4MV_SCALE="$scale"
  elif [ "$label" = "2" ]; then
    export A4SV_SOC_OFFSET="$scale"
  fi
  ( cd "$DIST" && ./bin/manager --prefix "$DIST" --config "$GEN_CFG" ) >> "$LIVE_MGR" 2>&1 &
  mpid=$!
  echo "${session_id},${label},${scale},$(date -u +%Y-%m-%dT%H:%M:%S.%3NZ)" >> "$INJECT_LOG"
  unset A4MV_SCALE A4SV_SOC_OFFSET

  t=0
  while [ "$t" -lt "$CYCLE_CAP" ]; do
    kill -0 "$mpid" 2>/dev/null || { log "  manager exited on its own at ${t}s"; break; }
    if grep -qiE 'unplug|Car unplugged|SessionFinished|V2G session stopped|Charging session finished' "$LIVE_MGR" 2>/dev/null; then
      log "  session finished (~${t}s)"; sleep 3; break
    fi
    sleep 2; t=$((t+2))
  done
  end_time=$(date -u +%Y-%m-%dT%H:%M:%S.%3NZ)
  kill_manager
  kill "$cap_pid" 2>/dev/null; wait "$cap_pid" 2>/dev/null

  # Capture the matching raw OCPP JSON-RPC log (E: per-session preservation).
  ocpp_raw=$(find "$OCPP_LOG_DIR" -maxdepth 1 -name '*.log' ! -name '*.security.log' -newer "$STAMP" 2>/dev/null | sort | tail -1)
  if [ -n "$ocpp_raw" ]; then
    cp "$ocpp_raw" "$OUT_DIR/a4full_$(printf '%03d' "$seq")_${session_id}_ocpp.log"
  else
    log "  WARNING: no matching raw OCPP log found for $session_id"
  fi

  echo "${start_time},${session_id},${label},${scale},${current},${token},${stop},${init_soc},${tgt_soc},${cap_wh},${start_time},${end_time},${COMMIT_HASH}" >> "$META_CSV"

  size=$(du -h "$ROUND_LOG" 2>/dev/null | cut -f1)
  log "  saved -> $ROUND_LOG ($size)"
  rm -f "$GEN_CFG"
  sleep 2

  if [ $((n % 10)) -eq 0 ]; then
    chunk_end=$seq
    log "=== gate check: sessions $chunk_start..$chunk_end ==="
    gate_out=$(python3 "$GATE_PY" "$OUT_DIR" "$chunk_start" "$chunk_end" 2>&1)
    gate_rc=$?
    echo "$gate_out"
    if [ $gate_rc -eq 0 ]; then
      echo "${chunk_start},${chunk_end},$(date -u +%Y-%m-%dT%H:%M:%S.%3NZ),PASS,\"$(echo "$gate_out" | tail -1 | tr ',' ';')\"" >> "$GATE_LOG"
      log "=== gate PASS ($chunk_start..$chunk_end) ==="
    else
      echo "${chunk_start},${chunk_end},$(date -u +%Y-%m-%dT%H:%M:%S.%3NZ),FAIL,\"$(echo "$gate_out" | tr '\n' ';' | tr ',' ';')\"" >> "$GATE_LOG"
      log "=== gate FAIL ($chunk_start..$chunk_end) - STOPPING COLLECTION ==="
      exit 1
    fi
    chunk_start=$((chunk_end + 1))
  fi
done < "$PLAN_CSV"

# Trailing partial chunk (e.g. 71..74, since 74 isn't a multiple of 10) -
# not covered by the n%10 gate above, gated here so every collected session
# gets checked, not just full tens.
if [ -n "${last_seq:-}" ] && [ "$chunk_start" -le "$last_seq" ]; then
  log "=== gate check (trailing partial chunk): sessions $chunk_start..$last_seq ==="
  gate_out=$(python3 "$GATE_PY" "$OUT_DIR" "$chunk_start" "$last_seq" 2>&1)
  gate_rc=$?
  echo "$gate_out"
  if [ $gate_rc -eq 0 ]; then
    echo "${chunk_start},${last_seq},$(date -u +%Y-%m-%dT%H:%M:%S.%3NZ),PASS,\"$(echo "$gate_out" | tail -1 | tr ',' ';')\"" >> "$GATE_LOG"
    log "=== gate PASS ($chunk_start..$last_seq) ==="
  else
    echo "${chunk_start},${last_seq},$(date -u +%Y-%m-%dT%H:%M:%S.%3NZ),FAIL,\"$(echo "$gate_out" | tr '\n' ';' | tr ',' ';')\"" >> "$GATE_LOG"
    log "=== gate FAIL ($chunk_start..$last_seq) ==="
    log "=== A4-full collector DONE (with trailing gate FAIL): $n session(s) -> $OUT_DIR ==="
    exit 1
  fi
fi

log "=== A4-full collector DONE: $n session(s) -> $OUT_DIR ==="
