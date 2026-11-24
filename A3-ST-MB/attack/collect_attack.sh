#!/usr/bin/env bash
# EVIDS A4 (OCPP command injection) attack-data collector.
# Runs N charging sessions, alternating A4-RT07 (forged OCPP Ended, no ISO stop)
# and A4-RT05 (SetVariables + MeterValues blackout). One master log = A4 only,
# containing normal frames + injected A4 frames. Ground-truth in inject_labels.csv.
# Observe: docker exec -it everest-build tmux attach -t evids-attack
set -u
N_SESSIONS=${1:-20}
CYCLE_CAP=${CYCLE_CAP:-240}
DIST=/workspace/EV-IDS/everest-core/build/dist
CSMS=/workspace/csms_ocpp201_attack.py
CFG=config-sil-dc-ocpp201
DATA=/root/data
HOSTDIR=${HOSTDIR:-/workspace/data}
LIVE_MGR=$DATA/_attack_live_manager.log
CSMS_LOG=$DATA/_attack_csms.log
MODE_FILE=$DATA/_attack_mode
LABELS=$DATA/inject_labels.csv
DB=$DIST/share/everest/modules/OCPP201/device_model_storage.db
export A4_ATTACK_MODE=FILE A4_MODE_FILE=$MODE_FILE A4_INJECT_DELAY=${A4_INJECT_DELAY:-60} \
       A4_RT05_SUPPRESS=${A4_RT05_SUPPRESS:-90} A4_LABELS_CSV=$LABELS
mkdir -p "$DATA"
ts=$(date +%Y%m%d_%H%M); MASTER=$DATA/attack_A4_${ts}.log
log(){ echo "[attack $(date '+%F %T')] $*"; }

reset_interval(){ python3 - "$DB" <<'PY'
import sqlite3,sys
db=sys.argv[1]; c=sqlite3.connect(db); cur=c.cursor()
cur.execute("""UPDATE VARIABLE_ATTRIBUTE SET VALUE='10' WHERE ID IN (
 SELECT va.ID FROM VARIABLE_ATTRIBUTE va JOIN VARIABLE v ON va.VARIABLE_ID=v.ID
 JOIN COMPONENT co ON v.COMPONENT_ID=co.ID JOIN VARIABLE_ATTRIBUTE_TYPE t ON va.TYPE_ID=t.ID
 WHERE ((co.NAME='SampledDataCtrlr' AND v.NAME='TxUpdatedInterval')
     OR (co.NAME='AlignedDataCtrlr' AND v.NAME='Interval')) AND t.TYPE='Actual')""")
c.commit()
PY
}
ensure_ev0(){ ip link show ev0 >/dev/null 2>&1 || { ip link add ev0 type dummy; ip link set ev0 up; }; }
ensure_broker(){ if ! mosquitto_pub -h 127.0.0.1 -t a/p -m x >/dev/null 2>&1; then
  printf 'listener 1883 0.0.0.0\nallow_anonymous true\nlistener 1883 ::1\nallow_anonymous true\nmax_connections -1\n' > /root/.mosquitto.conf
  mosquitto -c /root/.mosquitto.conf -d; sleep 1; fi; }
ensure_csms(){ if ! pgrep -f csms_ocpp201_attack.py >/dev/null 2>&1; then
  nohup python3 "$CSMS" >> "$CSMS_LOG" 2>&1 & sleep 2; log "attack CSMS up (mode=FILE)"; fi; }
kill_manager(){ pkill -f 'build/dist/bin/manager' 2>/dev/null; pkill -f 'libexec/everest/modules' 2>/dev/null; sleep 2; }

run_cycle(){  # $1 = mode
  echo "$1" > "$MODE_FILE"
  reset_interval
  : > "$LIVE_MGR"
  ( cd "$DIST" && ./bin/manager --prefix "$DIST" --config "$CFG" ) >> "$LIVE_MGR" 2>&1 &
  local mpid=$! t=0
  while [ "$t" -lt "$CYCLE_CAP" ]; do
    kill -0 "$mpid" 2>/dev/null || break
    grep -qiE 'Car unplugged|unplug|SessionStopReq|Charging session finished' "$LIVE_MGR" 2>/dev/null && { sleep 3; break; }
    sleep 2; t=$((t+2))
  done
  kill_manager
}

trap 'log "collector exiting"; kill_manager; pkill -f "mosquitto_sub -h localhost -t #" 2>/dev/null' EXIT

log "=== A4 attack collector START: $N_SESSIONS sessions -> $MASTER ==="
ensure_ev0; ensure_broker; ensure_csms
[ -f "$LABELS" ] || echo "timestamp,session_id,attack_type,detail" > "$LABELS"

csms_off=$(wc -l < "$CSMS_LOG" 2>/dev/null || echo 0)
# whole-run MQTT capture (ALL topics) -> master
( timeout $((N_SESSIONS*CYCLE_CAP+120)) mosquitto_sub -h localhost -t '#' -v >> "$MASTER" 2>&1 ) &
cap_pid=$!
log "MQTT all-topic capture started (pid $cap_pid)"

for i in $(seq 1 "$N_SESSIONS"); do
  mode=$([ $((i%2)) -eq 1 ] && echo RT07 || echo RT05)
  log "---- session $i/$N_SESSIONS : A4_$mode ----"
  run_cycle "$mode"
  sleep 2
done

# stop capture, append OCPP CSMS events (forged Ended / SetVariables / labels) to master
kill "$cap_pid" 2>/dev/null; sleep 1
{ echo ""; echo "===================== OCPP CSMS EVENTS (A4) ====================="; tail -n +"$((csms_off+1))" "$CSMS_LOG" 2>/dev/null; } >> "$MASTER"

# copy master + labels to host
mkdir -p "$HOSTDIR"
cp "$MASTER" "$HOSTDIR/" && cp "$LABELS" "$HOSTDIR/" && chown 1003:1003 "$HOSTDIR/$(basename "$MASTER")" "$HOSTDIR/$(basename "$LABELS")" 2>/dev/null
log "copied -> $HOSTDIR/$(basename "$MASTER") ($(du -h "$MASTER"|cut -f1)) + inject_labels.csv"
reset_interval
log "=== A4 collection COMPLETE: $N_SESSIONS sessions. labels: $(($(wc -l < "$LABELS")-1)) ==="
