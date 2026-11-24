#!/usr/bin/env bash
# DEPRECATED: superseded by v2 4-axis sweep (collect_v2.sh). Kept for
# reproducibility of discarded 10A smoke-test data.
# EVIDS normal-session MQTT collector.
# Runs N one-hour rounds. Within each round it keeps re-triggering full
# ISO15118-2 DC charging sessions (by restarting the manager each cycle) so the
# round's master .log contains repeated session start/stop events, while a single
# mosquitto_sub captures everest/# for the whole hour. OCPP TransactionEvent lines
# (from the CSMS) are appended to the master file at the end of each round.
#
# --current <A>: optional. Overrides the EV simulator's requested DC current
# (default config: dc_target_current=20 in config-sil-dc-ocpp201.yaml, see
# ev_manager_1/EvManager). When set, this script:
#   - generates a one-off copy of the installed config with dc_target_current
#     (and dc_target_voltage, via --voltage / TARGET_VOLTAGE, default 400)
#     substituted, and points `manager --config` at its absolute path (the
#     manager binary tries the given string as a literal path before falling
#     back to short-form lookup under $DIST/etc/everest, so this works
#     without touching the installed yaml).
#   - tags the round log filename normal_I<A>A_<ts>.log and prefixes it with
#     an `# EVIDS_META` line carrying the target current/voltage.
#   - captures exactly one charging-session cycle per round (so ROUNDS ==
#     number of sessions), instead of repeating cycles for the full
#     ROUND_SECS window.
# Without --current, behavior is unchanged from the original script.
#
# Designed to run inside tmux window 'orchestrator'. Observe live via:
#   docker exec -it everest-build tmux attach -t evids-collect
set -u

TARGET_CURRENT=""
TARGET_VOLTAGE=${TARGET_VOLTAGE:-400}
POSITIONAL=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --current)     TARGET_CURRENT=${2:-}; shift 2 ;;
    --current=*)   TARGET_CURRENT=${1#*=}; shift ;;
    --voltage)     TARGET_VOLTAGE=${2:-}; shift 2 ;;
    --voltage=*)   TARGET_VOLTAGE=${1#*=}; shift ;;
    *)             POSITIONAL+=("$1"); shift ;;
  esac
done
case "$TARGET_CURRENT" in
  '') ;;
  *[!0-9]*) echo "ERROR: --current must be a positive integer (got '$TARGET_CURRENT')" >&2; exit 1 ;;
esac
case "$TARGET_VOLTAGE" in
  *[!0-9]*) echo "ERROR: --voltage must be a positive integer (got '$TARGET_VOLTAGE')" >&2; exit 1 ;;
esac
SWEEP_MODE=false
[ -n "$TARGET_CURRENT" ] && SWEEP_MODE=true

ROUNDS=${POSITIONAL[0]:-5}
ROUND_SECS=${ROUND_SECS:-3600}      # 1 hour per round (clamped down in sweep mode, see below)
CYCLE_CAP=${CYCLE_CAP:-240}         # max seconds per charging-session cycle (180s charge + setup/teardown)
HOSTDIR=${HOSTDIR:-/workspace/data} # host-mounted copy target for round master logs
DIST=/workspace/EV-IDS/everest-core/build/dist
CSMS=/workspace/EV-IDS/everest-core/csms_ocpp201.py
CFG=config-sil-dc-ocpp201           # short-form; resolved under $DIST/etc/everest (device: ev0)
DATA=/root/data
LIVE_MGR=$DATA/_live_manager.log
CSMS_LOG=$DATA/_csms.log
SUMMARY=$DATA/summary.log
mkdir -p "$DATA"

if $SWEEP_MODE; then
  # sweep mode: single session per round, so no need to hold the capture
  # open for a full hour waiting for more cycles that will never come.
  cap=$((CYCLE_CAP + 120))
  [ "$ROUND_SECS" -gt "$cap" ] && ROUND_SECS=$cap

  SRC_CFG="$DIST/etc/everest/config-sil-dc-ocpp201.yaml"
  GEN_CFG="$DATA/_gen_config_I${TARGET_CURRENT}A.yaml"
  [ -f "$SRC_CFG" ] || { echo "ERROR: source config not found: $SRC_CFG" >&2; exit 1; }
  sed -E "s/^([[:space:]]*dc_target_current:)[[:space:]]*[0-9]+/\1 ${TARGET_CURRENT}/; \
           s/^([[:space:]]*dc_target_voltage:)[[:space:]]*[0-9]+/\1 ${TARGET_VOLTAGE}/" \
    "$SRC_CFG" > "$GEN_CFG"
  grep -qE "dc_target_current:[[:space:]]*${TARGET_CURRENT}\$" "$GEN_CFG" \
    || { echo "ERROR: dc_target_current substitution failed in $GEN_CFG" >&2; exit 1; }
  grep -qE "dc_target_voltage:[[:space:]]*${TARGET_VOLTAGE}\$" "$GEN_CFG" \
    || { echo "ERROR: dc_target_voltage substitution failed in $GEN_CFG" >&2; exit 1; }
  CFG="$GEN_CFG"
fi

log(){ echo "[collect $(date '+%F %T')] $*"; }

ensure_ev0(){
  if ! ip link show ev0 >/dev/null 2>&1; then
    ip link add ev0 type dummy 2>/dev/null && ip link set ev0 up 2>/dev/null
  fi
  ip -6 addr show dev ev0 2>/dev/null | grep -q 'fe80::' \
    && log "ev0 link-local OK" || log "WARN: ev0 has no fe80:: link-local"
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
    mosquitto_pub -h 127.0.0.1 -t collect/ping -m x >/dev/null 2>&1 \
      && log "mosquitto (dual-stack) up on 1883" || log "ERROR: mosquitto failed to start"
  else
    log "mosquitto already up"
  fi
}

ensure_csms(){
  if ! pgrep -f csms_ocpp201.py >/dev/null 2>&1; then
    nohup python3 "$CSMS" >> "$CSMS_LOG" 2>&1 &
    sleep 2
    pgrep -f csms_ocpp201.py >/dev/null 2>&1 \
      && log "csms up (ws://0.0.0.0:9000)" || log "ERROR: csms failed to start"
  else
    log "csms already up"
  fi
}

kill_manager(){
  pkill -f 'build/dist/bin/manager' 2>/dev/null
  pkill -f 'libexec/everest/modules'  2>/dev/null
  sleep 2
}

# run one full charging-session cycle: start manager, wait for the session to
# finish (unplug) or CYCLE_CAP, then stop it.
run_session_cycle(){
  : > "$LIVE_MGR"
  ( cd "$DIST" && ./bin/manager --prefix "$DIST" --config "$CFG" ) >> "$LIVE_MGR" 2>&1 &
  local mpid=$! t=0
  while [ "$t" -lt "$CYCLE_CAP" ]; do
    kill -0 "$mpid" 2>/dev/null || { log "  manager exited on its own at ${t}s"; break; }
    if grep -qiE 'unplug|Car unplugged|SessionFinished|V2G session stopped|Charging session finished' "$LIVE_MGR" 2>/dev/null; then
      log "  session finished (~${t}s), cycling"
      sleep 3; break
    fi
    sleep 2; t=$((t+2))
  done
  [ "$t" -ge "$CYCLE_CAP" ] && log "  cycle cap ${CYCLE_CAP}s reached, cycling"
  kill_manager
}

summarize(){
  local f=$1 rnd=$2
  local lines size iso ocpp pm cd sstart sfin txs txe sp
  lines=$(wc -l < "$f" 2>/dev/null || echo 0)
  size=$(du -h "$f" 2>/dev/null | cut -f1)
  iso=$(grep -ci  iso15118      "$f" 2>/dev/null)
  ocpp=$(grep -ci ocpp          "$f" 2>/dev/null)
  pm=$(grep -ci   powermeter    "$f" 2>/dev/null)
  cd=$(grep -ci   currentdemand "$f" 2>/dev/null)
  sstart=$(grep -c SessionStarted  "$f" 2>/dev/null)
  sfin=$(grep -c   SessionFinished "$f" 2>/dev/null)
  txs=$(grep -c 'TransactionEvent: type=Started' "$f" 2>/dev/null)
  txe=$(grep -c 'TransactionEvent: type=Ended'   "$f" 2>/dev/null)
  sp=$(grep -i selected_protocol "$f" 2>/dev/null | grep -oE '"data":"[^"]+"' | sort | uniq -c | tr '\n' ' ')
  {
    echo "================ ROUND $rnd SUMMARY ($(date '+%F %T')) ================"
    echo "file          : $f"
    echo "size / lines  : ${size:-?} / $lines"
    echo "iso15118 msgs : $iso"
    echo "ocpp msgs     : $ocpp"
    echo "powermeter    : $pm"
    echo "CurrentDemand : $cd"
    echo "selected_proto: $sp"
    echo "SessionStarted / SessionFinished : $sstart / $sfin"
    echo "OCPP TransactionEvent Started/Ended : $txs / $txe"
    echo "========================================================================"
  } | tee -a "$SUMMARY"
}

trap 'log "collector exiting; cleanup"; kill_manager; pkill -f "mosquitto_sub -h localhost -t everest" 2>/dev/null' EXIT

if $SWEEP_MODE; then
  log "=== EVIDS normal-session collector START (sweep mode): $ROUNDS session(s) @ ${TARGET_CURRENT}A/${TARGET_VOLTAGE}V, cfg=$CFG ==="
else
  log "=== EVIDS normal-session collector START: $ROUNDS rounds x ${ROUND_SECS}s ==="
fi
ensure_ev0; ensure_broker; ensure_csms

for rnd in $(seq 1 "$ROUNDS"); do
  ts=$(date +%Y%m%d_%H%M%S)
  if $SWEEP_MODE; then
    ROUND_LOG="$DATA/normal_I${TARGET_CURRENT}A_${ts}.log"
    echo "# EVIDS_META target_current_A=${TARGET_CURRENT} target_voltage_V=${TARGET_VOLTAGE} session=${rnd}/${ROUNDS} cfg=$(basename "$CFG") capture_format='-F %I %t %p'" > "$ROUND_LOG"
  else
    ROUND_LOG="$DATA/normal_${ts}.log"
  fi
  log "########## ROUND $rnd/$ROUNDS START -> $ROUND_LOG ##########"
  ensure_ev0; ensure_broker; ensure_csms

  csms_off=$(wc -l < "$CSMS_LOG" 2>/dev/null || echo 0)

  # whole-hour everest/# capture (master file). -F adds a per-line ISO8601
  # timestamp ahead of "<topic> <payload>" (plain -v had no line-level
  # timestamp; only some payloads carry one internally).
  timeout "$ROUND_SECS" mosquitto_sub -h localhost -t 'everest/#' -F '%I %t %p' >> "$ROUND_LOG" 2>&1 &
  cap_pid=$!
  log "round capture started (pid $cap_pid), driving charging sessions..."

  # keep re-triggering charging sessions until the capture window ends
  # (sweep mode: stop after exactly one session, see --current above)
  cyc=0
  while kill -0 "$cap_pid" 2>/dev/null; do
    cyc=$((cyc+1))
    log "-- round $rnd cycle $cyc: starting manager (charging session)"
    run_session_cycle
    kill -0 "$cap_pid" 2>/dev/null || break
    if $SWEEP_MODE; then
      log "  sweep mode: single session per round, stopping capture"
      kill "$cap_pid" 2>/dev/null
      break
    fi
    sleep 2
  done

  wait "$cap_pid" 2>/dev/null
  kill_manager

  # append this round's OCPP CSMS events (TransactionEvent etc.) into master file
  {
    echo ""
    echo "===================== OCPP CSMS EVENTS (round $rnd) ====================="
    tail -n +"$((csms_off+1))" "$CSMS_LOG" 2>/dev/null
  } >> "$ROUND_LOG"

  log "########## ROUND $rnd/$ROUNDS DONE ($cyc cycles) ##########"
  summarize "$ROUND_LOG" "$rnd"

  # copy master log + summary to host mount (persists past docker rm; host-editable)
  mkdir -p "$HOSTDIR"
  if cp "$ROUND_LOG" "$HOSTDIR/" 2>/dev/null; then
    cp "$SUMMARY" "$HOSTDIR/" 2>/dev/null
    chown 1003:1003 "$HOSTDIR/$(basename "$ROUND_LOG")" "$HOSTDIR/$(basename "$SUMMARY")" 2>/dev/null
    log "copied master log -> $HOSTDIR/$(basename "$ROUND_LOG") ($(du -h "$ROUND_LOG" | cut -f1))"
  else
    log "WARN: failed to copy master log to $HOSTDIR"
  fi

  # inter-round cleanup
  kill_manager
  sleep 3
done

log "=== ALL $ROUNDS ROUNDS COMPLETE. data in $DATA ==="
