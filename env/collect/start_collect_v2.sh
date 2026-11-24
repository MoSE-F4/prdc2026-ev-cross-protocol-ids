#!/usr/bin/env bash
# Launch the evids-collect-v2 tmux session (idempotent) with 3 windows.
# Full 75-session multi-axis sweep runs for a couple of hours (durations vary
# 45-260s/session) - meant to run detached in tmux, same pattern as
# start_collect.sh/start_current_sweep.sh.
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SES=evids-collect-v2
DATA=/root/data
PLAN_CSV=${1:-$DATA/sweep_plan_v2.csv}
OUT_DIR=${2:-/workspace/data/normal_v2_$(date +%Y%m%d)}
START_SEQ=${3:-1}
END_SEQ=${4:-0}
mkdir -p "$DATA"
: > "$DATA/_live_manager.log"

if tmux has-session -t "$SES" 2>/dev/null; then
  echo "tmux session '$SES' already exists (not recreating)."
  tmux list-windows -t "$SES"
  exit 0
fi

tmux new-session -d -s "$SES" -n orchestrator \
  "bash $SCRIPT_DIR/collect_v2.sh '$PLAN_CSV' '$OUT_DIR' $START_SEQ $END_SEQ 2>&1 | tee -a $DATA/collect_v2_console.log; echo '[orchestrator finished] press enter'; read"
tmux new-window -t "$SES" -n manager "tail -F $DATA/_live_manager.log"
tmux new-window -t "$SES" -n mqtt-live \
  "while true; do mosquitto_sub -h localhost -t 'everest/#' -F '%I %t %p' 2>/dev/null; sleep 2; done"

tmux select-window -t "$SES:orchestrator"
echo "tmux session '$SES' started (plan=$PLAN_CSV out=$OUT_DIR seq=[$START_SEQ..${END_SEQ:-end}]):"
tmux list-windows -t "$SES"
