#!/usr/bin/env bash
# Launch the evids-collect tmux session (idempotent) with 3 windows.
set -u
SES=evids-collect
DATA=/root/data
ROUNDS=${1:-5}
mkdir -p "$DATA"
: > "$DATA/_live_manager.log"

if tmux has-session -t "$SES" 2>/dev/null; then
  echo "tmux session '$SES' already exists (not recreating)."
  tmux list-windows -t "$SES"
  exit 0
fi

# w0: orchestrator (broker+csms+manager cycles+capture)
tmux new-session -d -s "$SES" -n orchestrator \
  "bash /workspace/collect.sh $ROUNDS 2>&1 | tee -a $DATA/collect_console.log; echo '[orchestrator finished] press enter'; read"
# w1: live manager log
tmux new-window -t "$SES" -n manager "tail -F $DATA/_live_manager.log"
# w2: independent live MQTT view (retries until broker is up)
tmux new-window -t "$SES" -n mqtt-live \
  "while true; do mosquitto_sub -h localhost -t 'everest/#' -v 2>/dev/null; sleep 2; done"

tmux select-window -t "$SES:orchestrator"
echo "tmux session '$SES' started with windows:"
tmux list-windows -t "$SES"
