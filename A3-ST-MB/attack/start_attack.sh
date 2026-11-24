#!/usr/bin/env bash
# Launch the evids-attack tmux session (idempotent), 3 windows.
set -u
SES=evids-attack
DATA=/root/data
N=${1:-20}
mkdir -p "$DATA"; : > "$DATA/_attack_live_manager.log"
if tmux has-session -t "$SES" 2>/dev/null; then
  echo "tmux session '$SES' already exists"; tmux list-windows -t "$SES"; exit 0
fi
tmux new-session -d -s "$SES" -n orchestrator \
  "bash /workspace/collect_attack.sh $N 2>&1 | tee -a $DATA/attack_console.log; echo '[attack finished] enter to close'; read"
tmux new-window -t "$SES" -n manager "tail -F $DATA/_attack_live_manager.log"
tmux new-window -t "$SES" -n mqtt-live "while true; do mosquitto_sub -h localhost -t 'everest/#' -v 2>/dev/null; sleep 2; done"
tmux select-window -t "$SES:orchestrator"
echo "tmux session '$SES' started:"; tmux list-windows -t "$SES"
