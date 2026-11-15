#!/usr/bin/env bash
# Read-only live view of the N01L / N06L queue on the GPU server.
#   bash scripts/watch_lines_v4.sh
# Opens (or re-attaches) tmux session "watch_lines_v4" with four panes:
#   1) N01L log   2) N06L log   3) metrics + queue status (every 30 s)   4) GPUs (every 5 s)
# Everything here only reads files and nvidia-smi. Ctrl+C in a pane closes that view only;
# training runs in another session ("lines_v4") and is not affected.
# Leave the view: Ctrl+B, then D.   Close it completely: tmux kill-session -t watch_lines_v4
set -euo pipefail

LOGS=/srv/mlteam/logs/queue_lines_v4
SESSION=watch_lines_v4
N01L="$LOGS/N01L_lora_R4init_lines_v4.log"
N06L="$LOGS/N06L_full_lines_v4.log"

if [ -n "${TMUX:-}" ]; then
  echo "You are inside tmux already. Detach first (Ctrl+B, then D) and run this again." >&2
  exit 1
fi
if tmux has-session -t "$SESSION" 2>/dev/null; then
  exec tmux attach -t "$SESSION"
fi
mkdir -p "$LOGS" 2>/dev/null || true

metrics_cmd="watch -n 30 -t 'echo \"== queue (updated \$(date +%H:%M:%S))\"; cat $LOGS/queue_status.json 2>/dev/null || echo \"not started yet\"; echo; echo \"== dev/val metrics and best checkpoints\"; grep -h \"\\[METRICS\\]\\|\\[BEST\\]\\|Training done\\|Traceback\\|Error\" $LOGS/*.log 2>/dev/null | cut -c1-230 | tail -n 25'"
gpu_cmd="watch -n 5 -t 'nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu,clocks.sm --format=csv'"

tmux new-session -d -s "$SESSION" "echo '== N01L (GPU 0)'; tail -n 40 -F $N01L 2>/dev/null"
tmux split-window -t "$SESSION" -v "echo '== N06L (GPU 1)'; tail -n 40 -F $N06L 2>/dev/null"
tmux split-window -t "$SESSION" -v "$metrics_cmd"
tmux split-window -t "$SESSION" -v "$gpu_cmd"
tmux select-layout -t "$SESSION" even-vertical
exec tmux attach -t "$SESSION"
