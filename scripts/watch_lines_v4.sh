#!/usr/bin/env bash
# Read-only live view of the N01_lora_converter_V4 / N06_FT_converter_V4 queue on the GPU server.
#   bash scripts/watch_lines_v4.sh
# Opens (or re-attaches) tmux session "watch_lines_v4" with four panes:
#   1) N01_lora_converter_V4 log   2) N06_FT_converter_V4 log   3) metrics + queue status (every 30 s)   4) GPUs (every 5 s)
# Everything here only reads files and nvidia-smi. Ctrl+C in a pane closes that view only;
# training runs in another session ("lines_v4") and is not affected.
# Leave the view: Ctrl+B, then D.   Close it completely: tmux kill-session -t watch_lines_v4
set -euo pipefail

LOGS=/srv/mlteam/logs/queue_lines_v4
SESSION=watch_lines_v4
N01_lora_converter_V4="$LOGS/N01_lora_converter_V4.log"
# N06_FT_converter_V4 was restarted after the fp16-guard crash (scripts/restart_n06_v4.sh) with its own log folder
LOGS_N06=/srv/mlteam/logs/queue_lines_v4_n06
N06_FT_converter_V4="$LOGS_N06/N06_FT_converter_V4.log"

if [ -n "${TMUX:-}" ]; then
  echo "You are inside tmux already. Detach first (Ctrl+B, then D) and run this again." >&2
  exit 1
fi
if tmux has-session -t "$SESSION" 2>/dev/null; then
  exec tmux attach -t "$SESSION"
fi
mkdir -p "$LOGS" "$LOGS_N06" 2>/dev/null || true

metrics_cmd="watch -n 30 -t 'echo \"== queue (updated \$(date +%H:%M:%S))\"; for s in $LOGS/queue_status.json $LOGS_N06/queue_status.json; do echo \"-- \$s\"; grep -A3 \"running\|finished\" \$s 2>/dev/null | cut -c1-160 || echo \"not started yet\"; done; echo; echo \"== dev/val metrics and best checkpoints\"; cat $LOGS/*.log $LOGS_N06/*.log 2>/dev/null | tr \"\\r\" \"\\n\" | grep \"\\[METRICS\\]\\|\\[BEST\\]\\|Training done\\|Traceback\\|Error\" | cut -c1-230 | tail -n 25'"
gpu_cmd="watch -n 5 -t 'nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu,clocks.sm --format=csv'"

tmux new-session -d -s "$SESSION" "echo '== N01_lora_converter_V4 (GPU 0)'; tail -n 40 -F $N01_lora_converter_V4 2>/dev/null"
tmux split-window -t "$SESSION" -v "echo '== N06_FT_converter_V4 (GPU 1)'; tail -n 40 -F $N06_FT_converter_V4 2>/dev/null"
tmux split-window -t "$SESSION" -v "$metrics_cmd"
tmux split-window -t "$SESSION" -v "$gpu_cmd"
tmux select-layout -t "$SESSION" even-vertical
exec tmux attach -t "$SESSION"
