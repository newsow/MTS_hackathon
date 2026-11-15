#!/usr/bin/env bash
# Read-only live view of the 3-pass runs FT_converter_V4_3ep (GPU 1) and LoRA_converter_V4_3ep (GPU 0)
# plus N01_lora_converter_V4 while it is still running.
#   bash scripts/watch_full_v4.sh
# Panes: 1) FT_converter_V4_3ep log  2) LoRA_converter_V4_3ep log  3) metrics of all runs (every 30 s)  4) GPUs (every 5 s)
# Only reads files and nvidia-smi; training runs in tmux session "full_v4" and is not affected.
# Leave the view: Ctrl+B, then D (English keyboard layout), or just close the window.
set -euo pipefail

LOGS=/srv/mlteam/logs/queue_full_v4
OLD=/srv/mlteam/logs/queue_lines_v4
SESSION=watch_full_v4
FT="$LOGS/FT_converter_V4_3ep.log"
LORA="$LOGS/LoRA_converter_V4_3ep.log"

if [ -n "${TMUX:-}" ]; then
  echo "You are inside tmux already. Detach first (Ctrl+B, then D) and run this again." >&2
  exit 1
fi
if tmux has-session -t "$SESSION" 2>/dev/null; then
  exec tmux attach -t "$SESSION"
fi
mkdir -p "$LOGS" 2>/dev/null || true

metrics_cmd="watch -n 30 -t 'echo \"== queue (updated \$(date +%H:%M:%S))\"; for s in $LOGS/queue_status.json; do echo \"-- \$s\"; grep -A3 \"running\|finished\" \$s 2>/dev/null | cut -c1-160 || echo \"not started yet\"; done; echo; echo \"== dev/val metrics and best checkpoints\"; cat $LOGS/*.log $OLD/N01_lora_converter_V4.log ${OLD}_n06/N06_FT_converter_V4.log 2>/dev/null | tr \"\\r\" \"\\n\" | grep \"\\[METRICS\\]\\|\\[BEST\\]\\|Training done\\|Traceback\\|Error\" | cut -c1-230 | tail -n 25'"
gpu_cmd="watch -n 5 -t 'nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu,clocks.sm --format=csv'"

tmux new-session -d -s "$SESSION" "echo '== FT_converter_V4_3ep (GPU 1; waits while GPU 1 is busy)'; tail -n 40 -F $FT 2>/dev/null"
tmux split-window -t "$SESSION" -v "echo '== LoRA_converter_V4_3ep (GPU 0; starts after N01_lora_converter_V4 ends)'; tail -n 40 -F $LORA 2>/dev/null"
tmux split-window -t "$SESSION" -v "$metrics_cmd"
tmux split-window -t "$SESSION" -v "$gpu_cmd"
tmux select-layout -t "$SESSION" even-vertical
exec tmux attach -t "$SESSION"
