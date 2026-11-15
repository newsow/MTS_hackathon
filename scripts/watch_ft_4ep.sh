#!/usr/bin/env bash
# Read-only live view of FT_converter_V4_4ep (GPU 1). Training runs in tmux session "ft_4ep" and is not affected.
#   bash scripts/watch_ft_4ep.sh
# Panes: 1) training log  2) dev/val metrics of 3ep and 4ep (every 30 s)  3) GPUs (every 5 s)
# Leave: Ctrl+B, then D (English keyboard layout), or close the window.
set -euo pipefail
LOGS=/srv/mlteam/logs/queue_ft_4ep
OLD=/srv/mlteam/logs/queue_full_v4/FT_converter_V4_3ep.log
SESSION=watch_ft_4ep
if [ -n "${TMUX:-}" ]; then echo "You are inside tmux already. Detach first (Ctrl+B, then D)." >&2; exit 1; fi
if tmux has-session -t "$SESSION" 2>/dev/null; then exec tmux attach -t "$SESSION"; fi
mkdir -p "$LOGS" 2>/dev/null || true
metrics_cmd="watch -n 30 -t 'echo \"== metrics (updated \$(date +%H:%M:%S)); 3ep for reference, then 4ep\"; cat $OLD $LOGS/FT_converter_V4_4ep.log 2>/dev/null | tr \"\\r\" \"\\n\" | grep \"\\[METRICS\\]\\|\\[BEST\\]\\|Training done\\|Traceback\\|Error\" | cut -c1-230 | tail -n 20'"
gpu_cmd="watch -n 5 -t 'nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu,clocks.sm --format=csv'"
tmux new-session -d -s "$SESSION" "echo '== FT_converter_V4_4ep (GPU 1)'; tail -n 40 -F $LOGS/FT_converter_V4_4ep.log 2>/dev/null"
tmux split-window -t "$SESSION" -v "$metrics_cmd"
tmux split-window -t "$SESSION" -v "$gpu_cmd"
tmux select-layout -t "$SESSION" even-vertical
exec tmux attach -t "$SESSION"
