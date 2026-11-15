#!/usr/bin/env bash
# Read-only live view of both 4th-epoch continuations. Training runs in tmux sessions "ft_4ep" / "lora_4ep".
#   bash scripts/watch_4ep.sh
# Panes: 1) FT_converter_V4_4ep (GPU 1)  2) LoRA_converter_V4_4ep (first free GPU)  3) metrics of 3ep and 4ep (every 30 s)  4) GPUs
# Leave: Ctrl+B, then D (English keyboard layout), or close the window.
set -euo pipefail
FT=/srv/mlteam/logs/queue_ft_4ep/FT_converter_V4_4ep.log
LORA=/srv/mlteam/logs/queue_lora_4ep/LoRA_converter_V4_4ep.log
OLD=/srv/mlteam/logs/queue_full_v4
SESSION=watch_4ep
if [ -n "${TMUX:-}" ]; then echo "You are inside tmux already. Detach first (Ctrl+B, then D)." >&2; exit 1; fi
if tmux has-session -t "$SESSION" 2>/dev/null; then exec tmux attach -t "$SESSION"; fi
metrics_cmd="watch -n 30 -t 'echo \"== metrics (updated \$(date +%H:%M:%S)): 3ep, then 4ep\"; for f in $OLD/FT_converter_V4_3ep.log $OLD/LoRA_converter_V4_3ep.log $FT $LORA; do [ -f \$f ] || continue; echo \"-- \$(basename \$f .log)\"; cat \$f | tr \"\\r\" \"\\n\" | grep \"\\[METRICS\\]\\|\\[BEST\\]\\|Traceback\\|Error\" | sed \"s/fact_//g; s/grounding_turn/G/; s/temporal_recall/T/; s/state_accuracy/S/\" | cut -c1-200 | tail -n 4; done'"
gpu_cmd="watch -n 5 -t 'nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu,clocks.sm --format=csv'"
tmux new-session -d -s "$SESSION" "echo '== FT_converter_V4_4ep (GPU 1)'; tail -n 30 -F $FT 2>/dev/null"
tmux split-window -t "$SESSION" -v "echo '== LoRA_converter_V4_4ep (first free GPU, see its first log line: --gpu N)'; tail -n 30 -F $LORA 2>/dev/null"
tmux split-window -t "$SESSION" -v "$metrics_cmd"
tmux split-window -t "$SESSION" -v "$gpu_cmd"
tmux select-layout -t "$SESSION" even-vertical
exec tmux attach -t "$SESSION"
