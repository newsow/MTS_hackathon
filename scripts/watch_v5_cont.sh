#!/usr/bin/env bash
# Read-only live view of the V5 continuations (tmux session "v5_cont" is not affected).
#   bash scripts/watch_v5_cont.sh
# Panes: 1) FT_converter_V4_3ep_plusV5  2) LoRA_converter_V4_3ep_plusV5  3) metrics: 3ep, 4ep (V4 control) and plusV5  4) GPUs
# Leave: Ctrl+B, then D (English keyboard layout), or close the window.
set -euo pipefail
L=/srv/mlteam/logs
FT=$L/queue_v5_cont/FT_converter_V4_3ep_plusV5.log
LORA=$L/queue_v5_cont/LoRA_converter_V4_3ep_plusV5.log
SESSION=watch_v5_cont
if [ -n "${TMUX:-}" ]; then echo "You are inside tmux already. Detach first (Ctrl+B, then D)." >&2; exit 1; fi
if tmux has-session -t "$SESSION" 2>/dev/null; then exec tmux attach -t "$SESSION"; fi
FILES="$L/queue_full_v4/FT_converter_V4_3ep.log $L/queue_ft_4ep/FT_converter_V4_4ep.log $FT $L/queue_full_v4/LoRA_converter_V4_3ep.log $L/queue_lora_4ep/LoRA_converter_V4_4ep.log $LORA"
metrics_cmd="watch -n 30 -t 'echo \"== metrics (updated \$(date +%H:%M:%S)): 3ep -> 4ep (V4 control) -> plusV5\"; for f in $FILES; do [ -f \$f ] || continue; echo \"-- \$(basename \$f .log)\"; cat \$f | tr \"\\r\" \"\\n\" | grep \"\\[METRICS\\]\\|Traceback\\|Error\" | sed \"s/fact_//g; s/grounding_turn/G/; s/temporal_recall/T/; s/state_accuracy/S/; s/  dated_all=[0-9.]*//\" | cut -c1-190 | tail -n 3; done'"
gpu_cmd="watch -n 5 -t 'nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu,clocks.sm --format=csv'"
tmux new-session -d -s "$SESSION" "echo '== FT_converter_V4_3ep_plusV5 (first free GPU)'; tail -n 30 -F $FT 2>/dev/null"
tmux split-window -t "$SESSION" -v "echo '== LoRA_converter_V4_3ep_plusV5 (first free GPU)'; tail -n 30 -F $LORA 2>/dev/null"
tmux split-window -t "$SESSION" -v "$metrics_cmd"
tmux split-window -t "$SESSION" -v "$gpu_cmd"
tmux select-layout -t "$SESSION" even-vertical
exec tmux attach -t "$SESSION"
