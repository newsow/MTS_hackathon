#!/usr/bin/env bash
# Final candidates: Qwen3-0.6B trained FROM SCRATCH on all of V4, lines converter, 3 passes (759 steps).
#   FT_converter_V4_3ep    all weights, lr 2e-5 (best night knob, N06)        GPU 1
#   LoRA_converter_V4_3ep  LoRA r=64, lr 1e-4 (exact R3f / R4 recipe)         GPU 0
# Run it yourself on the server from the clone of branch lines-v4-n01-n06, after `git pull`:
#   bash scripts/run_full_v4.sh                  queue them; each starts when its GPU has 26 GB free
#   bash scripts/run_full_v4.sh --stop-short-n06 also stop the short 300-step N06_FT_converter_V4,
#                                                but only after its step-150 dev check is saved
# N01_lora_converter_V4 (GPU 0, tmux "lines_v4") is never touched: the LoRA job waits until it ends.
# The queue runs in tmux session "full_v4", logs in /srv/mlteam/logs/queue_full_v4/.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
LOGS=/srv/mlteam/logs/queue_full_v4
SESSION=full_v4
SHORT=/srv/mlteam/artifacts/N06_FT_converter_V4
V4_SHA="b079e148b1e2c41076498bebec134c2829f266aa9ae7c234610d25ce527b70bd"
export HF_HOME="${HF_HOME:-/srv/mlteam/shared/hf}"

say() { printf '\n== %s\n' "$*"; }
fail() { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }

say "Code"
echo "branch: $(git rev-parse --abbrev-ref HEAD)  commit: $(git rev-parse --short HEAD)"
[ -z "$(git status --porcelain --untracked-files=no)" ] || fail "uncommitted changes in $ROOT"
[ -f fast/jobs_full_v4.json ] || fail "fast/jobs_full_v4.json missing: run git pull first"

say "Environment, data, tests"
# shellcheck disable=SC1091
source .venv/bin/activate
(cd docs/data/official_v2_1 && grep -v 'ANSWERS_v2.md\|CHECKSUMS.txt' CHECKSUMS.txt | sed 's/  case_metrics.py$/  case_metrics_original.py/' | sha256sum -c --quiet) || fail "official package checksum mismatch"
echo "$V4_SHA  data_v4/train_fit.jsonl" | sha256sum -c --quiet || fail "data_v4 checksum mismatch"
python -m unittest discover -s fast/tests -t . 2>&1 | tail -3

say "Disk (full model is 2.4 GB per saved version, about 12 GB for this run)"
df -h /srv/mlteam/artifacts | tail -1
free_gb=$(df -BG --output=avail /srv/mlteam/artifacts | tail -1 | tr -dc '0-9')
[ "$free_gb" -ge 20 ] || fail "less than 20 GB free in /srv/mlteam/artifacts"

for d in FT_converter_V4_3ep LoRA_converter_V4_3ep; do
  [ ! -e "/srv/mlteam/artifacts/$d" ] || fail "/srv/mlteam/artifacts/$d already exists (the queue would skip it)"
done
tmux has-session -t "$SESSION" 2>/dev/null && fail "tmux session $SESSION already exists (tmux attach -t $SESSION)"

if [ "${1:-}" = "--stop-short-n06" ]; then
  say "Stop the short 300-step N06_FT_converter_V4 (GPU 1)"
  [ -f "$SHORT/dev_step_000150/dev_metrics.json" ] || fail "its step-150 dev check is not saved yet; wait for [METRICS] dev step 150"
  [ -d "$SHORT/dev_step_000150/model" ] || fail "its step-150 model is still being saved; try again in a minute"
  tmux kill-session -t lines_v4_n06 2>/dev/null && echo "closed tmux session lines_v4_n06" || true
  sleep 5
  if pgrep -f -- "--output $SHORT --" >/dev/null; then
    pkill -f -- "--output $SHORT --" && echo "stopped the remaining N06 training process"
    sleep 10
  fi
  pgrep -af -- "--output $SHORT --" && fail "N06 process still alive, check: nvidia-smi"
  echo "short N06 stopped; its traces stay in $SHORT (training_log, dev_step_000150 with metrics, answers, model)"
  echo "stopped by run_full_v4.sh at $(date -Is) after the step-150 dev check" > "$SHORT/STOPPED_EARLY.txt"
fi

say "GPUs"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv

say "Start"
mkdir -p "$LOGS"
tmux new-session -d -s "$SESSION" -c "$ROOT" \
  "source .venv/bin/activate && export HF_HOME=$HF_HOME && python -u -m fast.queue fast/jobs_full_v4.json 2>&1 | tee -a $LOGS/queue_runner.log"
echo "Started tmux session '$SESSION'. A job waits while its GPU has less than 26 GB free."
cat <<EOF

Live view (read-only): bash scripts/watch_full_v4.sh
Or: tail -f $LOGS/FT_converter_V4_3ep.log
    tail -f $LOGS/LoRA_converter_V4_3ep.log
    cat $LOGS/queue_status.json
Do NOT press Ctrl+C inside 'tmux attach -t $SESSION' (that stops the queue). Detach: Ctrl+B, then D (English layout).
EOF
