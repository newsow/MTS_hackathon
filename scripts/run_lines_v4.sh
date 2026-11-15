#!/usr/bin/env bash
# Launch N01_lora_converter_V4 / N06_FT_converter_V4 (N01 and N06 recipes + lines converter + data V4, official v2.1 gold) on the GPU server.
# Run it yourself on the server from the clone of branch lines-v4-n01-n06:
#   bash scripts/run_lines_v4.sh
# It only checks, then starts the queue in a detached tmux session "lines_v4". Nothing else is changed.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
R4="${R4:-/srv/mlteam/artifacts/R4_lora_v3_lines_kaggle/model_best}"
R4_SHA="8eac37631f4616524621c60dc7c69f4d818ca98a440aa5c1eb7b7026de7a5fd3"
V4_SHA="b079e148b1e2c41076498bebec134c2829f266aa9ae7c234610d25ce527b70bd"
LOGS=/srv/mlteam/logs/queue_lines_v4
SESSION=lines_v4
export HF_HOME="${HF_HOME:-/srv/mlteam/shared/hf}"

say() { printf '\n== %s\n' "$*"; }
fail() { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }

say "Code"
echo "folder: $ROOT"
echo "branch: $(git rev-parse --abbrev-ref HEAD)  commit: $(git rev-parse --short HEAD)"
[ -z "$(git status --porcelain --untracked-files=no)" ] || fail "uncommitted changes in $ROOT"

say "Python environment"
[ -e .venv ] || ln -s ../MTS_hachathon/.venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -c "import torch, transformers, peft; print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__, '| cuda', torch.cuda.is_available())"

say "Data checksums (official package v2.1 + V4)"
(cd docs/data/official_v2_1 && grep -v 'ANSWERS_v2.md\|CHECKSUMS.txt' CHECKSUMS.txt | sed 's/  case_metrics.py$/  case_metrics_original.py/' | sha256sum -c --quiet) || fail "official package checksum mismatch"
echo "$V4_SHA  data_v4/train_fit.jsonl" | sha256sum -c --quiet || fail "data_v4 checksum mismatch"
echo "official package and V4: OK"

say "R4 adapter (start point of N01_lora_converter_V4)"
[ -f "$R4/adapter_model.safetensors" ] || fail "R4 adapter not found in $R4 (upload it first, see fast/LINES_V4_RUNS.md)"
echo "$R4_SHA  $R4/adapter_model.safetensors" | sha256sum -c --quiet || fail "R4 adapter checksum mismatch"
echo "R4: OK"

say "Unit tests (CPU)"
python -m unittest discover -s fast/tests -t . 2>&1 | tail -3

say "Free GPUs (each job waits for 26 GB free on its GPU)"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv
for d in N06_FT_converter_V4 N01_lora_converter_V4; do
  [ ! -e "/srv/mlteam/artifacts/$d" ] || echo "NOTE: /srv/mlteam/artifacts/$d already exists, the queue will SKIP this job"
done

say "Start"
tmux has-session -t "$SESSION" 2>/dev/null && fail "tmux session $SESSION already exists (tmux attach -t $SESSION)"
mkdir -p "$LOGS"
tmux new-session -d -s "$SESSION" -c "$ROOT" \
  "source .venv/bin/activate && export HF_HOME=$HF_HOME && python -u -m fast.queue fast/jobs_lines_v4.json 2>&1 | tee -a $LOGS/queue_runner.log"
echo "Started tmux session '$SESSION'."
cat <<EOF

Live view of everything (read-only):  bash scripts/watch_lines_v4.sh
Or single commands (Ctrl+C in these only closes the view):
  cat $LOGS/queue_status.json
  tail -f $LOGS/N06_FT_converter_V4.log
  tail -f $LOGS/N01_lora_converter_V4.log
  grep -h "\[METRICS\]\|\[BEST\]" $LOGS/*.log
Do NOT press Ctrl+C inside 'tmux attach -t $SESSION' (that stops the queue). Detach: Ctrl+B, then D.
EOF
