#!/usr/bin/env bash
# FT_converter_V4_4ep: continue FT_converter_V4_3ep (all weights, lines, V4) for one more pass = 4th epoch.
#   Start:   /srv/mlteam/artifacts/FT_converter_V4_3ep/model_best (version after pass 3, step 759)
#   Recipe:  same as 3ep (AdamW, wd 0.01, clip 1.0, 16 calls/step, fp16, lines, V4) except:
#            253 steps = 1 pass, lr 1e-5 (half of 2e-5: the model is already trained), warmup 13, cosine to 0,
#            seed 45 = exactly the shuffle the 3ep run would have used for its 4th pass (42+3),
#            dev checks at steps 127 (pass 3.5) and 253 (pass 4), model saved at each, val on the best one.
#   GPU 1, tmux session "ft_4ep", logs in /srv/mlteam/logs/queue_ft_4ep/. FT_converter_V4_3ep is only read.
# Run it yourself on the server from /srv/mlteam/git/MTS_hachathon_lines_v4 after `git pull`:
#   bash scripts/run_ft_4ep.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
INIT=/srv/mlteam/artifacts/FT_converter_V4_3ep/model_best
OUT=/srv/mlteam/artifacts/FT_converter_V4_4ep
LOGS=/srv/mlteam/logs/queue_ft_4ep
SESSION=ft_4ep
V4_SHA="b079e148b1e2c41076498bebec134c2829f266aa9ae7c234610d25ce527b70bd"
export HF_HOME="${HF_HOME:-/srv/mlteam/shared/hf}"

say() { printf '\n== %s\n' "$*"; }
fail() { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }

say "Code"
echo "branch: $(git rev-parse --abbrev-ref HEAD)  commit: $(git rev-parse --short HEAD)"
[ -z "$(git status --porcelain --untracked-files=no)" ] || fail "uncommitted changes in $ROOT"
grep -q -- "--init-model" fast/train.py || fail "fast/train.py has no --init-model: run git pull first"

say "Environment, data, tests"
# shellcheck disable=SC1091
source .venv/bin/activate
echo "$V4_SHA  data_v4/train_fit.jsonl" | sha256sum -c --quiet || fail "data_v4 checksum mismatch"
python -m unittest discover -s fast/tests -t . 2>&1 | tail -3

say "Start point: FT_converter_V4_3ep/model_best"
[ -s "$INIT/model.safetensors" ] && [ -s "$INIT/config.json" ] || fail "no saved model in $INIT (run scripts/check_ft_3ep_saved.sh)"
echo "size $(du -h "$INIT/model.safetensors" | cut -f1)  sha256 $(sha256sum "$INIT/model.safetensors" | cut -c1-16)…"
[ ! -e "$OUT" ] || fail "$OUT already exists (the queue would skip it)"

say "Disk (full model is 2.4 GB per saved version, about 10 GB for this run)"
df -h /srv/mlteam/artifacts | tail -1
free_gb=$(df -BG --output=avail /srv/mlteam/artifacts | tail -1 | tr -dc '0-9')
[ "$free_gb" -ge 15 ] || fail "less than 15 GB free in /srv/mlteam/artifacts"

say "GPUs (the job waits until GPU 1 has 26 GB free)"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv
tmux has-session -t "$SESSION" 2>/dev/null && fail "tmux session $SESSION already exists (tmux attach -t $SESSION)"

say "Start"
mkdir -p "$LOGS"
tmux new-session -d -s "$SESSION" -c "$ROOT" \
  "source .venv/bin/activate && export HF_HOME=$HF_HOME && python -u -m fast.queue fast/jobs_ft_4ep.json 2>&1 | tee -a $LOGS/queue_runner.log"
echo "Started tmux session '$SESSION'."
cat <<EOF

Watch (read-only): bash scripts/watch_ft_4ep.sh
Or: tail -f $LOGS/FT_converter_V4_4ep.log
    grep -h "\[METRICS\]\|\[BEST\]" $LOGS/FT_converter_V4_4ep.log
Do NOT press Ctrl+C inside 'tmux attach -t $SESSION' (that stops training). Detach: Ctrl+B, then D (English layout).
EOF
