#!/usr/bin/env bash
# Restart only N06_FT_converter_V4 on GPU 1 after the fp16-guard crash (3/21 skipped steps at the start).
# Run it yourself on the server from the clone of branch lines-v4-n01-n06, AFTER `git pull`:
#   bash scripts/restart_n06_v4.sh
# It does not touch N01_lora_converter_V4 (GPU 0, tmux session "lines_v4").
# The crashed attempt is kept, not deleted: its folder and log get the suffix _crash_fp16guard.
# The restart writes its log and queue status to /srv/mlteam/logs/queue_lines_v4_n06/ (tmux session "lines_v4_n06").
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
ART=/srv/mlteam/artifacts/N06_FT_converter_V4
OLD_LOG=/srv/mlteam/logs/queue_lines_v4/N06_FT_converter_V4.log
LOGS=/srv/mlteam/logs/queue_lines_v4_n06
SESSION=lines_v4_n06
V4_SHA="b079e148b1e2c41076498bebec134c2829f266aa9ae7c234610d25ce527b70bd"
export HF_HOME="${HF_HOME:-/srv/mlteam/shared/hf}"

say() { printf '\n== %s\n' "$*"; }
fail() { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }

say "Code"
echo "branch: $(git rev-parse --abbrev-ref HEAD)  commit: $(git rev-parse --short HEAD)"
[ -z "$(git status --porcelain --untracked-files=no)" ] || fail "uncommitted changes in $ROOT"
grep -q "late_skipped" fast/train.py || fail "fast/train.py has no fixed fp16 guard: run git pull first"

say "Environment and data"
# shellcheck disable=SC1091
source .venv/bin/activate
echo "$V4_SHA  data_v4/train_fit.jsonl" | sha256sum -c --quiet || fail "data_v4 checksum mismatch"
python -m unittest discover -s fast/tests -t . 2>&1 | tail -3

say "Nothing of N06 may be running"
tmux has-session -t "$SESSION" 2>/dev/null && fail "tmux session $SESSION already exists (tmux attach -t $SESSION)"
pgrep -af "fast.train.*N06_FT_converter_V4" && fail "an N06_FT_converter_V4 process is still running"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv

say "Keep the crashed attempt"
STAMP=crash_fp16guard
if [ -e "$ART" ]; then
  [ ! -e "${ART}_$STAMP" ] || fail "${ART}_$STAMP already exists, rename it by hand"
  mv "$ART" "${ART}_$STAMP" && echo "moved $ART -> ${ART}_$STAMP"
fi
if [ -e "$OLD_LOG" ]; then
  mv "$OLD_LOG" "${OLD_LOG%.log}_$STAMP.log" && echo "moved $OLD_LOG -> ${OLD_LOG%.log}_$STAMP.log"
fi

say "Start"
mkdir -p "$LOGS"
tmux new-session -d -s "$SESSION" -c "$ROOT" \
  "source .venv/bin/activate && export HF_HOME=$HF_HOME && python -u -m fast.queue fast/jobs_n06_ft_v4_restart.json 2>&1 | tee -a $LOGS/queue_runner.log"
echo "Started tmux session '$SESSION'."
cat <<EOF

Live view (read-only): tmux kill-session -t watch_lines_v4 2>/dev/null; bash scripts/watch_lines_v4.sh
Or: tail -f $LOGS/N06_FT_converter_V4.log
Do NOT press Ctrl+C inside 'tmux attach -t $SESSION' (that stops N06). Detach: Ctrl+B, then D.
EOF
