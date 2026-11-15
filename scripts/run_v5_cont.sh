#!/usr/bin/env bash
# Continue the two 3-pass V4 models on V5 data:
#   FT_converter_V4_3ep_plusV5    FT_converter_V4_3ep/model_best   + 253 steps of V5, lr 1e-5   (all weights)
#   LoRA_converter_V4_3ep_plusV5  LoRA_converter_V4_3ep/model_best + 253 steps of V5, lr 5e-5   (LoRA adapter)
# Exactly the recipe of FT_converter_V4_4ep / LoRA_converter_V4_4ep (253 steps, half lr, warmup 13, cosine,
# seed 45, dev checks at 127 and 253, val on the best), only the data differ (V5 instead of V4).
# So  plusV5 - 4ep  = the effect of V5 data alone.
# GPU: each job takes the first FREE card (>= 30 GB free, GPU 1 checked first); a job waits while both are busy.
#
# Run it yourself on the server from /srv/mlteam/git/MTS_hachathon_lines_v4 after `git pull`:
#   bash scripts/run_v5_cont.sh            both jobs
#   bash scripts/run_v5_cont.sh ft         only FT_converter_V4_3ep_plusV5
#   bash scripts/run_v5_cont.sh lora       only LoRA_converter_V4_3ep_plusV5
# V5 = V5 Cleaned (data_v5/train_fit.jsonl in the repo, 4 237 rows = 3 732 official (30 with corrected answers)
# + 316 state synthetic + 189 ASR-noisy copies; see data_v5/SOURCE_README.md).
# tmux session "v5_cont", logs in /srv/mlteam/logs/queue_v5_cont/. The 3ep runs are only read.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
WHAT="${1:-both}"
LOGS=/srv/mlteam/logs/queue_v5_cont
SESSION=v5_cont
ART=/srv/mlteam/artifacts
export HF_HOME="${HF_HOME:-/srv/mlteam/shared/hf}"

say() { printf '\n== %s\n' "$*"; }
fail() { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }

case "$WHAT" in
  both) NAMES="FT_converter_V4_3ep_plusV5 LoRA_converter_V4_3ep_plusV5" ;;
  ft)   NAMES="FT_converter_V4_3ep_plusV5" ;;
  lora) NAMES="LoRA_converter_V4_3ep_plusV5" ;;
  *) fail "argument must be both, ft or lora" ;;
esac

say "Code"
echo "branch: $(git rev-parse --abbrev-ref HEAD)  commit: $(git rev-parse --short HEAD)"
[ -z "$(git status --porcelain --untracked-files=no)" ] || fail "uncommitted changes in $ROOT"
grep -q '"v5"' fast/train.py || fail "fast/train.py has no --data v5: run git pull first"

say "V5 data"
V5_SHA="b07f94a8ae9e1cdee98d28ed078c644d6a06d42ecae522b7595399e86afe15df"  # V5 Cleaned, data_v5/SOURCE_README.md
[ -s data_v5/train_fit.jsonl ] || fail "data_v5/train_fit.jsonl not found: run git pull (it is in the repo)"
echo "$V5_SHA  data_v5/train_fit.jsonl" | sha256sum -c --quiet || fail "data_v5/train_fit.jsonl checksum mismatch (expected V5 Cleaned b07f94a8…)"
echo "V5 Cleaned: $(wc -l < data_v5/train_fit.jsonl) rows, sha256 b07f94a8… OK"
# shellcheck disable=SC1091
source .venv/bin/activate
python - <<'EOF' || fail "V5 failed the checks above (nothing was started)"
import json
from pathlib import Path
from fast.data_official import load_official
data, manifest = load_official(Path("."), "v5")
c = manifest["v5_composition"]
print("checks passed: no dev/val calls, no dev/val accounts, real rows match the official gold, synthetic rows reuse no dev/val lines")
print("composition:", json.dumps(c, ensure_ascii=False))
print(f"253 steps x 16 calls = {253 * 16} calls = {253 * 16 / c['rows']:.2f} passes over V5")
EOF

say "Start points must be finished 3ep runs"
for n in $NAMES; do
  case "$n" in
    FT_*)   P=$ART/FT_converter_V4_3ep;   F=model.safetensors ;;
    LoRA_*) P=$ART/LoRA_converter_V4_3ep; F=adapter_model.safetensors ;;
  esac
  [ -s "$P/val_metrics.json" ] || fail "$(basename "$P") has no val_metrics.json: not finished"
  [ -s "$P/model_best/$F" ] || fail "no $F in $P/model_best"
  echo "$n <- $(basename "$P")/model_best (step $(python -c "import json;print(json.load(open('$P/checkpoint_selection.json'))['step'])"), sha256 $(sha256sum "$P/model_best/$F" | cut -c1-16)…)"
  [ ! -e "$ART/$n" ] || fail "$ART/$n already exists (the queue would skip it)"
done

say "Tests and disk"
python -m unittest discover -s fast/tests -t . 2>&1 | tail -3
df -h $ART | tail -1
free_gb=$(df -BG --output=avail $ART | tail -1 | tr -dc '0-9')
[ "$free_gb" -ge 15 ] || fail "less than 15 GB free in $ART"

say "GPUs (each job takes the first card with >= 30 GB free; GPU 1 first)"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv
free_list=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$2 >= 30000 {print $1}' | tr '\n' ' ')
if [ -n "$free_list" ]; then echo "free now: GPU $free_list"; else echo "no GPU is free now -> jobs wait in the queue"; fi
tmux has-session -t "$SESSION" 2>/dev/null && fail "tmux session $SESSION already exists (tmux attach -t $SESSION)"

say "Start"
mkdir -p "$LOGS"
JOBS="$LOGS/jobs_$WHAT.json"
python - "$JOBS" $NAMES <<'EOF'
import json, sys
spec = json.load(open("fast/jobs_v5_cont.json"))
spec["jobs"] = [j for j in spec["jobs"] if j["name"] in sys.argv[2:]]
json.dump(spec, open(sys.argv[1], "w"), indent=1)
print("jobs:", ", ".join(j["name"] for j in spec["jobs"]))
EOF
tmux new-session -d -s "$SESSION" -c "$ROOT" \
  "source .venv/bin/activate && export HF_HOME=$HF_HOME && python -u -m fast.queue $JOBS 2>&1 | tee -a $LOGS/queue_runner.log"
echo "Started tmux session '$SESSION'."
cat <<EOF

Watch (read-only): bash scripts/watch_v5_cont.sh
Or: tail -f $LOGS/FT_converter_V4_3ep_plusV5.log
Do NOT press Ctrl+C inside 'tmux attach -t $SESSION' (that stops training). Detach: Ctrl+B, then D (English layout).
EOF
