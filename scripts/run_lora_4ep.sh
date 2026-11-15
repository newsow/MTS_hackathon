#!/usr/bin/env bash
# LoRA_converter_V4_4ep: continue LoRA_converter_V4_3ep (LoRA r=64, lines, V4) for one more pass = 4th epoch.
#   Start:   /srv/mlteam/artifacts/LoRA_converter_V4_3ep/model_best (the adapter its dev checks selected)
#   Recipe:  same as 3ep (LoRA r=64/alpha 128/dropout 0.05 on 7 matrices, AdamW, 16 calls/step, fp16,
#            lines, V4) except: 253 steps = 1 pass, lr 5e-5 (half of 1e-4: the adapter is already trained),
#            warmup 13, cosine to 0, seed 45 = the shuffle the 3ep run would have used for its 4th pass,
#            dev checks at steps 127 (pass 3.5) and 253 (pass 4), adapter saved at each, val on the best one.
#   Same scheme as FT_converter_V4_4ep, so the two continuations compare directly.
#   GPU: the first FREE one (>= 30 GB free memory, GPU 1 checked first, it runs cooler); if both are busy the job
#   waits and starts as soon as one frees up. tmux session "lora_4ep", logs in /srv/mlteam/logs/queue_lora_4ep/.
#   LoRA_converter_V4_3ep is only read.
# Run it yourself on the server from /srv/mlteam/git/MTS_hachathon_lines_v4 after `git pull`,
# once LoRA_converter_V4_3ep has FINISHED (its val is written; until then model_best may still change):
#   bash scripts/run_lora_4ep.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PARENT=/srv/mlteam/artifacts/LoRA_converter_V4_3ep
INIT=$PARENT/model_best
OUT=/srv/mlteam/artifacts/LoRA_converter_V4_4ep
LOGS=/srv/mlteam/logs/queue_lora_4ep
SESSION=lora_4ep
V4_SHA="b079e148b1e2c41076498bebec134c2829f266aa9ae7c234610d25ce527b70bd"
export HF_HOME="${HF_HOME:-/srv/mlteam/shared/hf}"

say() { printf '\n== %s\n' "$*"; }
fail() { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }

say "Code"
echo "branch: $(git rev-parse --abbrev-ref HEAD)  commit: $(git rev-parse --short HEAD)"
[ -z "$(git status --porcelain --untracked-files=no)" ] || fail "uncommitted changes in $ROOT"
[ -f fast/jobs_lora_4ep.json ] || fail "fast/jobs_lora_4ep.json missing: run git pull first"

say "LoRA_converter_V4_3ep must be finished"
[ -s "$PARENT/val_metrics.json" ] || fail "LoRA_converter_V4_3ep has no val_metrics.json yet: it is still running (dev check or val). Wait for 'Saved to' in its log"
[ -s "$INIT/adapter_model.safetensors" ] && [ -s "$INIT/adapter_config.json" ] || fail "no adapter in $INIT"
# shellcheck disable=SC1091
source .venv/bin/activate
python - "$PARENT" <<'EOF'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
sel = json.loads((run / "checkpoint_selection.json").read_text())
steps = sorted(int(d.name.split("_")[-1]) for d in run.glob("dev_step_*"))
print(f"dev checks at steps {steps}; model_best = step {sel['step']} (temporal+state on dev {sel['score']:.4f})")
if sel["step"] != max(steps):
    print(f"NOTE: the best version is step {sel['step']}, not the last one; the continuation starts from it")
v = json.loads((run / "val_metrics.json").read_text())["official"]
print("3ep val: " + "  ".join(f"{k}={v[k]:.4f}" for k in ("fact_precision", "fact_recall", "temporal_recall", "state_accuracy", "grounding_turn")))
EOF
echo "adapter $(du -h "$INIT/adapter_model.safetensors" | cut -f1)  sha256 $(sha256sum "$INIT/adapter_model.safetensors" | cut -c1-16)…"
[ ! -e "$OUT" ] || fail "$OUT already exists (the queue would skip it)"

say "Data and tests"
echo "$V4_SHA  data_v4/train_fit.jsonl" | sha256sum -c --quiet || fail "data_v4 checksum mismatch"
python -m unittest discover -s fast/tests -t . 2>&1 | tail -3

say "GPUs (the job takes the first one with >= 30 GB free; GPU 1 is checked first)"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv
free_list=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$2 >= 30000 {print $1}' | tr '\n' ' ')
if [ -n "$free_list" ]; then echo "free now: GPU $free_list-> the job starts within 30 s"; else echo "no GPU is free now -> the job waits in the queue and starts when one frees up"; fi
tmux has-session -t "$SESSION" 2>/dev/null && fail "tmux session $SESSION already exists (tmux attach -t $SESSION)"

say "Start"
mkdir -p "$LOGS"
tmux new-session -d -s "$SESSION" -c "$ROOT" \
  "source .venv/bin/activate && export HF_HOME=$HF_HOME && python -u -m fast.queue fast/jobs_lora_4ep.json 2>&1 | tee -a $LOGS/queue_runner.log"
echo "Started tmux session '$SESSION'."
cat <<EOF

Watch both continuations (read-only): bash scripts/watch_4ep.sh
Or: tail -f $LOGS/LoRA_converter_V4_4ep.log
Do NOT press Ctrl+C inside 'tmux attach -t $SESSION' (that stops training). Detach: Ctrl+B, then D (English layout).
EOF
