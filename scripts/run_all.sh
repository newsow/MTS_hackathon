#!/usr/bin/env bash
# Unattended run on the team server, from the repository root:
#   tmux new -d -s pipeline 'bash scripts/run_all.sh; exec bash'
# Stages: environment -> data checks -> tests -> model download -> smoke on both GPUs
#         -> full LoRA v1 (GPU 0) and v2 (GPU 1) in parallel -> B0 on full val (GPU 0).
# Any failed stage stops everything after it; the log says where.
set -eo pipefail
cd "$(dirname "$0")/.."

RUN=$(date +%m%d_%H%M)
ART=/srv/mlteam/artifacts
LOGDIR=/srv/mlteam/logs/run_$RUN
mkdir -p "$LOGDIR" "$ART"
exec > >(tee -a "$LOGDIR/pipeline.log") 2>&1
export HF_HOME=/srv/mlteam/shared/hf
MODEL=Qwen/Qwen3-0.6B
REVISION=c1899de289a04d12100db370d81485cdf75e47ca

stage() { echo; echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

pair() {  # pair NAME CMD_GPU0 CMD_GPU1 : run two jobs in parallel, fail if either fails
    local name=$1; shift
    bash -c "$1" > "$LOGDIR/${name}_v1.log" 2>&1 & local p1=$!
    bash -c "$2" > "$LOGDIR/${name}_v2.log" 2>&1 & local p2=$!
    local s1=0 s2=0
    wait "$p1" || s1=$?
    wait "$p2" || s2=$?
    echo "$name: v1 exit=$s1, v2 exit=$s2 (logs: $LOGDIR/${name}_v1.log, ${name}_v2.log)"
    [ "$s1" -eq 0 ] && [ "$s2" -eq 0 ]
}

stage "Run $RUN started. Logs: $LOGDIR, results: $ART/${RUN}_*"
nvidia-smi --query-gpu=index,name,memory.used --format=csv

stage "1/8 Python 3.11 environment"
# shellcheck disable=SC1091
source "$HOME/.local/bin/env"
[ -d .venv ] || uv venv --python 3.11 .venv
# shellcheck disable=SC1091
source .venv/bin/activate

stage "2/8 Packages"
# torch 2.7.1 on PyPI is the CUDA 12.6 build (deps nvidia-*-cu12 12.6.x), the same as the
# cu126 index, but every CUDA library comes from PyPI. The cu126 index sends
# nvidia-cusparselt to pypi.nvidia.com, which timed out from this server on 14.11.
export UV_HTTP_TIMEOUT=300
retry() {
    local n
    for n in 1 2 3; do
        "$@" && return 0
        echo "Attempt $n failed: $*; retrying in 30 s"
        sleep 30
    done
    return 1
}
retry uv pip install torch==2.7.1
retry uv pip install -r requirements-training.txt
python -c "import torch; n = torch.cuda.device_count(); print(torch.__version__, 'CUDA', torch.version.cuda, torch.cuda.is_available(), n); assert torch.cuda.is_available() and n == 2, 'GPU check failed'"

stage "3/8 Data and oracle checks"
python scripts/train_v1.py --preflight-only
python scripts/train_v2.py --preflight-only

stage "4/8 Unit tests"
python -m unittest discover -s tests

stage "5/8 Download $MODEL once into $HF_HOME"
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL', revision='$REVISION'))"

stage "6/8 Smoke on real Qwen3-0.6B, both GPUs"
pair smoke \
    "python -u scripts/train_v1.py --gpu 0 --smoke --output $ART/${RUN}_smoke_v1" \
    "python -u scripts/train_v2.py --gpu 1 --smoke --output $ART/${RUN}_smoke_v2"

stage "7/8 Full LoRA training v1 (GPU 0) and v2 (GPU 1). Takes hours."
pair lora \
    "python -u scripts/train_v1.py --gpu 0 --output $ART/${RUN}_lora_v1_seed42" \
    "python -u scripts/train_v2.py --gpu 1 --output $ART/${RUN}_lora_v2_seed42"

stage "8/8 B0: untrained Qwen3-0.6B on full val (GPU 0)"
python -u scripts/eval_base.py --gpu 0 --split val --output "$ART/${RUN}_b0_val" \
    > "$LOGDIR/b0.log" 2>&1

stage "ALL DONE"
for d in "$ART/${RUN}_lora_v1_seed42" "$ART/${RUN}_lora_v2_seed42" "$ART/${RUN}_b0_val"; do
    echo "--- $d/val_metrics.json"
    python -c "import json,sys; m=json.load(open(sys.argv[1]))['official']; print({k: m[k] for k in ('fact_precision','fact_recall','temporal_recall','state_accuracy','grounding_turn')})" "$d/val_metrics.json"
done
touch "$LOGDIR/DONE"
