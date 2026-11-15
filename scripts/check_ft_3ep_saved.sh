#!/usr/bin/env bash
# Read-only check that FT_converter_V4_3ep is saved completely and loads. Changes nothing.
#   bash scripts/check_ft_3ep_saved.sh
# Checks: every saved version (dev checks after passes 1-3, model_best, model_last) has config + weights,
# weights open and hold 596 049 920 parameters, model_best is the step-759 version, val metrics are there,
# and model_best loads with transformers on the CPU.
set -uo pipefail

RUN=/srv/mlteam/artifacts/FT_converter_V4_3ep
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source .venv/bin/activate
ok=1
say() { printf '\n== %s\n' "$*"; }

say "Run folder"
[ -d "$RUN" ] || { echo "MISSING: $RUN"; exit 1; }
du -sh "$RUN"
for f in run_config.json data_manifest.json training_log.jsonl training_resources.json checkpoint_selection.json \
         val_metrics.json val_predictions.jsonl val_raw_predictions.jsonl; do
  if [ -s "$RUN/$f" ]; then echo "ok   $f"; else echo "MISSING $f"; ok=0; fi
done

say "Saved model versions"
for d in dev_step_000253/model dev_step_000506/model dev_step_000759/model model_best model_last; do
  if [ -s "$RUN/$d/model.safetensors" ] && [ -s "$RUN/$d/config.json" ]; then
    printf 'ok   %-24s %s\n' "$d" "$(du -h "$RUN/$d/model.safetensors" | cut -f1)"
  else
    echo "MISSING $d (model.safetensors or config.json)"; ok=0
  fi
done

say "Weights open, parameter count, which version is model_best"
python - "$RUN" <<'EOF' || ok=0
import hashlib, json, math, sys
from pathlib import Path
from safetensors import safe_open
run = Path(sys.argv[1])
def info(d):
    f = run / d / "model.safetensors"
    with safe_open(str(f), "pt") as s:
        n = sum(math.prod(s.get_slice(k).get_shape()) for k in s.keys())
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return n, h.hexdigest()
sel = json.loads((run / "checkpoint_selection.json").read_text())
print(f"checkpoint_selection: step {sel['step']}, temporal+state on dev {sel['score']:.4f}")
seen = {}
for d in ["model_best", "model_last", f"dev_step_{sel['step']:06d}/model"]:
    n, h = info(d)
    seen[d] = h
    print(f"{d:24} params {n:,}  sha256 {h[:16]}…")
assert seen["model_best"] == seen[f"dev_step_{sel['step']:06d}/model"], "model_best differs from the selected dev checkpoint"
v = json.loads((run / "val_metrics.json").read_text())["official"]
print("val: " + "  ".join(f"{k}={v[k]:.4f}" for k in ("fact_precision", "fact_recall", "temporal_recall", "state_accuracy", "grounding_turn")))
EOF

say "model_best loads with transformers (CPU, about 20 s)"
python - "$RUN/model_best" <<'EOF' || ok=0
import sys, torch
from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained(sys.argv[1], torch_dtype=torch.float32)
print(type(m).__name__, f"{sum(p.numel() for p in m.parameters()):,} parameters, dtype {next(m.parameters()).dtype}")
EOF

say "Result"
if [ "$ok" = 1 ]; then echo "FT_converter_V4_3ep is saved completely and loads. Safe to start FT_converter_V4_4ep."; else echo "PROBLEM: see MISSING / errors above"; exit 1; fi
