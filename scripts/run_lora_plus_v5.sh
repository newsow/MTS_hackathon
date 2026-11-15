#!/usr/bin/env bash
# LoRA_converter_V4_3ep_plusV5: LoRA_converter_V4_3ep/model_best + one more pass (253 steps) on V5 Cleaned.
# Same as: bash scripts/run_v5_cont.sh lora   (all checks and the launch live there).
# If scripts/run_v5_cont.sh (both jobs) is already running, this one stops with "tmux session v5_cont already exists":
# then LoRA_converter_V4_3ep_plusV5 is already queued or running and nothing more is needed.
#   bash scripts/run_lora_plus_v5.sh
exec bash "$(dirname "$0")/run_v5_cont.sh" lora
