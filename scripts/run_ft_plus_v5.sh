#!/usr/bin/env bash
# FT_converter_V4_3ep_plusV5: FT_converter_V4_3ep/model_best + one more pass (253 steps) on V5 Cleaned.
# Same as: bash scripts/run_v5_cont.sh ft   (all checks and the launch live there).
# If scripts/run_v5_cont.sh (both jobs) is already running, this one stops with "tmux session v5_cont already exists":
# then FT_converter_V4_3ep_plusV5 is already queued or running and nothing more is needed.
#   bash scripts/run_ft_plus_v5.sh
exec bash "$(dirname "$0")/run_v5_cont.sh" ft
