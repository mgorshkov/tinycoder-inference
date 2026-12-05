#!/usr/bin/env bash
# ada_blackwell_receipt.sh — kept so existing instructions keep working.
# The receipt now covers every compute capability from sm_70 to sm_121; this is
# a thin wrapper over scripts/gpu_receipt.sh (see that file for the contract).
exec "$(dirname "$0")/gpu_receipt.sh" "$@"
