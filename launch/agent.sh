#!/usr/bin/env bash
# Profile "agent": DFlash2 drafter (k=7) + all sm_86 overlays. Best for code-heavy agent streams
# w8dense = int8 per-channel dense projections (+15% decode, NLL unchanged, top-1 agreement 98.2% vs 98.6% A/A);
# for BF16-exact dense weights pass OVERLAYS without it (see REPORT.md).
# (~400-430 tok/s on code, single stream); prose is ~10% slower than launch/general.sh and 4-stream prose ~-25%.
HERE=$(cd "$(dirname "$0")" && pwd)
export SPEC=${SPEC:-dflash2} MNBT=${MNBT:-8192} OVERLAYS=${OVERLAYS:-skinny86,hostar_ce,dflash2,draftw8,qsa86,w8dense}
exec "$HERE/serve.sh" "$@"
