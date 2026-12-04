#!/usr/bin/env bash
# Profile "agent": DFlash2 drafter (k=7) + all sm_86 overlays. Best for code-heavy agent streams
# (~400-430 tok/s on code, single stream); prose is ~10% slower than launch/general.sh and 4-stream prose ~-25%.
HERE=$(cd "$(dirname "$0")" && pwd)
export SPEC=${SPEC:-dflash2} MNBT=${MNBT:-8192} OVERLAYS=${OVERLAYS:-skinny86,hostar_ce,dflash2,draftw8,qsa86}
exec "$HERE/serve.sh" "$@"
