#!/usr/bin/env bash
# Serve the agent profile (SPEC=dflash2, the profile's overlays = the exact target build the drafter serves with)
# plus the tapdump overlay, with the dump directory mounted read-write. Used for BOTH data steps of a round:
# gen_data.py (dump disarmed: inert) and dump_taps.py (arms it by creating <dir>/ARMED while it runs).
#   tools/drafter/serve_tapdump.sh [extra vLLM flags]
#   env: DUMP_HOST_DIR [~/ai/data/drafter/tapdump]   OVERLAYS [agent.sh default]   + every launch/serve.sh variable
# Rebuilds patches/tapdump/model.py first if patches/pov/model.py changed since the overlay was built.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
DUMP_HOST_DIR=${DUMP_HOST_DIR:-$HOME/ai/data/drafter/tapdump}
want=$(sha256sum "$ROOT/patches/pov/model.py" | cut -d' ' -f1)
have=$(cut -d' ' -f1 "$ROOT/patches/tapdump/base.sha256" 2>/dev/null || true)
if [ "$want" != "$have" ]; then
  echo "patches/pov/model.py changed since patches/tapdump/model.py was built; rebuilding (patches/tapdump/apply.sh)"
  "$ROOT/patches/tapdump/apply.sh"
fi
mkdir -p "$DUMP_HOST_DIR/chunks"   # created by us, not the container's root, so dump_taps.py can delete chunk files
rm -f "$DUMP_HOST_DIR/ARMED"
# the agent profile's default overlay list, read from launch/agent.sh so the two never drift apart
AGENT_OVERLAYS=$(sed -n 's/.*OVERLAYS=\${OVERLAYS:-\([^}]*\)}.*/\1/p' "$ROOT/launch/agent.sh")
[ -n "$AGENT_OVERLAYS" ] || { echo "could not read the default OVERLAYS from launch/agent.sh"; exit 1; }
export OVERLAYS="${OVERLAYS:-$AGENT_OVERLAYS},tapdump"   # tapdump LAST: its model.py replaces pov's
export EXTRA_ENV="${EXTRA_ENV:-} -v $DUMP_HOST_DIR:/tapdump-out -e QWEN4_TAP_DUMP_DIR=/tapdump-out"
exec "$ROOT/launch/agent.sh" "$@"
