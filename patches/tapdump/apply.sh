#!/usr/bin/env bash
# Rebuild patches/tapdump/model.py = current patches/pov/model.py + tapdump.diff (the [tapdump]-marked lines only).
# Run after every change to patches/pov/model.py. Byte-compiles the result with the image's Python (no GPU).
#   usage: patches/tapdump/apply.sh            env: SRC=<base model.py> (default ../pov/model.py)  NOCHECK=1 skips docker
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=${SRC:-$HERE/../pov/model.py}
source "$HERE/../../launch/image.env"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
cp "$SRC" "$tmp/model.py"
if ! patch -d "$tmp" -p1 --forward --batch < "$HERE/tapdump.diff"; then
  echo "tapdump.diff no longer applies to $SRC: re-insert the two [tapdump] blocks of tapdump.diff by hand (notes/drafter-finetune-runbook.md, section 'Tap-dump overlay')"; exit 1
fi
rm -f "$tmp"/*.orig
if [ "${NOCHECK:-0}" != 1 ]; then
  docker run --rm -v "$tmp":/p:ro --entrypoint python3 "$IMAGE" -c \
    "compile(open('/p/model.py').read(), 'model.py', 'exec'); print('  ok   compiles')"
fi
cp "$tmp/model.py" "$HERE/model.py"
echo "$(sha256sum "$SRC" | cut -d' ' -f1)  base: $SRC" > "$HERE/base.sha256"
echo "wrote $HERE/model.py ($(grep -c '\[tapdump\]' "$HERE/model.py") [tapdump] markers)"
