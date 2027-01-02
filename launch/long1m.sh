#!/usr/bin/env bash
# Profile "long1m": 1,048,576-token context. FP8 KV (Triton byte-decode on sm_86), 4096-token prefill chunks, 2 seqs,
# util 0.95 -> ~1.37M-token KV pool (one full 1M request). MTP=2 + all sm_86 overlays; SPEC=dflash2 also works
# (put dflash2 in OVERLAYS before pov). Measured: 1M needle 3/3, cold 1M prompt ~134 s, warm agent turn at 1M ~0.7 s,
# decode at 1M 282 tok/s.
# w8dense = int8 per-channel dense projections (+15% decode, NLL unchanged, top-1 agreement 98.2% vs 98.6% A/A);
# for BF16-exact dense weights pass OVERLAYS without it (see REPORT.md). pov = prefill all-reduce overlap.
HERE=$(cd "$(dirname "$0")" && pwd)
export KV=${KV:-fp8} MAXLEN=${MAXLEN:-1048576} MNBT=${MNBT:-4096} MAXSEQS=${MAXSEQS:-2} UTIL=${UTIL:-0.95}
export MTP=${MTP:-2} OVERLAYS=${OVERLAYS:-skinny86,hostar_ce,hostll,draftw8,qsa86,w8dense,pov,gdn86,hcfuse,moefast,inprep,pleram}
exec "$HERE/serve.sh" "$@"
