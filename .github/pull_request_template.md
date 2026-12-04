## What and why

<!-- One or two sentences. Link the issue if there is one. -->

## Measurements (A/B, same machine, same image)

| | before | after |
|---|---|---|
| decode step ms (`scripts/steptime.py`), general / agent | | |
| decode tok/s prose / code (c1 greedy) | | |
| cold TTFT 16K / 64K (s) | | |
| KV pool (tokens) | | |

Hardware, profile and power limit:

## Quality gate

- [ ] NLL (`bench/nll.py`) within 0.976-0.987
- [ ] tool-call parity (`bench/toolcall_parity.py`) PASS
- [ ] needles 3/3 at 16K/64K (and 128K/250K if prefill or attention changed)
- [ ] `DET=1` bit-exactness (`bench/det_check.py`) still 100% if the change touches a kernel on the decode or prefill path
- [ ] kernel change: a standalone test against the stock kernel or an fp64 reference, in the overlay folder

## Housekeeping

- [ ] new behaviour sits behind an overlay or env switch, documented in `patches/README.md` (and `launch/serve.sh` if it is a launcher switch)
- [ ] the overlay's `stock.sha256` and `stock.diff` are current
- [ ] README / REPORT.md updated if numbers or behaviour changed
