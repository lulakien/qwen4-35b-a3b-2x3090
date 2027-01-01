# Speed round 7 (2027-01-02): draft length per step, caches that survive parallel chats, cheaper output layer

**Summary.** Round 6 (`r7_day_*`, `r7_speed_{b1,b2,gb1}`) against round 7 (`final7_*`, `r7_speed_{n1,n2,gn1}`), same night.

Agent profile, 158 recorded agent turns (65,365 output tokens, forced text, prefix cache in use; 2 runs per build, order base new new base):

| | round 6 | round 7 |
|---|---|---|
| 1 chat, end to end | 340.5 / 340.5 tok/s | **400.0 / 399.7** (+17%) |
| 1 chat, decode only | 384.4 / 384.3 | 442.2 / 442.2 (+15%) |
| 4 chats, end to end, per chat | 151.8 / 152.1 | **196.0 / 195.5** (+29%) |
| median wait of a follow-up turn, 1 chat | 136 / 134 ms | **83 / 86 ms** |
| 4 chats growing 60K -> 120K, 4 min | 104-208 turns (8 runs; 7 and 15 lost caches in the 2 that were counted) | **324 / 329 turns, 0 lost** |
| 4 chats growing 90K -> 135K, 2 min | 46-49 turns, 5-6 lost (round 6) | 116 turns, 0 lost (1 run) |

Short prompts (`bench/decode_ab.py`, one suite per build; greedy; the same text is not forced, so tok/s moves with acceptance):

| | general | agent |
|---|---|---|
| step, prose / code | 6.28 / 6.33 -> 5.88 / 5.93 ms | 7.90 / 7.97 -> 6.22 / 7.42 ms |
| 1 stream tok/s, prose / code | 321 / 422 -> 355 / 460 | 280 / 588 -> 328 / 622 |
| 4 streams tok/s, prose / code | 882 / 1,096 -> 887 / 1,190 | 545 / 1,158 -> 785 / 1,271 |
| cold TTFT 16K / 64K / 131K / 262K (s) | 1.22 / 5.05 / 10.7 / 23.4 -> 1.22 / 5.04 / 10.7 / 23.4 | 1.22 / 5.06 / 10.6 / 23.1 -> 1.20 / 4.99 / 10.5 / 22.9 |
| KV pool (tokens) | 612,336 -> 608,917 | 563,892 -> 606,076 |

With the sampling a coding agent gets (temperature 0.7, top_p 0.95, top_k 20, `bench/decode_defaults.py`): agent prose 268 / 255 -> 306 / 305, code
562 / 566 -> 632 / 668; general prose 328 -> 333, code 421 -> 442 (one pair).

Seven ideas from `notes/round7-candidates.md` (mostly from reading QEngine 2.7.3, MIT; ideas, no code taken), each built and tested on its own, then
measured together. Only the draft length and the two prefill changes were measured on their own in a server; the other rows below are microbenchmarks or estimates.

## Changes

| change | switch (off) | effect |
|---|---|---|
| **draft length per step** (agent): the GPU picks 2, 3, 5 or 7 drafts to verify from the drafter's own confidence, before the target runs | `QWEN4_DYNK=0` | measured alone on the merged build: +9% decode at 1 stream, +20% at 4 (held-out sessions, all text) |
| **resume state kept with its chat**: the recurrent state at a prompt's end moves to the back of the eviction queue while its request runs | `QWEN4_STATE_PIN=0` | with the next row: no lost caches in the tests above |
| **no scratch state blocks**: 28 of the 50 side blocks a running agent request reserved were unused since round 6 | `QWEN4_GDN_NOSCRATCH=0` | ~+60K tokens of pool at 262K context |
| **finer resume points**: follow-up turns resume at 64-token steps instead of 1,152 | `PREFIX_UNIT=` | simulated: 81.5K -> 41.9K tokens computed over 50 warm turns |
| **screened lm_head**: an int8 copy with a proven error bound rules tokens out; the rest is scored from the bf16 rows | `QWEN4_HEADSCREEN=0` | step at 7 drafts 8.1 -> 7.7 ms together with `inprep`; same tokens; 243 MiB per GPU |
| input preparation in fewer launches; router gate, GDN `out_proj` and GEMM2 weights preloaded into L2 | `QWEN4_INPREP=0`, `QWEN4_L2PF=`, `QWEN4_L2PF_ACT=` | estimate: 0.14 ms general, 0.04 ms agent |
| last hyper-connection mixer on each GPU's own rows; n-gram all-reduce started early | `QWEN4_POV_FINALMIX=0`, `QWEN4_POV_EARLY_PLE=0` | about -1% cold TTFT, agent only |

Switches set in an overlay's `env` are turned off with e.g. `EXTRA_ENV=-e,QWEN4_DYNK=0`.

**Why parallel chats lost their cache.** (1) A running request keeps references to its attention blocks but not to the recurrent state at its
prompt's end. That block aged out while the request was still answering, and without it the rest of the chat's cache cannot be used. (2) Every
running agent request also reserved 28 dead scratch blocks, so the fourth chat had to wait while its blocks were evicted. This also explains why
`--prefix-match-unit 64` failed in round 6. vLLM's main branch still leaves the state unreferenced (checked 2 January).

**Why the draft length does not bias sampling.** Whether draft j is verified depends only on scores that exist before draft j is drawn, never on its
value or on a target output. That is a stopping rule. It is an argument, not a distribution test.

**Screened lm_head.** Used for greedy and top_k <= 24 (the server default is 20). One request in the batch with logprobs, penalties, logit bias, structured
output, forced or strict tools, or no top_k sends the whole batch through the full head. The bound assumes the tensor cores round each addition no worse
than truncation, which NVIDIA does not document; measured errors are hundreds of times below the bound.

## Checks (final build unless noted)

- NLL 0.9782 on both profiles (0.9828 agent, 0.9859 general on round 6; band 0.976-0.987), tool parity PASS, needles 3/3 at 16K-250K, `long1m` 3/3 at
  998K tokens (TTFT 133 s).
- Long prompt (21,908 tokens), started from this folder: mean |dlogprob| to the reference 0.0098 agent, 0.0100 general (round 6: 0.0100, 0.0102; a race reads ~0.047).
- `DET=1`, both profiles: 4,219/4,219 prompt positions and 1,280/1,280 decoded tokens bitwise equal over repeats; greedy and seeded requests through the
  screened head repeat exactly and match the full head on 5 prompts of 256 tokens.
- Screened against full head on the live server: 0 wrong of 37,963 rows (agent) and 23,764 (general), all request types, mixed batches.
- Four long prompts while others decode: 0.0066-0.0087 agent, 0.0064-0.0096 general (round 6: 0.0064-0.0096).
- Resume: agent 0.086-0.099 (merged build before the screened head), general 0.047-0.113; a wrong state reads ~0.59.
- One token in the general resume check differed by 7.3. Repeated on both builds (`bench/resume_outlier.py`), that token swings on round 6 as well (-4.8 to
  -9.5 depending on where the earlier prompt ended; round 7 -1.2 to -8.7). Over 60 random places the largest difference is 3.2 on round 6 and 1.8 on round 7.
- Forced preemption: 0.0043 with 3 preemptions (merged build before the screened head).

## Costs and limits

- New short prompts on general start about 10 ms later (55 -> 65 ms) because of the finer resume points. Kept on: recorded agent turns on general wait 92 ms
  instead of 107 and run 0.8% faster end to end (one run each). `PREFIX_UNIT= launch/general.sh` turns it off.
- Four new short prompts at once on agent: about 20-60 ms later. Plain code at 4 streams hardly gains (drafts are nearly always right).
- Past the real capacity chats still evict each other (simulated: 4 chats growing 120K -> 160K).
- The draft-length model belongs to the dari drafter. Re-run `scripts/job_rec.sh` and `scripts/job_tune.sh` after changing the drafter.
- Not run: a long soak on general, FP8 KV with the new cache code (`long1m` leaves it out), KV offloading.

## Tried and dropped

- **Copied drafts of 15 tokens:** a 16-token step costs 11.58 ms against 8.47 and the pool shrinks by 18%. Agent turns gain at most 1%; only whole-function or
  whole-file copies gain (+14%, simulated). Part of round 6's "lookup loses" came from line numbers in tool outputs breaking the matches. A 7-token lookup
  on text without them simulates at +2.65% on an edit-heavy set; not built.
- **One shared-memory / L1 setting for prefill kernels:** slightly slower. Two or three copy streams: slower.
- **L2 preload** for GDN `in_proj`, QSA qkv and `o_proj`: no gain or slower.
- **Idle chats in host RAM:** about 8 GB is free next to the server, room for ~3 chats of 120K. Not needed now that the cache holds.
- **GPTQ-calibrated experts:** needs a 75 GB download; skipped by choice.

## Left

- A draft length per request instead of per batch: +22-26% at 4 streams against +10-15% simulated under the same assumptions; needs variable-length kernels (vLLM PR #76619).
- QSA prefill as a per-part pipeline: ~1%, risky.
