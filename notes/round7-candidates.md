# Round 7 candidates from reading QEngine 2.7.3 (2027-01-01)

Source: github.com/bpx03/QEngine, tag v2.7.3 (f5d940a), MIT. Read only, nothing run. Gains for our build are estimates.
Their two-card DFlash2 step: 4.62 ms with 0 drafts to 6.78 ms with 7 (PCIe x16, P2P); ours: 7.92 ms with 7 (x8, no P2P).

| idea | where in QEngine | expected here | catch |
|---|---|---|---|
| screened target lm_head: low-bit copy picks candidates, the top 16-64 are rescored from the bf16 rows | `src/common/kernels/head4r.cu`, `qfn/step.cuh` | 3-5% (head is ~0.58 ms) | theirs has no guarantee (checked on 8,054 rows). Ours would need an error bound per row and a fall back to the full head; full head for logprobs, penalties, top_k > 20 |
| draft length per step from the drafter's own confidence: maximize expected tokens / measured step cost | `qfn/drafter_dfl.cuh` (`Adapt`, `k_select`) | 5-9% agent (guess); ceiling with perfect choice 14-22% agent, 20-31% prose on our recordings (r6_spec_d_dari, 0.22-0.32 ms per drafted token) | the length is known on the GPU, vLLM schedules the next step before that; `dynk` (by recent acceptance) got +4% at 4 streams |
| preload the next matrix into L2 from the small kernel before it (GDN out_proj, next in_proj / qkv), at most 3 MB | `qfn/step_layer.cuh` `tail_pf` | 1-2%, bit-exact | we do it only for the hyper-connection weights; theirs: 8.17 -> 7.95 ms on Flash-Next, 3 cards |
| verify 16 copied tokens when the last 16 (32 past 8K history) repeat; back off after a miss | `common/drafter_lookup.h` | +1.5% overall, +4% tool calls (our round-6 estimate for k=15) | our decode kernels are tuned for up to 8 tokens |
| idle chats parked in host RAM | archive, `FLASH_KV_ARCHIVE_GB` | fixes the ~440K-token limit with several chats | little RAM left next to the n-gram table; vLLM's `--kv-offloading-size` is untested with the GDN state |
| GPTQ-calibrated experts with unevenly spaced levels ("kf") | `docs/formats.md` | quality, not speed: their KL 0.072 vs 0.088 for plain INT4 GPTQ | ours is uncalibrated RTN (group 32); needs new Marlin decode code for kf, GPTQ alone does not |

Not for us: D3 prefill (needs P2P; slower than TP on a PCIe 3.0 x16 pair in 3090D-29), int8 activations in prefill, fp16 recurrent
state, 4-bit KV (all lossy). Already have: host-staged all-reduce, conv + state + norm in one launch, trimmed draft vocabulary.

## Prefill

On a similar link without NVLink their TP2 prefill is slower than ours (11.3K tok/s at 90K in 3090D-29, PCIe 3.0 x16 with P2P; ours
12.9K at 64K), although it uses int8 activations. Worth taking:

| idea | where in QEngine | expected here | catch |
|---|---|---|---|
| save the recurrent state at each prompt's end and at the last message starts, a few per chat | `FLASH_CKPT_PE`, `FLASH_CKPT_TAIL`, `FLASH_CKPT_KEEP` | warm agent turns: TTFT 149 -> ~100 ms, ~+4.5% end to end (what `prefix64` measured for one session) | `prefix64` kept states every 64 tokens and lost the cache with parallel chats, cause unknown. A few states per chat should need far less room; same gate: 4 parallel ~100K sessions |
| one shared-memory / L1 setting for every prefill kernel, default again for decode | `FLASH_PF_CACHEPREF`, `FLASH_PF_CARVE` | ~1.5% (their number), bit-exact | they skip it when several workers share a card; switching back for decode must not cost a step |

Over 50 warm turns (round 6) 31,196 tokens were new and 81,540 were computed, because hits end at 1,152-token blocks and the agent
profile recomputes the previous output.

Not worth it: transposed or paired-row QSA tiles (`FLASH_QSA_ROWT`, `_ROWP`): tried here in Triton as transposed dots (-2.6% of one
kernel) and `qsamr` (slower on real prompts); D3 (needs P2P); int8 activations (lossy). Our own leftovers from round 6 add up to ~3%.
