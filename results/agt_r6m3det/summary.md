# Bench summary: agt_r6m3det

Generated: 2026-12-29T19:07:18+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-29T19:07:03+03:00 |
| `agent.short.cold_ttft_s` | 0.1768 |
| `agent.short.warm_ttft_s` | 0.1604 |
| `agent.short.cold_prefill_tok_s` | 11,765.2 |
| `agent.short.warm_prefill_tok_s` | 7,705.1 |
| `agent.short.cold_decode_tok_s` | 420.3 |
| `agent.short.warm_decode_tok_s` | 354.8 |
| `agent.short.warm_prefix_hits` | 1152 |
| `agent.short.warm_uncached_tokens` | 1236 |
| `agent.short.warm_accept_len` | 3.059 |
| `agent.short.warm_inter_chunk_p50_ms` | 8.508 |
| `agent.short.prompt_tokens` | 2080 |
| `decode.prose_c1_greedy.decode_tok_s` | 270.8 |
| `decode.prose_c1_greedy.ttft_s` | 0.0346 |
| `decode.prose_c1_greedy.accept_len` | 2.147 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 141.4 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 553.1 |
| `decode.prose_c4_greedy.ttft_s` | 0.0656 |
| `decode.prose_c4_greedy.accept_len` | 2.163 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 260.0 |
| `decode.prose_c1_sampled.ttft_s` | 0.0358 |
| `decode.prose_c1_sampled.accept_len` | 2.086 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 135.8 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 503.5 |
| `decode.prose_c4_sampled.ttft_s` | 0.1556 |
| `decode.prose_c4_sampled.accept_len` | 2.094 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 608.0 |
| `decode.code_c1_greedy.ttft_s` | 0.0367 |
| `decode.code_c1_greedy.accept_len` | 4.876 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 293.1 |
| `decode.code_c4_greedy.aggregate_tok_s` | 1,125.2 |
| `decode.code_c4_greedy.ttft_s` | 0.0616 |
| `decode.code_c4_greedy.accept_len` | 4.653 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 552.6 |
| `decode.code_c1_sampled.ttft_s` | 0.0360 |
| `decode.code_c1_sampled.accept_len` | 4.518 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 295.4 |
| `decode.code_c4_sampled.aggregate_tok_s` | 1,101.9 |
| `decode.code_c4_sampled.ttft_s` | 0.0651 |
| `decode.code_c4_sampled.accept_len` | 4.705 |
| `decode.code_c4_sampled.forced_ok` | yes |
| `toolcall.ok` | yes |
| `toolcall.weather.ok` | yes |
| `toolcall.shell.ok` | yes |
| `toolcall.weather_think.ok` | yes |
| `nll.mean_nll` | 0.9841 |
| `nll.ppl` | 2.675 |
| `nll.tokens` | 885 |
| `nll.prose.nll` | 1.462 |
| `nll.code.nll` | 0.2334 |
| `nll.math.nll` | 0.5249 |
| `nll.news.nll` | 2.077 |
| `nll.json.nll` | 0.8194 |
| `nll.spanish.nll` | 2.294 |
