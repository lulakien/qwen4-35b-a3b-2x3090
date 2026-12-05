# Bench summary: split_base6

Generated: 2026-12-05T04:26:18+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T04:26:16+03:00 |
| `agent.short.cold_ttft_s` | 0.2192 |
| `agent.short.warm_ttft_s` | 0.0557 |
| `agent.short.cold_prefill_tok_s` | 9,495.7 |
| `agent.short.warm_prefill_tok_s` | 3,824.7 |
| `agent.short.cold_decode_tok_s` | 340.6 |
| `agent.short.warm_decode_tok_s` | 367.1 |
| `agent.short.warm_prefix_hits` | 2176 |
| `agent.short.warm_uncached_tokens` | 213 |
| `agent.short.warm_accept_len` | 2.596 |
| `agent.short.warm_inter_chunk_p50_ms` | 6.948 |
| `agent.short.prompt_tokens` | 2081 |
| `decode.prose_c1_greedy.decode_tok_s` | 293.4 |
| `decode.prose_c1_greedy.ttft_s` | 0.0557 |
| `decode.prose_c1_greedy.accept_len` | 1.965 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 202.8 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 753.7 |
| `decode.prose_c4_greedy.ttft_s` | 0.1330 |
| `decode.prose_c4_greedy.accept_len` | 1.982 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 288.4 |
| `decode.prose_c1_sampled.ttft_s` | 0.0527 |
| `decode.prose_c1_sampled.accept_len` | 1.954 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 195.9 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 740.5 |
| `decode.prose_c4_sampled.ttft_s` | 0.1132 |
| `decode.prose_c4_sampled.accept_len` | 1.944 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 375.5 |
| `decode.code_c1_greedy.ttft_s` | 0.0551 |
| `decode.code_c1_greedy.accept_len` | 2.535 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 263.8 |
| `decode.code_c4_greedy.aggregate_tok_s` | 1,018.0 |
| `decode.code_c4_greedy.ttft_s` | 0.0583 |
| `decode.code_c4_greedy.accept_len` | 2.544 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 367.0 |
| `decode.code_c1_sampled.ttft_s` | 0.0555 |
| `decode.code_c1_sampled.accept_len` | 2.498 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 247.1 |
| `decode.code_c4_sampled.aggregate_tok_s` | 949.0 |
| `decode.code_c4_sampled.ttft_s` | 0.0630 |
| `decode.code_c4_sampled.accept_len` | 2.509 |
| `decode.code_c4_sampled.forced_ok` | yes |
| `toolcall.ok` | yes |
| `toolcall.weather.ok` | yes |
| `toolcall.shell.ok` | yes |
| `toolcall.weather_think.ok` | yes |
| `nll.mean_nll` | 0.9859 |
| `nll.ppl` | 2.680 |
| `nll.tokens` | 885 |
| `nll.prose.nll` | 1.473 |
| `nll.code.nll` | 0.2359 |
| `nll.math.nll` | 0.5200 |
| `nll.news.nll` | 2.083 |
| `nll.json.nll` | 0.8122 |
| `nll.spanish.nll` | 2.310 |
