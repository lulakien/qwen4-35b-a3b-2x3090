# Bench summary: gen_pfd

Generated: 2026-12-05T03:37:16+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T03:37:14+03:00 |
| `agent.short.cold_ttft_s` | 0.2192 |
| `agent.short.warm_ttft_s` | 0.0566 |
| `agent.short.cold_prefill_tok_s` | 9,497.1 |
| `agent.short.warm_prefill_tok_s` | 3,784.0 |
| `agent.short.cold_decode_tok_s` | 349.7 |
| `agent.short.warm_decode_tok_s` | 332.1 |
| `agent.short.warm_prefix_hits` | 2176 |
| `agent.short.warm_uncached_tokens` | 213 |
| `agent.short.warm_accept_len` | 2.297 |
| `agent.short.warm_inter_chunk_p50_ms` | 6.910 |
| `agent.short.prompt_tokens` | 2081 |
| `decode.prose_c1_greedy.decode_tok_s` | 300.0 |
| `decode.prose_c1_greedy.ttft_s` | 0.0601 |
| `decode.prose_c1_greedy.accept_len` | 2.016 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 199.6 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 778.2 |
| `decode.prose_c4_greedy.ttft_s` | 0.0660 |
| `decode.prose_c4_greedy.accept_len` | 1.951 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 291.1 |
| `decode.prose_c1_sampled.ttft_s` | 0.0564 |
| `decode.prose_c1_sampled.accept_len` | 1.973 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 198.8 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 773.8 |
| `decode.prose_c4_sampled.ttft_s` | 0.0632 |
| `decode.prose_c4_sampled.accept_len` | 1.977 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 374.8 |
| `decode.code_c1_greedy.ttft_s` | 0.0545 |
| `decode.code_c1_greedy.accept_len` | 2.530 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 258.1 |
| `decode.code_c4_greedy.aggregate_tok_s` | 980.5 |
| `decode.code_c4_greedy.ttft_s` | 0.0594 |
| `decode.code_c4_greedy.accept_len` | 2.571 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 367.2 |
| `decode.code_c1_sampled.ttft_s` | 0.0563 |
| `decode.code_c1_sampled.accept_len` | 2.505 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 251.9 |
| `decode.code_c4_sampled.aggregate_tok_s` | 973.8 |
| `decode.code_c4_sampled.ttft_s` | 0.0596 |
| `decode.code_c4_sampled.accept_len` | 2.557 |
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
