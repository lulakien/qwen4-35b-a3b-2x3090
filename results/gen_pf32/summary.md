# Bench summary: gen_pf32

Generated: 2026-12-05T03:13:19+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T03:13:17+03:00 |
| `agent.short.cold_ttft_s` | 0.2223 |
| `agent.short.warm_ttft_s` | 0.0542 |
| `agent.short.cold_prefill_tok_s` | 9,371.8 |
| `agent.short.warm_prefill_tok_s` | 3,943.8 |
| `agent.short.cold_decode_tok_s` | 323.0 |
| `agent.short.warm_decode_tok_s` | 331.4 |
| `agent.short.warm_prefix_hits` | 2176 |
| `agent.short.warm_uncached_tokens` | 214 |
| `agent.short.warm_accept_len` | 2.383 |
| `agent.short.warm_inter_chunk_p50_ms` | 7.140 |
| `agent.short.prompt_tokens` | 2082 |
| `decode.prose_c1_greedy.decode_tok_s` | 289.2 |
| `decode.prose_c1_greedy.ttft_s` | 0.0569 |
| `decode.prose_c1_greedy.accept_len` | 1.988 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 199.5 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 754.4 |
| `decode.prose_c4_greedy.ttft_s` | 0.1446 |
| `decode.prose_c4_greedy.accept_len` | 2.001 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 269.1 |
| `decode.prose_c1_sampled.ttft_s` | 0.0536 |
| `decode.prose_c1_sampled.accept_len` | 1.886 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 188.4 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 731.3 |
| `decode.prose_c4_sampled.ttft_s` | 0.0617 |
| `decode.prose_c4_sampled.accept_len` | 1.928 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 367.1 |
| `decode.code_c1_greedy.ttft_s` | 0.0532 |
| `decode.code_c1_greedy.accept_len` | 2.535 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 246.9 |
| `decode.code_c4_greedy.aggregate_tok_s` | 950.7 |
| `decode.code_c4_greedy.ttft_s` | 0.0630 |
| `decode.code_c4_greedy.accept_len` | 2.560 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 355.4 |
| `decode.code_c1_sampled.ttft_s` | 0.0558 |
| `decode.code_c1_sampled.accept_len` | 2.469 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 237.1 |
| `decode.code_c4_sampled.aggregate_tok_s` | 862.1 |
| `decode.code_c4_sampled.ttft_s` | 0.1444 |
| `decode.code_c4_sampled.accept_len` | 2.504 |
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
