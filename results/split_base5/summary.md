# Bench summary: split_base5

Generated: 2026-12-05T04:24:45+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T04:24:43+03:00 |
| `agent.short.cold_ttft_s` | 0.2173 |
| `agent.short.warm_ttft_s` | 0.0565 |
| `agent.short.cold_prefill_tok_s` | 9,580.8 |
| `agent.short.warm_prefill_tok_s` | 3,786.8 |
| `agent.short.cold_decode_tok_s` | 348.2 |
| `agent.short.warm_decode_tok_s` | 343.3 |
| `agent.short.warm_prefix_hits` | 2176 |
| `agent.short.warm_uncached_tokens` | 214 |
| `agent.short.warm_accept_len` | 2.402 |
| `agent.short.warm_inter_chunk_p50_ms` | 6.932 |
| `agent.short.prompt_tokens` | 2082 |
| `decode.prose_c1_greedy.decode_tok_s` | 293.9 |
| `decode.prose_c1_greedy.ttft_s` | 0.0539 |
| `decode.prose_c1_greedy.accept_len` | 1.969 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 201.6 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 763.2 |
| `decode.prose_c4_greedy.ttft_s` | 0.1333 |
| `decode.prose_c4_greedy.accept_len` | 1.983 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 284.6 |
| `decode.prose_c1_sampled.ttft_s` | 0.0540 |
| `decode.prose_c1_sampled.accept_len` | 1.929 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 196.2 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 752.3 |
| `decode.prose_c4_sampled.ttft_s` | 0.1136 |
| `decode.prose_c4_sampled.accept_len` | 1.982 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 366.6 |
| `decode.code_c1_greedy.ttft_s` | 0.0535 |
| `decode.code_c1_greedy.accept_len` | 2.473 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 249.8 |
| `decode.code_c4_greedy.aggregate_tok_s` | 934.2 |
| `decode.code_c4_greedy.ttft_s` | 0.1386 |
| `decode.code_c4_greedy.accept_len` | 2.515 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 363.6 |
| `decode.code_c1_sampled.ttft_s` | 0.0595 |
| `decode.code_c1_sampled.accept_len` | 2.469 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 249.1 |
| `decode.code_c4_sampled.aggregate_tok_s` | 925.3 |
| `decode.code_c4_sampled.ttft_s` | 0.1415 |
| `decode.code_c4_sampled.accept_len` | 2.526 |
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
