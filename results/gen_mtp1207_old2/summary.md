# Bench summary: gen_mtp1207_old2

Generated: 2026-12-09T22:13:52+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-09T22:13:51+03:00 |
| `agent.short.cold_ttft_s` | 0.2022 |
| `agent.short.warm_ttft_s` | 0.0550 |
| `agent.short.cold_prefill_tok_s` | 10,284.3 |
| `agent.short.warm_prefill_tok_s` | 3,910.6 |
| `agent.short.cold_decode_tok_s` | 344.7 |
| `agent.short.warm_decode_tok_s` | 356.3 |
| `agent.short.warm_prefix_hits` | 2176 |
| `agent.short.warm_uncached_tokens` | 213 |
| `agent.short.warm_accept_len` | 2.462 |
| `agent.short.warm_inter_chunk_p50_ms` | 6.939 |
| `agent.short.prompt_tokens` | 2081 |
| `decode.prose_c1_greedy.decode_tok_s` | 304.9 |
| `decode.prose_c1_greedy.ttft_s` | 0.0584 |
| `decode.prose_c1_greedy.accept_len` | 2.020 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 202.8 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 768.1 |
| `decode.prose_c4_greedy.ttft_s` | 0.1185 |
| `decode.prose_c4_greedy.accept_len` | 1.957 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 287.3 |
| `decode.prose_c1_sampled.ttft_s` | 0.0544 |
| `decode.prose_c1_sampled.accept_len` | 1.928 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 194.8 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 732.5 |
| `decode.prose_c4_sampled.ttft_s` | 0.1239 |
| `decode.prose_c4_sampled.accept_len` | 1.921 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 375.9 |
| `decode.code_c1_greedy.ttft_s` | 0.0524 |
| `decode.code_c1_greedy.accept_len` | 2.517 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 258.3 |
| `decode.code_c4_greedy.aggregate_tok_s` | 996.3 |
| `decode.code_c4_greedy.ttft_s` | 0.0582 |
| `decode.code_c4_greedy.accept_len` | 2.569 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 368.8 |
| `decode.code_c1_sampled.ttft_s` | 0.0543 |
| `decode.code_c1_sampled.accept_len` | 2.502 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 247.6 |
| `decode.code_c4_sampled.aggregate_tok_s` | 920.1 |
| `decode.code_c4_sampled.ttft_s` | 0.1485 |
| `decode.code_c4_sampled.accept_len` | 2.521 |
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
