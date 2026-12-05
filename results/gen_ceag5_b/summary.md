# Bench summary: gen_ceag5_b

Generated: 2026-12-05T04:42:31+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T04:42:29+03:00 |
| `agent.short.cold_ttft_s` | 0.1977 |
| `agent.short.warm_ttft_s` | 0.0568 |
| `agent.short.cold_prefill_tok_s` | 10,521.4 |
| `agent.short.warm_prefill_tok_s` | 3,767.4 |
| `agent.short.cold_decode_tok_s` | 352.1 |
| `agent.short.warm_decode_tok_s` | 344.6 |
| `agent.short.warm_prefix_hits` | 2176 |
| `agent.short.warm_uncached_tokens` | 214 |
| `agent.short.warm_accept_len` | 2.393 |
| `agent.short.warm_inter_chunk_p50_ms` | 6.907 |
| `agent.short.prompt_tokens` | 2080 |
| `decode.prose_c1_greedy.decode_tok_s` | 307.5 |
| `decode.prose_c1_greedy.ttft_s` | 0.0575 |
| `decode.prose_c1_greedy.accept_len` | 2.052 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 204.6 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 782.7 |
| `decode.prose_c4_greedy.ttft_s` | 0.0611 |
| `decode.prose_c4_greedy.accept_len` | 1.977 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 284.1 |
| `decode.prose_c1_sampled.ttft_s` | 0.0529 |
| `decode.prose_c1_sampled.accept_len` | 1.918 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 190.2 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 706.1 |
| `decode.prose_c4_sampled.ttft_s` | 0.1495 |
| `decode.prose_c4_sampled.accept_len` | 1.900 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 377.9 |
| `decode.code_c1_greedy.ttft_s` | 0.0548 |
| `decode.code_c1_greedy.accept_len` | 2.530 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 249.5 |
| `decode.code_c4_greedy.aggregate_tok_s` | 936.3 |
| `decode.code_c4_greedy.ttft_s` | 0.1380 |
| `decode.code_c4_greedy.accept_len` | 2.519 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 363.5 |
| `decode.code_c1_sampled.ttft_s` | 0.0549 |
| `decode.code_c1_sampled.accept_len` | 2.466 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 253.2 |
| `decode.code_c4_sampled.aggregate_tok_s` | 978.1 |
| `decode.code_c4_sampled.ttft_s` | 0.0592 |
| `decode.code_c4_sampled.accept_len` | 2.544 |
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
