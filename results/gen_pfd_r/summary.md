# Bench summary: gen_pfd_r

Generated: 2026-12-05T03:52:45+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T03:52:43+03:00 |
| `agent.short.cold_ttft_s` | 0.2181 |
| `agent.short.warm_ttft_s` | 0.0546 |
| `agent.short.cold_prefill_tok_s` | 9,552.5 |
| `agent.short.warm_prefill_tok_s` | 3,897.6 |
| `agent.short.cold_decode_tok_s` | 345.0 |
| `agent.short.warm_decode_tok_s` | 337.1 |
| `agent.short.warm_prefix_hits` | 2176 |
| `agent.short.warm_uncached_tokens` | 215 |
| `agent.short.warm_accept_len` | 2.339 |
| `agent.short.warm_inter_chunk_p50_ms` | 6.933 |
| `agent.short.prompt_tokens` | 2083 |
| `decode.prose_c1_greedy.decode_tok_s` | 292.5 |
| `decode.prose_c1_greedy.ttft_s` | 0.0538 |
| `decode.prose_c1_greedy.accept_len` | 1.966 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 201.5 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 782.7 |
| `decode.prose_c4_greedy.ttft_s` | 0.0633 |
| `decode.prose_c4_greedy.accept_len` | 1.975 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 278.4 |
| `decode.prose_c1_sampled.ttft_s` | 0.0559 |
| `decode.prose_c1_sampled.accept_len` | 1.889 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 193.7 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 722.9 |
| `decode.prose_c4_sampled.ttft_s` | 0.1533 |
| `decode.prose_c4_sampled.accept_len` | 1.942 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 376.1 |
| `decode.code_c1_greedy.ttft_s` | 0.0575 |
| `decode.code_c1_greedy.accept_len` | 2.540 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 258.2 |
| `decode.code_c4_greedy.aggregate_tok_s` | 984.8 |
| `decode.code_c4_greedy.ttft_s` | 0.0611 |
| `decode.code_c4_greedy.accept_len` | 2.565 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 367.2 |
| `decode.code_c1_sampled.ttft_s` | 0.0555 |
| `decode.code_c1_sampled.accept_len` | 2.493 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 247.7 |
| `decode.code_c4_sampled.aggregate_tok_s` | 939.6 |
| `decode.code_c4_sampled.ttft_s` | 0.1120 |
| `decode.code_c4_sampled.accept_len` | 2.505 |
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
