# Bench summary: gen_mtp1207_old

Generated: 2026-12-09T22:08:58+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-09T22:08:57+03:00 |
| `agent.short.cold_ttft_s` | 0.1986 |
| `agent.short.warm_ttft_s` | 0.0583 |
| `agent.short.cold_prefill_tok_s` | 10,468.9 |
| `agent.short.warm_prefill_tok_s` | 3,652.6 |
| `agent.short.cold_decode_tok_s` | 344.0 |
| `agent.short.warm_decode_tok_s` | 347.8 |
| `agent.short.warm_prefix_hits` | 2176 |
| `agent.short.warm_uncached_tokens` | 213 |
| `agent.short.warm_accept_len` | 2.370 |
| `agent.short.warm_inter_chunk_p50_ms` | 6.815 |
| `agent.short.prompt_tokens` | 2081 |
| `decode.prose_c1_greedy.decode_tok_s` | 302.2 |
| `decode.prose_c1_greedy.ttft_s` | 0.0606 |
| `decode.prose_c1_greedy.accept_len` | 1.992 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 203.3 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 771.1 |
| `decode.prose_c4_greedy.ttft_s` | 0.1381 |
| `decode.prose_c4_greedy.accept_len` | 1.964 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 288.2 |
| `decode.prose_c1_sampled.ttft_s` | 0.0529 |
| `decode.prose_c1_sampled.accept_len` | 1.914 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 203.8 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 754.5 |
| `decode.prose_c4_sampled.ttft_s` | 0.1170 |
| `decode.prose_c4_sampled.accept_len` | 1.972 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 378.7 |
| `decode.code_c1_greedy.ttft_s` | 0.0682 |
| `decode.code_c1_greedy.accept_len` | 2.522 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 253.1 |
| `decode.code_c4_greedy.aggregate_tok_s` | 941.8 |
| `decode.code_c4_greedy.ttft_s` | 0.1414 |
| `decode.code_c4_greedy.accept_len` | 2.549 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 365.0 |
| `decode.code_c1_sampled.ttft_s` | 0.0556 |
| `decode.code_c1_sampled.accept_len` | 2.445 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 255.2 |
| `decode.code_c4_sampled.aggregate_tok_s` | 938.7 |
| `decode.code_c4_sampled.ttft_s` | 0.1480 |
| `decode.code_c4_sampled.accept_len` | 2.535 |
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
