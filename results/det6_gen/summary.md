# Bench summary: det6_gen

Generated: 2026-12-05T05:10:51+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T05:10:34+03:00 |
| `agent.short.cold_ttft_s` | 0.2005 |
| `agent.short.warm_ttft_s` | 0.0542 |
| `agent.short.cold_prefill_tok_s` | 10,374.4 |
| `agent.short.warm_prefill_tok_s` | 3,947.9 |
| `agent.short.cold_decode_tok_s` | 343.6 |
| `agent.short.warm_decode_tok_s` | 335.0 |
| `agent.short.warm_prefix_hits` | 2176 |
| `agent.short.warm_uncached_tokens` | 214 |
| `agent.short.warm_accept_len` | 2.327 |
| `agent.short.warm_inter_chunk_p50_ms` | 6.908 |
| `agent.short.prompt_tokens` | 2081 |
| `decode.prose_c1_greedy.decode_tok_s` | 310.7 |
| `decode.prose_c1_greedy.ttft_s` | 0.0565 |
| `decode.prose_c1_greedy.accept_len` | 2.081 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 209.7 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 780.9 |
| `decode.prose_c4_greedy.ttft_s` | 0.1414 |
| `decode.prose_c4_greedy.accept_len` | 2.061 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 283.5 |
| `decode.prose_c1_sampled.ttft_s` | 0.0553 |
| `decode.prose_c1_sampled.accept_len` | 1.914 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 201.6 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 776.0 |
| `decode.prose_c4_sampled.ttft_s` | 0.0642 |
| `decode.prose_c4_sampled.accept_len` | 1.986 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 375.7 |
| `decode.code_c1_greedy.ttft_s` | 0.0562 |
| `decode.code_c1_greedy.accept_len` | 2.535 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 262.7 |
| `decode.code_c4_greedy.aggregate_tok_s` | 999.9 |
| `decode.code_c4_greedy.ttft_s` | 0.0661 |
| `decode.code_c4_greedy.accept_len` | 2.529 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 367.1 |
| `decode.code_c1_sampled.ttft_s` | 0.0536 |
| `decode.code_c1_sampled.accept_len` | 2.502 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 244.0 |
| `decode.code_c4_sampled.aggregate_tok_s` | 902.0 |
| `decode.code_c4_sampled.ttft_s` | 0.1403 |
| `decode.code_c4_sampled.accept_len` | 2.502 |
| `decode.code_c4_sampled.forced_ok` | yes |
| `toolcall.ok` | yes |
| `toolcall.weather.ok` | yes |
| `toolcall.shell.ok` | yes |
| `toolcall.weather_think.ok` | yes |
| `nll.mean_nll` | 0.9885 |
| `nll.ppl` | 2.687 |
| `nll.tokens` | 885 |
| `nll.prose.nll` | 1.462 |
| `nll.code.nll` | 0.2334 |
| `nll.math.nll` | 0.5249 |
| `nll.news.nll` | 2.077 |
| `nll.json.nll` | 0.8194 |
| `nll.spanish.nll` | 2.354 |
