# Bench summary: agt_pfd3k

Generated: 2026-12-05T04:00:52+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T04:00:50+03:00 |
| `agent.short.cold_ttft_s` | 0.2221 |
| `agent.short.warm_ttft_s` | 0.1746 |
| `agent.short.cold_prefill_tok_s` | 9,374.6 |
| `agent.short.warm_prefill_tok_s` | 7,083.0 |
| `agent.short.cold_decode_tok_s` | 413.5 |
| `agent.short.warm_decode_tok_s` | 236.4 |
| `agent.short.warm_prefix_hits` | 1152 |
| `agent.short.warm_uncached_tokens` | 1237 |
| `agent.short.warm_accept_len` | 2.143 |
| `agent.short.warm_inter_chunk_p50_ms` | 9.076 |
| `agent.short.prompt_tokens` | 2081 |
| `decode.prose_c1_greedy.decode_tok_s` | 248.3 |
| `decode.prose_c1_greedy.ttft_s` | 0.0308 |
| `decode.prose_c1_greedy.accept_len` | 2.147 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 130.1 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 500.5 |
| `decode.prose_c4_greedy.ttft_s` | 0.0927 |
| `decode.prose_c4_greedy.accept_len` | 2.120 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 246.3 |
| `decode.prose_c1_sampled.ttft_s` | 0.0311 |
| `decode.prose_c1_sampled.accept_len` | 2.147 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 125.6 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 486.1 |
| `decode.prose_c4_sampled.ttft_s` | 0.0650 |
| `decode.prose_c4_sampled.accept_len` | 2.086 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 522.8 |
| `decode.code_c1_greedy.ttft_s` | 0.0355 |
| `decode.code_c1_greedy.accept_len` | 4.562 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 281.2 |
| `decode.code_c4_greedy.aggregate_tok_s` | 1,032.8 |
| `decode.code_c4_greedy.ttft_s` | 0.1007 |
| `decode.code_c4_greedy.accept_len` | 4.664 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 498.0 |
| `decode.code_c1_sampled.ttft_s` | 0.0362 |
| `decode.code_c1_sampled.accept_len` | 4.402 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 255.3 |
| `decode.code_c4_sampled.aggregate_tok_s` | 968.2 |
| `decode.code_c4_sampled.ttft_s` | 0.0629 |
| `decode.code_c4_sampled.accept_len` | 4.347 |
| `decode.code_c4_sampled.forced_ok` | yes |
| `toolcall.ok` | yes |
| `toolcall.weather.ok` | yes |
| `toolcall.shell.ok` | yes |
| `toolcall.weather_think.ok` | yes |
| `nll.mean_nll` | 0.9828 |
| `nll.ppl` | 2.672 |
| `nll.tokens` | 885 |
| `nll.prose.nll` | 1.473 |
| `nll.code.nll` | 0.2359 |
| `nll.math.nll` | 0.5200 |
| `nll.news.nll` | 2.083 |
| `nll.json.nll` | 0.8122 |
| `nll.spanish.nll` | 2.267 |
