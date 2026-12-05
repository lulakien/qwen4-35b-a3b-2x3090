# Bench summary: gen_pfd700

Generated: 2026-12-05T03:56:53+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T03:56:51+03:00 |
| `agent.short.cold_ttft_s` | 0.2186 |
| `agent.short.warm_ttft_s` | 0.0584 |
| `agent.short.cold_prefill_tok_s` | 9,530.8 |
| `agent.short.warm_prefill_tok_s` | 3,668.1 |
| `agent.short.cold_decode_tok_s` | 340.1 |
| `agent.short.warm_decode_tok_s` | 339.3 |
| `agent.short.warm_prefix_hits` | 2176 |
| `agent.short.warm_uncached_tokens` | 213 |
| `agent.short.warm_accept_len` | 2.380 |
| `agent.short.warm_inter_chunk_p50_ms` | 6.973 |
| `agent.short.prompt_tokens` | 2081 |
| `decode.prose_c1_greedy.decode_tok_s` | 302.7 |
| `decode.prose_c1_greedy.ttft_s` | 0.0656 |
| `decode.prose_c1_greedy.accept_len` | 2.040 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 197.9 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 732.0 |
| `decode.prose_c4_greedy.ttft_s` | 0.1542 |
| `decode.prose_c4_greedy.accept_len` | 1.951 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 277.7 |
| `decode.prose_c1_sampled.ttft_s` | 0.0538 |
| `decode.prose_c1_sampled.accept_len` | 1.886 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 195.3 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 731.1 |
| `decode.prose_c4_sampled.ttft_s` | 0.1393 |
| `decode.prose_c4_sampled.accept_len` | 1.962 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 381.2 |
| `decode.code_c1_greedy.ttft_s` | 0.0535 |
| `decode.code_c1_greedy.accept_len` | 2.591 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 252.2 |
| `decode.code_c4_greedy.aggregate_tok_s` | 945.2 |
| `decode.code_c4_greedy.ttft_s` | 0.1283 |
| `decode.code_c4_greedy.accept_len` | 2.523 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 366.6 |
| `decode.code_c1_sampled.ttft_s` | 0.0533 |
| `decode.code_c1_sampled.accept_len` | 2.515 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 244.5 |
| `decode.code_c4_sampled.aggregate_tok_s` | 906.0 |
| `decode.code_c4_sampled.ttft_s` | 0.1395 |
| `decode.code_c4_sampled.accept_len` | 2.499 |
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
