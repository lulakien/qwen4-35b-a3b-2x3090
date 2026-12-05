# Bench summary: det5_gen

Generated: 2026-12-05T04:12:31+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T04:12:14+03:00 |
| `agent.short.cold_ttft_s` | 0.2174 |
| `agent.short.warm_ttft_s` | 0.0569 |
| `agent.short.cold_prefill_tok_s` | 9,563.5 |
| `agent.short.warm_prefill_tok_s` | 3,977.7 |
| `agent.short.cold_decode_tok_s` | 345.1 |
| `agent.short.warm_decode_tok_s` | 350.8 |
| `agent.short.warm_prefix_hits` | 2176 |
| `agent.short.warm_uncached_tokens` | 215 |
| `agent.short.warm_accept_len` | 2.429 |
| `agent.short.warm_inter_chunk_p50_ms` | 6.913 |
| `agent.short.prompt_tokens` | 2080 |
| `decode.prose_c1_greedy.decode_tok_s` | 292.8 |
| `decode.prose_c1_greedy.ttft_s` | 0.0557 |
| `decode.prose_c1_greedy.accept_len` | 1.969 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 205.8 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 790.3 |
| `decode.prose_c4_greedy.ttft_s` | 0.0631 |
| `decode.prose_c4_greedy.accept_len` | 2.001 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 291.4 |
| `decode.prose_c1_sampled.ttft_s` | 0.0565 |
| `decode.prose_c1_sampled.accept_len` | 1.977 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 192.5 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 720.6 |
| `decode.prose_c4_sampled.ttft_s` | 0.1421 |
| `decode.prose_c4_sampled.accept_len` | 1.924 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 383.9 |
| `decode.code_c1_greedy.ttft_s` | 0.0524 |
| `decode.code_c1_greedy.accept_len` | 2.594 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 250.0 |
| `decode.code_c4_greedy.aggregate_tok_s` | 967.4 |
| `decode.code_c4_greedy.ttft_s` | 0.0575 |
| `decode.code_c4_greedy.accept_len` | 2.504 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 369.4 |
| `decode.code_c1_sampled.ttft_s` | 0.0552 |
| `decode.code_c1_sampled.accept_len` | 2.517 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 249.0 |
| `decode.code_c4_sampled.aggregate_tok_s` | 940.8 |
| `decode.code_c4_sampled.ttft_s` | 0.1192 |
| `decode.code_c4_sampled.accept_len` | 2.518 |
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
