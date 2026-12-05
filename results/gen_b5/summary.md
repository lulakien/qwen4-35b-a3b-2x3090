# Bench summary: gen_b5

Generated: 2026-12-05T02:32:51+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T02:32:50+03:00 |
| `agent.short.cold_ttft_s` | 0.2177 |
| `agent.short.warm_ttft_s` | 0.0588 |
| `agent.short.cold_prefill_tok_s` | 9,551.7 |
| `agent.short.warm_prefill_tok_s` | 3,604.8 |
| `agent.short.cold_decode_tok_s` | 318.6 |
| `agent.short.warm_decode_tok_s` | 323.0 |
| `agent.short.warm_prefix_hits` | 2176 |
| `agent.short.warm_uncached_tokens` | 212 |
| `agent.short.warm_accept_len` | 2.406 |
| `agent.short.warm_inter_chunk_p50_ms` | 7.386 |
| `agent.short.prompt_tokens` | 2080 |
| `decode.prose_c1_greedy.decode_tok_s` | 281.1 |
| `decode.prose_c1_greedy.ttft_s` | 0.0621 |
| `decode.prose_c1_greedy.accept_len` | 2.020 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 188.7 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 729.2 |
| `decode.prose_c4_greedy.ttft_s` | 0.0629 |
| `decode.prose_c4_greedy.accept_len` | 1.987 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 272.0 |
| `decode.prose_c1_sampled.ttft_s` | 0.0547 |
| `decode.prose_c1_sampled.accept_len` | 1.973 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 179.0 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 692.0 |
| `decode.prose_c4_sampled.ttft_s` | 0.0621 |
| `decode.prose_c4_sampled.accept_len` | 1.910 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 345.8 |
| `decode.code_c1_greedy.ttft_s` | 0.0565 |
| `decode.code_c1_greedy.accept_len` | 2.510 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 236.9 |
| `decode.code_c4_greedy.aggregate_tok_s` | 906.6 |
| `decode.code_c4_greedy.ttft_s` | 0.0644 |
| `decode.code_c4_greedy.accept_len` | 2.533 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 340.2 |
| `decode.code_c1_sampled.ttft_s` | 0.0543 |
| `decode.code_c1_sampled.accept_len` | 2.485 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 232.0 |
| `decode.code_c4_sampled.aggregate_tok_s` | 899.1 |
| `decode.code_c4_sampled.ttft_s` | 0.0603 |
| `decode.code_c4_sampled.accept_len` | 2.519 |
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
