# Bench summary: gen_ceag5_b2

Generated: 2026-12-05T04:48:41+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T04:48:40+03:00 |
| `agent.short.cold_ttft_s` | 0.2054 |
| `agent.short.warm_ttft_s` | 0.0566 |
| `agent.short.cold_prefill_tok_s` | 10,132.2 |
| `agent.short.warm_prefill_tok_s` | 3,761.3 |
| `agent.short.cold_decode_tok_s` | 345.8 |
| `agent.short.warm_decode_tok_s` | 338.8 |
| `agent.short.warm_prefix_hits` | 2176 |
| `agent.short.warm_uncached_tokens` | 213 |
| `agent.short.warm_accept_len` | 2.361 |
| `agent.short.warm_inter_chunk_p50_ms` | 6.930 |
| `agent.short.prompt_tokens` | 2081 |
| `decode.prose_c1_greedy.decode_tok_s` | 298.1 |
| `decode.prose_c1_greedy.ttft_s` | 0.0552 |
| `decode.prose_c1_greedy.accept_len` | 2.004 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 204.9 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 770.4 |
| `decode.prose_c4_greedy.ttft_s` | 0.1281 |
| `decode.prose_c4_greedy.accept_len` | 2.015 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 289.4 |
| `decode.prose_c1_sampled.ttft_s` | 0.0559 |
| `decode.prose_c1_sampled.accept_len` | 1.966 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 195.1 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 748.2 |
| `decode.prose_c4_sampled.ttft_s` | 0.0631 |
| `decode.prose_c4_sampled.accept_len` | 1.928 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 377.4 |
| `decode.code_c1_greedy.ttft_s` | 0.0529 |
| `decode.code_c1_greedy.accept_len` | 2.547 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 254.0 |
| `decode.code_c4_greedy.aggregate_tok_s` | 970.8 |
| `decode.code_c4_greedy.ttft_s` | 0.0588 |
| `decode.code_c4_greedy.accept_len` | 2.541 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 371.8 |
| `decode.code_c1_sampled.ttft_s` | 0.0531 |
| `decode.code_c1_sampled.accept_len` | 2.530 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 247.6 |
| `decode.code_c4_sampled.aggregate_tok_s` | 948.7 |
| `decode.code_c4_sampled.ttft_s` | 0.0589 |
| `decode.code_c4_sampled.accept_len` | 2.484 |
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
