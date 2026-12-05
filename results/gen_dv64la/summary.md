# Bench summary: gen_dv64la

Generated: 2026-12-05T02:38:00+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T02:37:59+03:00 |
| `agent.short.cold_ttft_s` | 0.2195 |
| `agent.short.warm_ttft_s` | 0.1594 |
| `agent.short.cold_prefill_tok_s` | 9,481.5 |
| `agent.short.warm_prefill_tok_s` | 8,245.8 |
| `agent.short.cold_decode_tok_s` | 340.2 |
| `agent.short.warm_decode_tok_s` | 337.4 |
| `agent.short.warm_prefix_hits` | 1088 |
| `agent.short.warm_uncached_tokens` | 1333 |
| `agent.short.warm_accept_len` | 2.406 |
| `agent.short.warm_inter_chunk_p50_ms` | 7.022 |
| `agent.short.prompt_tokens` | 2082 |
| `decode.prose_c1_greedy.decode_tok_s` | 277.8 |
| `decode.prose_c1_greedy.ttft_s` | 0.0592 |
| `decode.prose_c1_greedy.accept_len` | 1.872 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 196.1 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 744.2 |
| `decode.prose_c4_greedy.ttft_s` | 0.1309 |
| `decode.prose_c4_greedy.accept_len` | 1.975 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 274.9 |
| `decode.prose_c1_sampled.ttft_s` | 0.0554 |
| `decode.prose_c1_sampled.accept_len` | 1.893 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 194.4 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 757.0 |
| `decode.prose_c4_sampled.ttft_s` | 0.0607 |
| `decode.prose_c4_sampled.accept_len` | 1.945 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 373.6 |
| `decode.code_c1_greedy.ttft_s` | 0.0535 |
| `decode.code_c1_greedy.accept_len` | 2.555 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 251.1 |
| `decode.code_c4_greedy.aggregate_tok_s` | 969.1 |
| `decode.code_c4_greedy.ttft_s` | 0.0593 |
| `decode.code_c4_greedy.accept_len` | 2.538 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 363.2 |
| `decode.code_c1_sampled.ttft_s` | 0.0576 |
| `decode.code_c1_sampled.accept_len` | 2.515 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 241.2 |
| `decode.code_c4_sampled.aggregate_tok_s` | 880.8 |
| `decode.code_c4_sampled.ttft_s` | 0.1418 |
| `decode.code_c4_sampled.accept_len` | 2.481 |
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
