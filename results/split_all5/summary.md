# Bench summary: split_all5

Generated: 2026-12-05T04:23:11+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T04:23:09+03:00 |
| `agent.short.cold_ttft_s` | 0.2028 |
| `agent.short.warm_ttft_s` | 0.0567 |
| `agent.short.cold_prefill_tok_s` | 10,249.0 |
| `agent.short.warm_prefill_tok_s` | 3,865.7 |
| `agent.short.cold_decode_tok_s` | 360.7 |
| `agent.short.warm_decode_tok_s` | 337.8 |
| `agent.short.warm_prefix_hits` | 2176 |
| `agent.short.warm_uncached_tokens` | 214 |
| `agent.short.warm_accept_len` | 2.349 |
| `agent.short.warm_inter_chunk_p50_ms` | 6.874 |
| `agent.short.prompt_tokens` | 2082 |
| `decode.prose_c1_greedy.decode_tok_s` | 297.6 |
| `decode.prose_c1_greedy.ttft_s` | 0.0591 |
| `decode.prose_c1_greedy.accept_len` | 1.992 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 205.7 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 760.5 |
| `decode.prose_c4_greedy.ttft_s` | 0.1422 |
| `decode.prose_c4_greedy.accept_len` | 2.021 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 288.2 |
| `decode.prose_c1_sampled.ttft_s` | 0.0535 |
| `decode.prose_c1_sampled.accept_len` | 1.951 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 198.6 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 759.8 |
| `decode.prose_c4_sampled.ttft_s` | 0.0615 |
| `decode.prose_c4_sampled.accept_len` | 1.961 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 379.5 |
| `decode.code_c1_greedy.ttft_s` | 0.0550 |
| `decode.code_c1_greedy.accept_len` | 2.565 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 256.3 |
| `decode.code_c4_greedy.aggregate_tok_s` | 991.4 |
| `decode.code_c4_greedy.ttft_s` | 0.0594 |
| `decode.code_c4_greedy.accept_len` | 2.540 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 357.1 |
| `decode.code_c1_sampled.ttft_s` | 0.0569 |
| `decode.code_c1_sampled.accept_len` | 2.427 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 253.1 |
| `decode.code_c4_sampled.aggregate_tok_s` | 975.6 |
| `decode.code_c4_sampled.ttft_s` | 0.0618 |
| `decode.code_c4_sampled.accept_len` | 2.562 |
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
