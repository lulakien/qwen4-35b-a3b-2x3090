# Bench summary: split_all6

Generated: 2026-12-05T04:27:56+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T04:27:54+03:00 |
| `agent.short.cold_ttft_s` | 0.1979 |
| `agent.short.warm_ttft_s` | 0.0563 |
| `agent.short.cold_prefill_tok_s` | 10,509.4 |
| `agent.short.warm_prefill_tok_s` | 3,767.6 |
| `agent.short.cold_decode_tok_s` | 337.6 |
| `agent.short.warm_decode_tok_s` | 327.7 |
| `agent.short.warm_prefix_hits` | 2176 |
| `agent.short.warm_uncached_tokens` | 212 |
| `agent.short.warm_accept_len` | 2.295 |
| `agent.short.warm_inter_chunk_p50_ms` | 6.949 |
| `agent.short.prompt_tokens` | 2080 |
| `decode.prose_c1_greedy.decode_tok_s` | 290.1 |
| `decode.prose_c1_greedy.ttft_s` | 0.0558 |
| `decode.prose_c1_greedy.accept_len` | 1.947 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 208.1 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 788.0 |
| `decode.prose_c4_greedy.ttft_s` | 0.1309 |
| `decode.prose_c4_greedy.accept_len` | 2.037 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 294.5 |
| `decode.prose_c1_sampled.ttft_s` | 0.0561 |
| `decode.prose_c1_sampled.accept_len` | 1.988 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 197.7 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 744.1 |
| `decode.prose_c4_sampled.ttft_s` | 0.0600 |
| `decode.prose_c4_sampled.accept_len` | 1.927 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 372.3 |
| `decode.code_c1_greedy.ttft_s` | 0.0555 |
| `decode.code_c1_greedy.accept_len` | 2.510 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 253.0 |
| `decode.code_c4_greedy.aggregate_tok_s` | 968.0 |
| `decode.code_c4_greedy.ttft_s` | 0.0594 |
| `decode.code_c4_greedy.accept_len` | 2.514 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 368.5 |
| `decode.code_c1_sampled.ttft_s` | 0.0536 |
| `decode.code_c1_sampled.accept_len` | 2.515 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 244.3 |
| `decode.code_c4_sampled.aggregate_tok_s` | 911.3 |
| `decode.code_c4_sampled.ttft_s` | 0.1181 |
| `decode.code_c4_sampled.accept_len` | 2.489 |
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
