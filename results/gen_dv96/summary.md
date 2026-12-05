# Bench summary: gen_dv96

Generated: 2026-12-05T02:34:32+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T02:34:30+03:00 |
| `agent.short.cold_ttft_s` | 0.2195 |
| `agent.short.warm_ttft_s` | 0.0568 |
| `agent.short.cold_prefill_tok_s` | 9,482.3 |
| `agent.short.warm_prefill_tok_s` | 3,748.2 |
| `agent.short.cold_decode_tok_s` | 328.9 |
| `agent.short.warm_decode_tok_s` | 338.5 |
| `agent.short.warm_prefix_hits` | 2176 |
| `agent.short.warm_uncached_tokens` | 213 |
| `agent.short.warm_accept_len` | 2.429 |
| `agent.short.warm_inter_chunk_p50_ms` | 7.146 |
| `agent.short.prompt_tokens` | 2081 |
| `decode.prose_c1_greedy.decode_tok_s` | 293.6 |
| `decode.prose_c1_greedy.ttft_s` | 0.0610 |
| `decode.prose_c1_greedy.accept_len` | 2.012 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 200.5 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 748.2 |
| `decode.prose_c4_greedy.ttft_s` | 0.1220 |
| `decode.prose_c4_greedy.accept_len` | 1.999 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 280.6 |
| `decode.prose_c1_sampled.ttft_s` | 0.0537 |
| `decode.prose_c1_sampled.accept_len` | 1.962 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 192.5 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 715.2 |
| `decode.prose_c4_sampled.ttft_s` | 0.1504 |
| `decode.prose_c4_sampled.accept_len` | 1.966 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 373.3 |
| `decode.code_c1_greedy.ttft_s` | 0.0569 |
| `decode.code_c1_greedy.accept_len` | 2.599 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 249.5 |
| `decode.code_c4_greedy.aggregate_tok_s` | 952.3 |
| `decode.code_c4_greedy.ttft_s` | 0.0638 |
| `decode.code_c4_greedy.accept_len` | 2.552 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 353.3 |
| `decode.code_c1_sampled.ttft_s` | 0.0545 |
| `decode.code_c1_sampled.accept_len` | 2.481 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 249.7 |
| `decode.code_c4_sampled.aggregate_tok_s` | 945.7 |
| `decode.code_c4_sampled.ttft_s` | 0.1167 |
| `decode.code_c4_sampled.accept_len` | 2.558 |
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
