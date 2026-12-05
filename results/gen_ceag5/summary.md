# Bench summary: gen_ceag5

Generated: 2026-12-05T04:44:10+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T04:44:08+03:00 |
| `agent.short.cold_ttft_s` | 0.2033 |
| `agent.short.warm_ttft_s` | 0.0554 |
| `agent.short.cold_prefill_tok_s` | 10,243.3 |
| `agent.short.warm_prefill_tok_s` | 3,961.8 |
| `agent.short.cold_decode_tok_s` | 346.1 |
| `agent.short.warm_decode_tok_s` | 330.2 |
| `agent.short.warm_prefix_hits` | 2176 |
| `agent.short.warm_uncached_tokens` | 213 |
| `agent.short.warm_accept_len` | 2.286 |
| `agent.short.warm_inter_chunk_p50_ms` | 6.890 |
| `agent.short.prompt_tokens` | 2081 |
| `decode.prose_c1_greedy.decode_tok_s` | 298.7 |
| `decode.prose_c1_greedy.ttft_s` | 0.0548 |
| `decode.prose_c1_greedy.accept_len` | 1.984 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 209.8 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 814.7 |
| `decode.prose_c4_greedy.ttft_s` | 0.0628 |
| `decode.prose_c4_greedy.accept_len` | 2.025 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 287.9 |
| `decode.prose_c1_sampled.ttft_s` | 0.0554 |
| `decode.prose_c1_sampled.accept_len` | 1.928 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 196.1 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 734.5 |
| `decode.prose_c4_sampled.ttft_s` | 0.1433 |
| `decode.prose_c4_sampled.accept_len` | 1.937 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 375.3 |
| `decode.code_c1_greedy.ttft_s` | 0.0550 |
| `decode.code_c1_greedy.accept_len` | 2.510 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 258.5 |
| `decode.code_c4_greedy.aggregate_tok_s` | 990.2 |
| `decode.code_c4_greedy.ttft_s` | 0.0586 |
| `decode.code_c4_greedy.accept_len` | 2.549 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 365.9 |
| `decode.code_c1_sampled.ttft_s` | 0.0533 |
| `decode.code_c1_sampled.accept_len` | 2.478 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 248.0 |
| `decode.code_c4_sampled.aggregate_tok_s` | 927.7 |
| `decode.code_c4_sampled.ttft_s` | 0.1388 |
| `decode.code_c4_sampled.accept_len` | 2.532 |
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
