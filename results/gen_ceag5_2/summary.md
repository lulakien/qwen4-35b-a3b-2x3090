# Bench summary: gen_ceag5_2

Generated: 2026-12-05T04:50:14+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T04:50:13+03:00 |
| `agent.short.cold_ttft_s` | 0.2024 |
| `agent.short.warm_ttft_s` | 0.0544 |
| `agent.short.cold_prefill_tok_s` | 10,286.9 |
| `agent.short.warm_prefill_tok_s` | 3,948.7 |
| `agent.short.cold_decode_tok_s` | 345.8 |
| `agent.short.warm_decode_tok_s` | 334.6 |
| `agent.short.warm_prefix_hits` | 2176 |
| `agent.short.warm_uncached_tokens` | 214 |
| `agent.short.warm_accept_len` | 2.297 |
| `agent.short.warm_inter_chunk_p50_ms` | 6.842 |
| `agent.short.prompt_tokens` | 2082 |
| `decode.prose_c1_greedy.decode_tok_s` | 293.4 |
| `decode.prose_c1_greedy.ttft_s` | 0.0551 |
| `decode.prose_c1_greedy.accept_len` | 1.950 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 203.9 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 768.2 |
| `decode.prose_c4_greedy.ttft_s` | 0.1455 |
| `decode.prose_c4_greedy.accept_len` | 2.008 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 298.3 |
| `decode.prose_c1_sampled.ttft_s` | 0.0522 |
| `decode.prose_c1_sampled.accept_len` | 2.004 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 195.9 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 735.6 |
| `decode.prose_c4_sampled.ttft_s` | 0.1394 |
| `decode.prose_c4_sampled.accept_len` | 1.938 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 383.9 |
| `decode.code_c1_greedy.ttft_s` | 0.0558 |
| `decode.code_c1_greedy.accept_len` | 2.568 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 257.6 |
| `decode.code_c4_greedy.aggregate_tok_s` | 990.7 |
| `decode.code_c4_greedy.ttft_s` | 0.0696 |
| `decode.code_c4_greedy.accept_len` | 2.510 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 370.7 |
| `decode.code_c1_sampled.ttft_s` | 0.0553 |
| `decode.code_c1_sampled.accept_len` | 2.505 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 247.0 |
| `decode.code_c4_sampled.aggregate_tok_s` | 953.1 |
| `decode.code_c4_sampled.ttft_s` | 0.0622 |
| `decode.code_c4_sampled.accept_len` | 2.500 |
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
