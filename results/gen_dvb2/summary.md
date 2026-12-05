# Bench summary: gen_dvb2

Generated: 2026-12-05T03:35:12+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T03:35:10+03:00 |
| `agent.short.cold_ttft_s` | 0.2172 |
| `agent.short.warm_ttft_s` | 0.0551 |
| `agent.short.cold_prefill_tok_s` | 9,587.3 |
| `agent.short.warm_prefill_tok_s` | 3,886.8 |
| `agent.short.cold_decode_tok_s` | 332.8 |
| `agent.short.warm_decode_tok_s` | 333.9 |
| `agent.short.warm_prefix_hits` | 2176 |
| `agent.short.warm_uncached_tokens` | 214 |
| `agent.short.warm_accept_len` | 2.380 |
| `agent.short.warm_inter_chunk_p50_ms` | 7.070 |
| `agent.short.prompt_tokens` | 2082 |
| `decode.prose_c1_greedy.decode_tok_s` | 288.1 |
| `decode.prose_c1_greedy.ttft_s` | 0.0576 |
| `decode.prose_c1_greedy.accept_len` | 1.977 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 202.4 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 776.6 |
| `decode.prose_c4_greedy.ttft_s` | 0.0649 |
| `decode.prose_c4_greedy.accept_len` | 1.984 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 278.9 |
| `decode.prose_c1_sampled.ttft_s` | 0.0556 |
| `decode.prose_c1_sampled.accept_len` | 1.928 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 200.3 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 761.7 |
| `decode.prose_c4_sampled.ttft_s` | 0.1142 |
| `decode.prose_c4_sampled.accept_len` | 1.994 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 362.1 |
| `decode.code_c1_greedy.ttft_s` | 0.0534 |
| `decode.code_c1_greedy.accept_len` | 2.502 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 251.7 |
| `decode.code_c4_greedy.aggregate_tok_s` | 951.2 |
| `decode.code_c4_greedy.ttft_s` | 0.0597 |
| `decode.code_c4_greedy.accept_len` | 2.514 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 361.8 |
| `decode.code_c1_sampled.ttft_s` | 0.0565 |
| `decode.code_c1_sampled.accept_len` | 2.522 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 246.6 |
| `decode.code_c4_sampled.aggregate_tok_s` | 929.9 |
| `decode.code_c4_sampled.ttft_s` | 0.0597 |
| `decode.code_c4_sampled.accept_len` | 2.501 |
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
