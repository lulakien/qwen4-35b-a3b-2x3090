# Bench summary: agt_r6_base

Generated: 2026-12-29T14:32:44+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-29T14:32:42+03:00 |
| `agent.short.cold_ttft_s` | 0.2048 |
| `agent.short.warm_ttft_s` | 0.1699 |
| `agent.short.cold_prefill_tok_s` | 10,165.4 |
| `agent.short.warm_prefill_tok_s` | 7,285.2 |
| `agent.short.cold_decode_tok_s` | 399.7 |
| `agent.short.warm_decode_tok_s` | 378.0 |
| `agent.short.warm_prefix_hits` | 1152 |
| `agent.short.warm_uncached_tokens` | 1238 |
| `agent.short.warm_accept_len` | 3.427 |
| `agent.short.warm_inter_chunk_p50_ms` | 8.983 |
| `agent.short.prompt_tokens` | 2082 |
| `decode.prose_c1_greedy.decode_tok_s` | 260.4 |
| `decode.prose_c1_greedy.ttft_s` | 0.0358 |
| `decode.prose_c1_greedy.accept_len` | 2.222 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 134.4 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 501.8 |
| `decode.prose_c4_greedy.ttft_s` | 0.1025 |
| `decode.prose_c4_greedy.accept_len` | 2.124 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 239.7 |
| `decode.prose_c1_sampled.ttft_s` | 0.0339 |
| `decode.prose_c1_sampled.accept_len` | 2.069 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 131.3 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 499.2 |
| `decode.prose_c4_sampled.ttft_s` | 0.0717 |
| `decode.prose_c4_sampled.accept_len` | 2.116 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 554.9 |
| `decode.code_c1_greedy.ttft_s` | 0.0358 |
| `decode.code_c1_greedy.accept_len` | 4.804 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 288.1 |
| `decode.code_c4_greedy.aggregate_tok_s` | 1,096.0 |
| `decode.code_c4_greedy.ttft_s` | 0.0614 |
| `decode.code_c4_greedy.accept_len` | 4.693 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 514.3 |
| `decode.code_c1_sampled.ttft_s` | 0.0372 |
| `decode.code_c1_sampled.accept_len` | 4.461 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 278.4 |
| `decode.code_c4_sampled.aggregate_tok_s` | 1,018.0 |
| `decode.code_c4_sampled.ttft_s` | 0.0611 |
| `decode.code_c4_sampled.accept_len` | 4.578 |
| `decode.code_c4_sampled.forced_ok` | yes |
| `toolcall.ok` | yes |
| `toolcall.weather.ok` | yes |
| `toolcall.shell.ok` | yes |
| `toolcall.weather_think.ok` | yes |
| `nll.mean_nll` | 0.9828 |
| `nll.ppl` | 2.672 |
| `nll.tokens` | 885 |
| `nll.prose.nll` | 1.473 |
| `nll.code.nll` | 0.2359 |
| `nll.math.nll` | 0.5200 |
| `nll.news.nll` | 2.083 |
| `nll.json.nll` | 0.8122 |
| `nll.spanish.nll` | 2.267 |
