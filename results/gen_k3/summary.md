# Bench summary: gen_k3

Generated: 2026-12-05T03:16:41+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T03:16:39+03:00 |
| `agent.short.cold_ttft_s` | 0.2189 |
| `agent.short.warm_ttft_s` | 0.0551 |
| `agent.short.cold_prefill_tok_s` | 9,500.5 |
| `agent.short.warm_prefill_tok_s` | 3,846.1 |
| `agent.short.cold_decode_tok_s` | 324.4 |
| `agent.short.warm_decode_tok_s` | 320.4 |
| `agent.short.warm_prefix_hits` | 2176 |
| `agent.short.warm_uncached_tokens` | 212 |
| `agent.short.warm_accept_len` | 2.525 |
| `agent.short.warm_inter_chunk_p50_ms` | 7.797 |
| `agent.short.prompt_tokens` | 2081 |
| `decode.prose_c1_greedy.decode_tok_s` | 278.7 |
| `decode.prose_c1_greedy.ttft_s` | 0.0586 |
| `decode.prose_c1_greedy.accept_len` | 2.133 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 176.7 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 666.2 |
| `decode.prose_c4_greedy.ttft_s` | 0.1267 |
| `decode.prose_c4_greedy.accept_len` | 2.026 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 259.8 |
| `decode.prose_c1_sampled.ttft_s` | 0.0559 |
| `decode.prose_c1_sampled.accept_len` | 2.004 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 170.7 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 650.0 |
| `decode.prose_c4_sampled.ttft_s` | 0.1225 |
| `decode.prose_c4_sampled.accept_len` | 2.003 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 353.1 |
| `decode.code_c1_greedy.ttft_s` | 0.0569 |
| `decode.code_c1_greedy.accept_len` | 2.723 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 222.2 |
| `decode.code_c4_greedy.aggregate_tok_s` | 848.5 |
| `decode.code_c4_greedy.ttft_s` | 0.0597 |
| `decode.code_c4_greedy.accept_len` | 2.662 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 348.3 |
| `decode.code_c1_sampled.ttft_s` | 0.0572 |
| `decode.code_c1_sampled.accept_len` | 2.714 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 228.1 |
| `decode.code_c4_sampled.aggregate_tok_s` | 857.4 |
| `decode.code_c4_sampled.ttft_s` | 0.1253 |
| `decode.code_c4_sampled.accept_len` | 2.760 |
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
