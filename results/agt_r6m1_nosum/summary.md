# Bench summary: agt_r6m1_nosum

Generated: 2026-12-29T18:30:25+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-29T18:30:23+03:00 |
| `agent.short.cold_ttft_s` | 0.2033 |
| `agent.short.warm_ttft_s` | 0.1721 |
| `agent.short.cold_prefill_tok_s` | 10,243.9 |
| `agent.short.warm_prefill_tok_s` | 7,198.9 |
| `agent.short.cold_decode_tok_s` | 398.3 |
| `agent.short.warm_decode_tok_s` | 537.0 |
| `agent.short.warm_prefix_hits` | 1152 |
| `agent.short.warm_uncached_tokens` | 1236 |
| `agent.short.warm_accept_len` | 4.796 |
| `agent.short.warm_inter_chunk_p50_ms` | 8.743 |
| `agent.short.prompt_tokens` | 2081 |
| `decode.prose_c1_greedy.decode_tok_s` | 271.9 |
| `decode.prose_c1_greedy.ttft_s` | 0.0352 |
| `decode.prose_c1_greedy.accept_len` | 2.216 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 142.1 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 540.2 |
| `decode.prose_c4_greedy.ttft_s` | 0.1211 |
| `decode.prose_c4_greedy.accept_len` | 2.196 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 258.0 |
| `decode.prose_c1_sampled.ttft_s` | 0.0357 |
| `decode.prose_c1_sampled.accept_len` | 2.120 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 131.5 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 504.7 |
| `decode.prose_c4_sampled.ttft_s` | 0.0684 |
| `decode.prose_c4_sampled.accept_len` | 2.061 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 578.1 |
| `decode.code_c1_greedy.ttft_s` | 0.0354 |
| `decode.code_c1_greedy.accept_len` | 4.769 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 298.1 |
| `decode.code_c4_greedy.aggregate_tok_s` | 1,124.5 |
| `decode.code_c4_greedy.ttft_s` | 0.0619 |
| `decode.code_c4_greedy.accept_len` | 4.697 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 567.9 |
| `decode.code_c1_sampled.ttft_s` | 0.0360 |
| `decode.code_c1_sampled.accept_len` | 4.750 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 278.7 |
| `decode.code_c4_sampled.aggregate_tok_s` | 1,032.5 |
| `decode.code_c4_sampled.ttft_s` | 0.0619 |
| `decode.code_c4_sampled.accept_len` | 4.424 |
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
