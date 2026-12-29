# Bench summary: agt_r6m1

Generated: 2026-12-29T18:28:42+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-29T18:28:41+03:00 |
| `agent.short.cold_ttft_s` | 0.2010 |
| `agent.short.warm_ttft_s` | 0.1733 |
| `agent.short.cold_prefill_tok_s` | 10,365.0 |
| `agent.short.warm_prefill_tok_s` | 7,141.4 |
| `agent.short.cold_decode_tok_s` | 413.3 |
| `agent.short.warm_decode_tok_s` | 543.3 |
| `agent.short.warm_prefix_hits` | 1152 |
| `agent.short.warm_uncached_tokens` | 1237 |
| `agent.short.warm_accept_len` | 4.833 |
| `agent.short.warm_inter_chunk_p50_ms` | 8.687 |
| `agent.short.prompt_tokens` | 2081 |
| `decode.prose_c1_greedy.decode_tok_s` | 275.8 |
| `decode.prose_c1_greedy.ttft_s` | 0.0324 |
| `decode.prose_c1_greedy.accept_len` | 2.222 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 139.1 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 529.5 |
| `decode.prose_c4_greedy.ttft_s` | 0.0697 |
| `decode.prose_c4_greedy.accept_len` | 2.143 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 261.2 |
| `decode.prose_c1_sampled.ttft_s` | 0.0352 |
| `decode.prose_c1_sampled.accept_len` | 2.129 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 130.0 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 493.8 |
| `decode.prose_c4_sampled.ttft_s` | 0.1215 |
| `decode.prose_c4_sampled.accept_len` | 2.036 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 598.4 |
| `decode.code_c1_greedy.ttft_s` | 0.0326 |
| `decode.code_c1_greedy.accept_len` | 4.905 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 309.2 |
| `decode.code_c4_greedy.aggregate_tok_s` | 1,174.9 |
| `decode.code_c4_greedy.ttft_s` | 0.0616 |
| `decode.code_c4_greedy.accept_len` | 4.844 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 523.1 |
| `decode.code_c1_sampled.ttft_s` | 0.0354 |
| `decode.code_c1_sampled.accept_len` | 4.345 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 286.4 |
| `decode.code_c4_sampled.aggregate_tok_s` | 1,094.4 |
| `decode.code_c4_sampled.ttft_s` | 0.0629 |
| `decode.code_c4_sampled.accept_len` | 4.604 |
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
