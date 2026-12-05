# Bench summary: agt_ceag

Generated: 2026-12-05T03:21:25+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T03:21:23+03:00 |
| `agent.short.cold_ttft_s` | 0.2222 |
| `agent.short.warm_ttft_s` | 0.1773 |
| `agent.short.cold_prefill_tok_s` | 9,363.7 |
| `agent.short.warm_prefill_tok_s` | 6,971.6 |
| `agent.short.cold_decode_tok_s` | 455.5 |
| `agent.short.warm_decode_tok_s` | 351.9 |
| `agent.short.warm_prefix_hits` | 1152 |
| `agent.short.warm_uncached_tokens` | 1237 |
| `agent.short.warm_accept_len` | 3.253 |
| `agent.short.warm_inter_chunk_p50_ms` | 9.180 |
| `agent.short.prompt_tokens` | 2081 |
| `decode.prose_c1_greedy.decode_tok_s` | 241.5 |
| `decode.prose_c1_greedy.ttft_s` | 0.0360 |
| `decode.prose_c1_greedy.accept_len` | 2.124 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 131.0 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 502.0 |
| `decode.prose_c4_greedy.ttft_s` | 0.0967 |
| `decode.prose_c4_greedy.accept_len` | 2.143 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 232.6 |
| `decode.prose_c1_sampled.ttft_s` | 0.0309 |
| `decode.prose_c1_sampled.accept_len` | 2.072 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 121.1 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 459.4 |
| `decode.prose_c4_sampled.ttft_s` | 0.0869 |
| `decode.prose_c4_sampled.accept_len` | 2.013 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 511.9 |
| `decode.code_c1_greedy.ttft_s` | 0.0314 |
| `decode.code_c1_greedy.accept_len` | 4.518 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 285.2 |
| `decode.code_c4_greedy.aggregate_tok_s` | 1,066.7 |
| `decode.code_c4_greedy.ttft_s` | 0.0665 |
| `decode.code_c4_greedy.accept_len` | 4.680 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 520.0 |
| `decode.code_c1_sampled.ttft_s` | 0.0364 |
| `decode.code_c1_sampled.accept_len` | 4.613 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 271.7 |
| `decode.code_c4_sampled.aggregate_tok_s` | 978.2 |
| `decode.code_c4_sampled.ttft_s` | 0.0620 |
| `decode.code_c4_sampled.accept_len` | 4.473 |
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
