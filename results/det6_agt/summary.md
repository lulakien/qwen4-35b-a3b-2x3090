# Bench summary: det6_agt

Generated: 2026-12-05T05:12:41+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T05:12:24+03:00 |
| `agent.short.cold_ttft_s` | 0.2062 |
| `agent.short.warm_ttft_s` | 0.1699 |
| `agent.short.cold_prefill_tok_s` | 10,096.1 |
| `agent.short.warm_prefill_tok_s` | 7,294.3 |
| `agent.short.cold_decode_tok_s` | 399.8 |
| `agent.short.warm_decode_tok_s` | 408.5 |
| `agent.short.warm_prefix_hits` | 1152 |
| `agent.short.warm_uncached_tokens` | 1238 |
| `agent.short.warm_accept_len` | 3.739 |
| `agent.short.warm_inter_chunk_p50_ms` | 9.028 |
| `agent.short.prompt_tokens` | 2082 |
| `decode.prose_c1_greedy.decode_tok_s` | 247.8 |
| `decode.prose_c1_greedy.ttft_s` | 0.0346 |
| `decode.prose_c1_greedy.accept_len` | 2.112 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 136.0 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 521.8 |
| `decode.prose_c4_greedy.ttft_s` | 0.0650 |
| `decode.prose_c4_greedy.accept_len` | 2.179 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 237.9 |
| `decode.prose_c1_sampled.ttft_s` | 0.0355 |
| `decode.prose_c1_sampled.accept_len` | 2.064 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 131.6 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 501.9 |
| `decode.prose_c4_sampled.ttft_s` | 0.0605 |
| `decode.prose_c4_sampled.accept_len` | 2.129 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 526.0 |
| `decode.code_c1_greedy.ttft_s` | 0.0362 |
| `decode.code_c1_greedy.accept_len` | 4.540 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 276.6 |
| `decode.code_c4_greedy.aggregate_tok_s` | 1,046.5 |
| `decode.code_c4_greedy.ttft_s` | 0.0615 |
| `decode.code_c4_greedy.accept_len` | 4.528 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 503.2 |
| `decode.code_c1_sampled.ttft_s` | 0.0361 |
| `decode.code_c1_sampled.accept_len` | 4.368 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 270.7 |
| `decode.code_c4_sampled.aggregate_tok_s` | 1,001.4 |
| `decode.code_c4_sampled.ttft_s` | 0.0619 |
| `decode.code_c4_sampled.accept_len` | 4.472 |
| `decode.code_c4_sampled.forced_ok` | yes |
| `toolcall.ok` | yes |
| `toolcall.weather.ok` | yes |
| `toolcall.shell.ok` | yes |
| `toolcall.weather_think.ok` | yes |
| `nll.mean_nll` | 0.9841 |
| `nll.ppl` | 2.675 |
| `nll.tokens` | 885 |
| `nll.prose.nll` | 1.462 |
| `nll.code.nll` | 0.2334 |
| `nll.math.nll` | 0.5249 |
| `nll.news.nll` | 2.077 |
| `nll.json.nll` | 0.8194 |
| `nll.spanish.nll` | 2.294 |
