# Bench summary: agt_b5r

Generated: 2026-12-05T02:46:21+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T02:46:19+03:00 |
| `agent.short.cold_ttft_s` | 0.2179 |
| `agent.short.warm_ttft_s` | 0.1782 |
| `agent.short.cold_prefill_tok_s` | 9,549.2 |
| `agent.short.warm_prefill_tok_s` | 6,942.7 |
| `agent.short.cold_decode_tok_s` | 431.4 |
| `agent.short.warm_decode_tok_s` | 315.6 |
| `agent.short.warm_prefix_hits` | 1152 |
| `agent.short.warm_uncached_tokens` | 1237 |
| `agent.short.warm_accept_len` | 2.977 |
| `agent.short.warm_inter_chunk_p50_ms` | 9.318 |
| `agent.short.prompt_tokens` | 2081 |
| `decode.prose_c1_greedy.decode_tok_s` | 250.6 |
| `decode.prose_c1_greedy.ttft_s` | 0.0360 |
| `decode.prose_c1_greedy.accept_len` | 2.241 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 133.3 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 518.3 |
| `decode.prose_c4_greedy.ttft_s` | 0.0736 |
| `decode.prose_c4_greedy.accept_len` | 2.205 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 237.5 |
| `decode.prose_c1_sampled.ttft_s` | 0.0348 |
| `decode.prose_c1_sampled.accept_len` | 2.129 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 124.5 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 486.7 |
| `decode.prose_c4_sampled.ttft_s` | 0.0647 |
| `decode.prose_c4_sampled.accept_len` | 2.109 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 504.8 |
| `decode.code_c1_greedy.ttft_s` | 0.0367 |
| `decode.code_c1_greedy.accept_len` | 4.571 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 283.7 |
| `decode.code_c4_greedy.aggregate_tok_s` | 1,082.1 |
| `decode.code_c4_greedy.ttft_s` | 0.0664 |
| `decode.code_c4_greedy.accept_len` | 4.721 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 474.0 |
| `decode.code_c1_sampled.ttft_s` | 0.0362 |
| `decode.code_c1_sampled.accept_len` | 4.331 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 263.0 |
| `decode.code_c4_sampled.aggregate_tok_s` | 988.8 |
| `decode.code_c4_sampled.ttft_s` | 0.0636 |
| `decode.code_c4_sampled.accept_len` | 4.533 |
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
