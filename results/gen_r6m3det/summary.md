# Bench summary: gen_r6m3det

Generated: 2026-12-29T20:19:44+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-29T20:19:28+03:00 |
| `agent.short.cold_ttft_s` | 0.1784 |
| `agent.short.warm_ttft_s` | 0.0589 |
| `agent.short.cold_prefill_tok_s` | 11,664.9 |
| `agent.short.warm_prefill_tok_s` | 3,613.7 |
| `agent.short.cold_decode_tok_s` | 387.8 |
| `agent.short.warm_decode_tok_s` | 422.8 |
| `agent.short.warm_prefix_hits` | 2176 |
| `agent.short.warm_uncached_tokens` | 214 |
| `agent.short.warm_accept_len` | 2.772 |
| `agent.short.warm_inter_chunk_p50_ms` | 6.548 |
| `agent.short.prompt_tokens` | 2082 |
| `decode.prose_c1_greedy.decode_tok_s` | 323.0 |
| `decode.prose_c1_greedy.ttft_s` | 0.0641 |
| `decode.prose_c1_greedy.accept_len` | 2.044 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 223.1 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 844.0 |
| `decode.prose_c4_greedy.ttft_s` | 0.1286 |
| `decode.prose_c4_greedy.accept_len` | 2.001 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 309.7 |
| `decode.prose_c1_sampled.ttft_s` | 0.0585 |
| `decode.prose_c1_sampled.accept_len` | 1.984 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 218.9 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 842.9 |
| `decode.prose_c4_sampled.ttft_s` | 0.0612 |
| `decode.prose_c4_sampled.accept_len` | 1.966 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 431.4 |
| `decode.code_c1_greedy.ttft_s` | 0.0596 |
| `decode.code_c1_greedy.accept_len` | 2.753 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 299.8 |
| `decode.code_c4_greedy.aggregate_tok_s` | 1,109.1 |
| `decode.code_c4_greedy.ttft_s` | 0.1209 |
| `decode.code_c4_greedy.accept_len` | 2.693 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 424.9 |
| `decode.code_c1_sampled.ttft_s` | 0.0612 |
| `decode.code_c1_sampled.accept_len` | 2.738 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 276.9 |
| `decode.code_c4_sampled.aggregate_tok_s` | 956.4 |
| `decode.code_c4_sampled.ttft_s` | 0.2765 |
| `decode.code_c4_sampled.accept_len` | 2.652 |
| `decode.code_c4_sampled.forced_ok` | yes |
| `toolcall.ok` | yes |
| `toolcall.weather.ok` | yes |
| `toolcall.shell.ok` | yes |
| `toolcall.weather_think.ok` | yes |
| `nll.mean_nll` | 0.9885 |
| `nll.ppl` | 2.687 |
| `nll.tokens` | 885 |
| `nll.prose.nll` | 1.462 |
| `nll.code.nll` | 0.2334 |
| `nll.math.nll` | 0.5249 |
| `nll.news.nll` | 2.077 |
| `nll.json.nll` | 0.8194 |
| `nll.spanish.nll` | 2.354 |
