# Bench summary: gen_r6_base3

Generated: 2026-12-29T14:53:55+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-29T14:53:54+03:00 |
| `agent.short.cold_ttft_s` | 0.2025 |
| `agent.short.warm_ttft_s` | 0.0569 |
| `agent.short.cold_prefill_tok_s` | 10,282.0 |
| `agent.short.warm_prefill_tok_s` | 3,760.9 |
| `agent.short.cold_decode_tok_s` | 369.3 |
| `agent.short.warm_decode_tok_s` | 357.5 |
| `agent.short.warm_prefix_hits` | 2176 |
| `agent.short.warm_uncached_tokens` | 214 |
| `agent.short.warm_accept_len` | 2.429 |
| `agent.short.warm_inter_chunk_p50_ms` | 6.793 |
| `agent.short.prompt_tokens` | 2082 |
| `decode.prose_c1_greedy.decode_tok_s` | 303.6 |
| `decode.prose_c1_greedy.ttft_s` | 0.0538 |
| `decode.prose_c1_greedy.accept_len` | 2.012 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 204.3 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 780.0 |
| `decode.prose_c4_greedy.ttft_s` | 0.1190 |
| `decode.prose_c4_greedy.accept_len` | 2.004 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 295.8 |
| `decode.prose_c1_sampled.ttft_s` | 0.0558 |
| `decode.prose_c1_sampled.accept_len` | 1.981 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 205.5 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 755.2 |
| `decode.prose_c4_sampled.ttft_s` | 0.1226 |
| `decode.prose_c4_sampled.accept_len` | 2.000 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 408.7 |
| `decode.code_c1_greedy.ttft_s` | 0.0537 |
| `decode.code_c1_greedy.accept_len` | 2.723 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 277.2 |
| `decode.code_c4_greedy.aggregate_tok_s` | 1,029.6 |
| `decode.code_c4_greedy.ttft_s` | 0.1173 |
| `decode.code_c4_greedy.accept_len` | 2.716 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 384.6 |
| `decode.code_c1_sampled.ttft_s` | 0.0556 |
| `decode.code_c1_sampled.accept_len` | 2.586 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 267.6 |
| `decode.code_c4_sampled.aggregate_tok_s` | 1,019.1 |
| `decode.code_c4_sampled.ttft_s` | 0.0592 |
| `decode.code_c4_sampled.accept_len` | 2.668 |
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
