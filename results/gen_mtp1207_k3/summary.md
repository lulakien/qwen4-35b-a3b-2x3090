# Bench summary: gen_mtp1207_k3

Generated: 2026-12-09T22:15:29+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-09T22:15:28+03:00 |
| `agent.short.cold_ttft_s` | 0.1998 |
| `agent.short.warm_ttft_s` | 0.0625 |
| `agent.short.cold_prefill_tok_s` | 10,413.2 |
| `agent.short.warm_prefill_tok_s` | 3,549.7 |
| `agent.short.cold_decode_tok_s` | 420.3 |
| `agent.short.warm_decode_tok_s` | 440.1 |
| `agent.short.warm_prefix_hits` | 2176 |
| `agent.short.warm_uncached_tokens` | 214 |
| `agent.short.warm_accept_len` | 3.382 |
| `agent.short.warm_inter_chunk_p50_ms` | 7.618 |
| `agent.short.prompt_tokens` | 2081 |
| `decode.prose_c1_greedy.decode_tok_s` | 307.9 |
| `decode.prose_c1_greedy.ttft_s` | 0.0674 |
| `decode.prose_c1_greedy.accept_len` | 2.256 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 198.0 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 732.1 |
| `decode.prose_c4_greedy.ttft_s` | 0.1450 |
| `decode.prose_c4_greedy.accept_len` | 2.220 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 293.1 |
| `decode.prose_c1_sampled.ttft_s` | 0.0683 |
| `decode.prose_c1_sampled.accept_len` | 2.169 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 181.8 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 675.9 |
| `decode.prose_c4_sampled.ttft_s` | 0.1653 |
| `decode.prose_c4_sampled.accept_len` | 2.059 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 444.6 |
| `decode.code_c1_greedy.ttft_s` | 0.0601 |
| `decode.code_c1_greedy.accept_len` | 3.276 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 292.2 |
| `decode.code_c4_greedy.aggregate_tok_s` | 1,086.1 |
| `decode.code_c4_greedy.ttft_s` | 0.0653 |
| `decode.code_c4_greedy.accept_len` | 3.301 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 423.7 |
| `decode.code_c1_sampled.ttft_s` | 0.0605 |
| `decode.code_c1_sampled.accept_len` | 3.154 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 281.4 |
| `decode.code_c4_sampled.aggregate_tok_s` | 1,032.5 |
| `decode.code_c4_sampled.ttft_s` | 0.0601 |
| `decode.code_c4_sampled.accept_len` | 3.190 |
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
