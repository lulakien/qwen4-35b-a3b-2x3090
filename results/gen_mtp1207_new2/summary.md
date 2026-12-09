# Bench summary: gen_mtp1207_new2

Generated: 2026-12-09T22:12:13+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-09T22:12:12+03:00 |
| `agent.short.cold_ttft_s` | 0.2002 |
| `agent.short.warm_ttft_s` | 0.0542 |
| `agent.short.cold_prefill_tok_s` | 10,376.5 |
| `agent.short.warm_prefill_tok_s` | 3,908.3 |
| `agent.short.cold_decode_tok_s` | 360.4 |
| `agent.short.warm_decode_tok_s` | 386.0 |
| `agent.short.warm_prefix_hits` | 2176 |
| `agent.short.warm_uncached_tokens` | 213 |
| `agent.short.warm_accept_len` | 2.677 |
| `agent.short.warm_inter_chunk_p50_ms` | 6.852 |
| `agent.short.prompt_tokens` | 2081 |
| `decode.prose_c1_greedy.decode_tok_s` | 303.7 |
| `decode.prose_c1_greedy.ttft_s` | 0.0649 |
| `decode.prose_c1_greedy.accept_len` | 2.028 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 207.2 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 803.3 |
| `decode.prose_c4_greedy.ttft_s` | 0.0662 |
| `decode.prose_c4_greedy.accept_len` | 2.003 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 288.1 |
| `decode.prose_c1_sampled.ttft_s` | 0.0557 |
| `decode.prose_c1_sampled.accept_len` | 1.928 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 204.3 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 773.1 |
| `decode.prose_c4_sampled.ttft_s` | 0.0618 |
| `decode.prose_c4_sampled.accept_len` | 1.972 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 409.8 |
| `decode.code_c1_greedy.ttft_s` | 0.0556 |
| `decode.code_c1_greedy.accept_len` | 2.733 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 275.0 |
| `decode.code_c4_greedy.aggregate_tok_s` | 1,035.3 |
| `decode.code_c4_greedy.ttft_s` | 0.0586 |
| `decode.code_c4_greedy.accept_len` | 2.671 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 401.9 |
| `decode.code_c1_sampled.ttft_s` | 0.0555 |
| `decode.code_c1_sampled.accept_len` | 2.709 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 267.9 |
| `decode.code_c4_sampled.aggregate_tok_s` | 1,022.4 |
| `decode.code_c4_sampled.ttft_s` | 0.0589 |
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
