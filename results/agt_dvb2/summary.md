# Bench summary: agt_dvb2

Generated: 2026-12-05T03:39:11+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T03:39:09+03:00 |
| `agent.short.cold_ttft_s` | 0.2222 |
| `agent.short.warm_ttft_s` | 0.1774 |
| `agent.short.cold_prefill_tok_s` | 9,375.4 |
| `agent.short.warm_prefill_tok_s` | 6,984.2 |
| `agent.short.cold_decode_tok_s` | 398.2 |
| `agent.short.warm_decode_tok_s` | 236.9 |
| `agent.short.warm_prefix_hits` | 1152 |
| `agent.short.warm_uncached_tokens` | 1238 |
| `agent.short.warm_accept_len` | 2.161 |
| `agent.short.warm_inter_chunk_p50_ms` | 9.102 |
| `agent.short.prompt_tokens` | 2082 |
| `decode.prose_c1_greedy.decode_tok_s` | 250.5 |
| `decode.prose_c1_greedy.ttft_s` | 0.0358 |
| `decode.prose_c1_greedy.accept_len` | 2.169 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 132.5 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 516.0 |
| `decode.prose_c4_greedy.ttft_s` | 0.1044 |
| `decode.prose_c4_greedy.accept_len` | 2.179 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 246.9 |
| `decode.prose_c1_sampled.ttft_s` | 0.0357 |
| `decode.prose_c1_sampled.accept_len` | 2.187 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 127.6 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 485.4 |
| `decode.prose_c4_sampled.ttft_s` | 0.0866 |
| `decode.prose_c4_sampled.accept_len` | 2.110 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 518.8 |
| `decode.code_c1_greedy.ttft_s` | 0.0354 |
| `decode.code_c1_greedy.accept_len` | 4.549 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 280.5 |
| `decode.code_c4_greedy.aggregate_tok_s` | 1,064.1 |
| `decode.code_c4_greedy.ttft_s` | 0.0658 |
| `decode.code_c4_greedy.accept_len` | 4.701 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 471.1 |
| `decode.code_c1_sampled.ttft_s` | 0.0353 |
| `decode.code_c1_sampled.accept_len` | 4.187 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 246.8 |
| `decode.code_c4_sampled.aggregate_tok_s` | 907.0 |
| `decode.code_c4_sampled.ttft_s` | 0.0656 |
| `decode.code_c4_sampled.accept_len` | 4.147 |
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
