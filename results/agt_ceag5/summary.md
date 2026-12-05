# Bench summary: agt_ceag5

Generated: 2026-12-05T04:45:38+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T04:45:37+03:00 |
| `agent.short.cold_ttft_s` | 0.2020 |
| `agent.short.warm_ttft_s` | 0.1716 |
| `agent.short.cold_prefill_tok_s` | 10,308.4 |
| `agent.short.warm_prefill_tok_s` | 7,221.8 |
| `agent.short.cold_decode_tok_s` | 450.3 |
| `agent.short.warm_decode_tok_s` | 360.7 |
| `agent.short.warm_prefix_hits` | 1152 |
| `agent.short.warm_uncached_tokens` | 1238 |
| `agent.short.warm_accept_len` | 3.228 |
| `agent.short.warm_inter_chunk_p50_ms` | 8.906 |
| `agent.short.prompt_tokens` | 2082 |
| `decode.prose_c1_greedy.decode_tok_s` | 263.3 |
| `decode.prose_c1_greedy.ttft_s` | 0.0319 |
| `decode.prose_c1_greedy.accept_len` | 2.256 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 138.1 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 522.1 |
| `decode.prose_c4_greedy.ttft_s` | 0.0969 |
| `decode.prose_c4_greedy.accept_len` | 2.188 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 246.2 |
| `decode.prose_c1_sampled.ttft_s` | 0.0339 |
| `decode.prose_c1_sampled.accept_len` | 2.112 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 129.5 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 498.1 |
| `decode.prose_c4_sampled.ttft_s` | 0.0956 |
| `decode.prose_c4_sampled.accept_len` | 2.117 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 523.7 |
| `decode.code_c1_greedy.ttft_s` | 0.0359 |
| `decode.code_c1_greedy.accept_len` | 4.482 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 290.0 |
| `decode.code_c4_greedy.aggregate_tok_s` | 1,066.6 |
| `decode.code_c4_greedy.ttft_s` | 0.0958 |
| `decode.code_c4_greedy.accept_len` | 4.707 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 495.7 |
| `decode.code_c1_sampled.ttft_s` | 0.0360 |
| `decode.code_c1_sampled.accept_len` | 4.339 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 277.6 |
| `decode.code_c4_sampled.aggregate_tok_s` | 1,061.7 |
| `decode.code_c4_sampled.ttft_s` | 0.0620 |
| `decode.code_c4_sampled.accept_len` | 4.592 |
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
