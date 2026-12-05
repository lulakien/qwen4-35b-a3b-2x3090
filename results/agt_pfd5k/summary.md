# Bench summary: agt_pfd5k

Generated: 2026-12-05T04:02:52+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T04:02:50+03:00 |
| `agent.short.cold_ttft_s` | 0.2211 |
| `agent.short.warm_ttft_s` | 0.1775 |
| `agent.short.cold_prefill_tok_s` | 9,406.8 |
| `agent.short.warm_prefill_tok_s` | 6,974.1 |
| `agent.short.cold_decode_tok_s` | 395.7 |
| `agent.short.warm_decode_tok_s` | 446.9 |
| `agent.short.warm_prefix_hits` | 1152 |
| `agent.short.warm_uncached_tokens` | 1238 |
| `agent.short.warm_accept_len` | 4.048 |
| `agent.short.warm_inter_chunk_p50_ms` | 9.120 |
| `agent.short.prompt_tokens` | 2082 |
| `decode.prose_c1_greedy.decode_tok_s` | 255.7 |
| `decode.prose_c1_greedy.ttft_s` | 0.0342 |
| `decode.prose_c1_greedy.accept_len` | 2.192 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 137.7 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 513.2 |
| `decode.prose_c4_greedy.ttft_s` | 0.0652 |
| `decode.prose_c4_greedy.accept_len` | 2.207 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 242.2 |
| `decode.prose_c1_sampled.ttft_s` | 0.0310 |
| `decode.prose_c1_sampled.accept_len` | 2.107 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 127.9 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 491.4 |
| `decode.prose_c4_sampled.ttft_s` | 0.0615 |
| `decode.prose_c4_sampled.accept_len` | 2.106 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 532.6 |
| `decode.code_c1_greedy.ttft_s` | 0.0357 |
| `decode.code_c1_greedy.accept_len` | 4.613 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 277.7 |
| `decode.code_c4_greedy.aggregate_tok_s` | 1,041.9 |
| `decode.code_c4_greedy.ttft_s` | 0.0743 |
| `decode.code_c4_greedy.accept_len` | 4.583 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 490.5 |
| `decode.code_c1_sampled.ttft_s` | 0.0366 |
| `decode.code_c1_sampled.accept_len` | 4.336 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 264.4 |
| `decode.code_c4_sampled.aggregate_tok_s` | 981.9 |
| `decode.code_c4_sampled.ttft_s` | 0.0997 |
| `decode.code_c4_sampled.accept_len` | 4.500 |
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
