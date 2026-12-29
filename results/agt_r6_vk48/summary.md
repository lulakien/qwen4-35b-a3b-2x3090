# Bench summary: agt_r6_vk48

Generated: 2026-12-29T14:31:10+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-29T14:31:09+03:00 |
| `agent.short.cold_ttft_s` | 0.1990 |
| `agent.short.warm_ttft_s` | 0.1707 |
| `agent.short.cold_prefill_tok_s` | 10,469.5 |
| `agent.short.warm_prefill_tok_s` | 7,251.9 |
| `agent.short.cold_decode_tok_s` | 409.7 |
| `agent.short.warm_decode_tok_s` | 321.2 |
| `agent.short.warm_prefix_hits` | 1152 |
| `agent.short.warm_uncached_tokens` | 1238 |
| `agent.short.warm_accept_len` | 2.856 |
| `agent.short.warm_inter_chunk_p50_ms` | 8.775 |
| `agent.short.prompt_tokens` | 2082 |
| `decode.prose_c1_greedy.decode_tok_s` | 251.6 |
| `decode.prose_c1_greedy.ttft_s` | 0.0346 |
| `decode.prose_c1_greedy.accept_len` | 2.116 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 137.4 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 527.5 |
| `decode.prose_c4_greedy.ttft_s` | 0.0642 |
| `decode.prose_c4_greedy.accept_len` | 2.168 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 240.0 |
| `decode.prose_c1_sampled.ttft_s` | 0.0309 |
| `decode.prose_c1_sampled.accept_len` | 2.036 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 128.6 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 492.9 |
| `decode.prose_c4_sampled.ttft_s` | 0.0910 |
| `decode.prose_c4_sampled.accept_len` | 2.074 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 522.8 |
| `decode.code_c1_greedy.ttft_s` | 0.0355 |
| `decode.code_c1_greedy.accept_len` | 4.466 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 281.7 |
| `decode.code_c4_greedy.aggregate_tok_s` | 1,045.5 |
| `decode.code_c4_greedy.ttft_s` | 0.0629 |
| `decode.code_c4_greedy.accept_len` | 4.561 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 473.0 |
| `decode.code_c1_sampled.ttft_s` | 0.0366 |
| `decode.code_c1_sampled.accept_len` | 4.031 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 272.1 |
| `decode.code_c4_sampled.aggregate_tok_s` | 1,049.8 |
| `decode.code_c4_sampled.ttft_s` | 0.0613 |
| `decode.code_c4_sampled.accept_len` | 4.523 |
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
