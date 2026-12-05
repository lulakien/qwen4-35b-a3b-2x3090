# Bench summary: agt_dv96r

Generated: 2026-12-05T02:48:01+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T02:47:59+03:00 |
| `agent.short.cold_ttft_s` | 0.2225 |
| `agent.short.warm_ttft_s` | 0.1783 |
| `agent.short.cold_prefill_tok_s` | 9,352.1 |
| `agent.short.warm_prefill_tok_s` | 6,941.5 |
| `agent.short.cold_decode_tok_s` | 475.4 |
| `agent.short.warm_decode_tok_s` | 467.4 |
| `agent.short.warm_prefix_hits` | 1152 |
| `agent.short.warm_uncached_tokens` | 1238 |
| `agent.short.warm_accept_len` | 4.250 |
| `agent.short.warm_inter_chunk_p50_ms` | 9.120 |
| `agent.short.prompt_tokens` | 2082 |
| `decode.prose_c1_greedy.decode_tok_s` | 252.5 |
| `decode.prose_c1_greedy.ttft_s` | 0.0329 |
| `decode.prose_c1_greedy.accept_len` | 2.207 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 133.2 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 512.9 |
| `decode.prose_c4_greedy.ttft_s` | 0.0959 |
| `decode.prose_c4_greedy.accept_len` | 2.181 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 241.5 |
| `decode.prose_c1_sampled.ttft_s` | 0.0317 |
| `decode.prose_c1_sampled.accept_len` | 2.129 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 125.1 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 481.7 |
| `decode.prose_c4_sampled.ttft_s` | 0.0977 |
| `decode.prose_c4_sampled.accept_len` | 2.069 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 515.9 |
| `decode.code_c1_greedy.ttft_s` | 0.0368 |
| `decode.code_c1_greedy.accept_len` | 4.562 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 269.0 |
| `decode.code_c4_greedy.aggregate_tok_s` | 1,030.9 |
| `decode.code_c4_greedy.ttft_s` | 0.0639 |
| `decode.code_c4_greedy.accept_len` | 4.466 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 522.1 |
| `decode.code_c1_sampled.ttft_s` | 0.0362 |
| `decode.code_c1_sampled.accept_len` | 4.631 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 267.1 |
| `decode.code_c4_sampled.aggregate_tok_s` | 1,005.7 |
| `decode.code_c4_sampled.ttft_s` | 0.0619 |
| `decode.code_c4_sampled.accept_len` | 4.535 |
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
