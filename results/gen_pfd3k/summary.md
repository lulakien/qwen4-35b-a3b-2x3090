# Bench summary: gen_pfd3k

Generated: 2026-12-05T03:54:49+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T03:54:47+03:00 |
| `agent.short.cold_ttft_s` | 0.2171 |
| `agent.short.warm_ttft_s` | 0.0585 |
| `agent.short.cold_prefill_tok_s` | 9,594.9 |
| `agent.short.warm_prefill_tok_s` | 3,656.2 |
| `agent.short.cold_decode_tok_s` | 348.2 |
| `agent.short.warm_decode_tok_s` | 335.4 |
| `agent.short.warm_prefix_hits` | 2176 |
| `agent.short.warm_uncached_tokens` | 214 |
| `agent.short.warm_accept_len` | 2.349 |
| `agent.short.warm_inter_chunk_p50_ms` | 6.912 |
| `agent.short.prompt_tokens` | 2082 |
| `decode.prose_c1_greedy.decode_tok_s` | 293.7 |
| `decode.prose_c1_greedy.ttft_s` | 0.0575 |
| `decode.prose_c1_greedy.accept_len` | 1.973 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 205.5 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 743.4 |
| `decode.prose_c4_greedy.ttft_s` | 0.1327 |
| `decode.prose_c4_greedy.accept_len` | 1.982 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 286.9 |
| `decode.prose_c1_sampled.ttft_s` | 0.0609 |
| `decode.prose_c1_sampled.accept_len` | 1.943 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 197.3 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 737.0 |
| `decode.prose_c4_sampled.ttft_s` | 0.0628 |
| `decode.prose_c4_sampled.accept_len` | 1.921 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 375.8 |
| `decode.code_c1_greedy.ttft_s` | 0.0585 |
| `decode.code_c1_greedy.accept_len` | 2.547 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 258.7 |
| `decode.code_c4_greedy.aggregate_tok_s` | 994.1 |
| `decode.code_c4_greedy.ttft_s` | 0.0689 |
| `decode.code_c4_greedy.accept_len` | 2.568 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 368.6 |
| `decode.code_c1_sampled.ttft_s` | 0.0564 |
| `decode.code_c1_sampled.accept_len` | 2.522 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 245.9 |
| `decode.code_c4_sampled.aggregate_tok_s` | 922.6 |
| `decode.code_c4_sampled.ttft_s` | 0.0650 |
| `decode.code_c4_sampled.accept_len` | 2.487 |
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
