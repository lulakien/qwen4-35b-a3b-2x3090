# Bench summary: agt_r6_base2

Generated: 2026-12-29T14:42:15+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-29T14:42:13+03:00 |
| `agent.short.cold_ttft_s` | 0.2020 |
| `agent.short.warm_ttft_s` | 0.1722 |
| `agent.short.cold_prefill_tok_s` | 10,306.2 |
| `agent.short.warm_prefill_tok_s` | 7,197.0 |
| `agent.short.cold_decode_tok_s` | 400.4 |
| `agent.short.warm_decode_tok_s` | 358.0 |
| `agent.short.warm_prefix_hits` | 1152 |
| `agent.short.warm_uncached_tokens` | 1238 |
| `agent.short.warm_accept_len` | 3.253 |
| `agent.short.warm_inter_chunk_p50_ms` | 9.001 |
| `agent.short.prompt_tokens` | 2082 |
| `decode.prose_c1_greedy.decode_tok_s` | 253.6 |
| `decode.prose_c1_greedy.ttft_s` | 0.0358 |
| `decode.prose_c1_greedy.accept_len` | 2.156 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 134.6 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 521.2 |
| `decode.prose_c4_greedy.ttft_s` | 0.0654 |
| `decode.prose_c4_greedy.accept_len` | 2.158 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 246.8 |
| `decode.prose_c1_sampled.ttft_s` | 0.0308 |
| `decode.prose_c1_sampled.accept_len` | 2.112 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 119.7 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 463.3 |
| `decode.prose_c4_sampled.ttft_s` | 0.0720 |
| `decode.prose_c4_sampled.accept_len` | 1.948 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 548.3 |
| `decode.code_c1_greedy.ttft_s` | 0.0351 |
| `decode.code_c1_greedy.accept_len` | 4.759 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 276.1 |
| `decode.code_c4_greedy.aggregate_tok_s` | 1,055.1 |
| `decode.code_c4_greedy.ttft_s` | 0.0618 |
| `decode.code_c4_greedy.accept_len` | 4.524 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 509.4 |
| `decode.code_c1_sampled.ttft_s` | 0.0351 |
| `decode.code_c1_sampled.accept_len` | 4.478 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 279.1 |
| `decode.code_c4_sampled.aggregate_tok_s` | 1,051.4 |
| `decode.code_c4_sampled.ttft_s` | 0.0610 |
| `decode.code_c4_sampled.accept_len` | 4.586 |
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
