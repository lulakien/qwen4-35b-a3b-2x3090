# Bench summary: agt_dvb

Generated: 2026-12-05T03:18:12+03:00

Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different denominators; do not compare them directly.

| metric | value |
|---|---|
| `meta.model` | qwen4-35b-a3b-w4a16 |
| `meta.base` | http://127.0.0.1:8020 |
| `meta.timestamp` | 2026-12-05T03:18:11+03:00 |
| `agent.short.cold_ttft_s` | 0.2207 |
| `agent.short.warm_ttft_s` | 0.1771 |
| `agent.short.cold_prefill_tok_s` | 9,432.9 |
| `agent.short.warm_prefill_tok_s` | 6,988.5 |
| `agent.short.cold_decode_tok_s` | 383.0 |
| `agent.short.warm_decode_tok_s` | 262.1 |
| `agent.short.warm_prefix_hits` | 1152 |
| `agent.short.warm_uncached_tokens` | 1238 |
| `agent.short.warm_accept_len` | 2.402 |
| `agent.short.warm_inter_chunk_p50_ms` | 9.109 |
| `agent.short.prompt_tokens` | 2082 |
| `decode.prose_c1_greedy.decode_tok_s` | 254.8 |
| `decode.prose_c1_greedy.ttft_s` | 0.0359 |
| `decode.prose_c1_greedy.accept_len` | 2.226 |
| `decode.prose_c1_greedy.forced_ok` | yes |
| `decode.prose_c4_greedy.decode_tok_s` | 132.4 |
| `decode.prose_c4_greedy.aggregate_tok_s` | 518.2 |
| `decode.prose_c4_greedy.ttft_s` | 0.0912 |
| `decode.prose_c4_greedy.accept_len` | 2.177 |
| `decode.prose_c4_greedy.forced_ok` | yes |
| `decode.prose_c1_sampled.decode_tok_s` | 245.9 |
| `decode.prose_c1_sampled.ttft_s` | 0.0321 |
| `decode.prose_c1_sampled.accept_len` | 2.165 |
| `decode.prose_c1_sampled.forced_ok` | yes |
| `decode.prose_c4_sampled.decode_tok_s` | 123.8 |
| `decode.prose_c4_sampled.aggregate_tok_s` | 478.0 |
| `decode.prose_c4_sampled.ttft_s` | 0.0899 |
| `decode.prose_c4_sampled.accept_len` | 2.060 |
| `decode.prose_c4_sampled.forced_ok` | yes |
| `decode.code_c1_greedy.decode_tok_s` | 527.4 |
| `decode.code_c1_greedy.ttft_s` | 0.0360 |
| `decode.code_c1_greedy.accept_len` | 4.631 |
| `decode.code_c1_greedy.forced_ok` | yes |
| `decode.code_c4_greedy.decode_tok_s` | 281.7 |
| `decode.code_c4_greedy.aggregate_tok_s` | 1,071.3 |
| `decode.code_c4_greedy.ttft_s` | 0.0739 |
| `decode.code_c4_greedy.accept_len` | 4.681 |
| `decode.code_c4_greedy.forced_ok` | yes |
| `decode.code_c1_sampled.decode_tok_s` | 540.2 |
| `decode.code_c1_sampled.ttft_s` | 0.0362 |
| `decode.code_c1_sampled.accept_len` | 4.822 |
| `decode.code_c1_sampled.forced_ok` | yes |
| `decode.code_c4_sampled.decode_tok_s` | 256.4 |
| `decode.code_c4_sampled.aggregate_tok_s` | 975.5 |
| `decode.code_c4_sampled.ttft_s` | 0.0619 |
| `decode.code_c4_sampled.accept_len` | 4.357 |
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
