GPU events 24590  streams 5  span 2418.48 ms  busy(union) 2392.47 ms (98.9%)  sum(kernel) 3213.20 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| gpu_memcpy | 1355.21 | 42.2 | 11865 |
| gemm | 564.39 | 17.6 | 2650 |
| moe_marlin | 374.95 | 11.7 | 574 |
| qsa_attn | 312.88 | 9.7 | 140 |
| hc | 216.93 | 6.8 | 1373 |
| copy/elementwise | 124.58 | 3.9 | 2272 |
| gdn | 54.62 | 1.7 | 480 |
| other | 54.13 | 1.7 | 2328 |
| moe_other | 52.19 | 1.6 | 1152 |
| nccl/allreduce | 44.12 | 1.4 | 12 |
| norm/act | 29.27 | 0.9 | 985 |
| indexer_topk | 19.56 | 0.6 | 48 |
| ple_ngram | 6.27 | 0.2 | 28 |
| gpu_memset | 3.05 | 0.1 | 671 |
| sampling | 0.61 | 0.0 | 8 |
| hostar | 0.43 | 0.0 | 4 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `Memcpy DtoH (Device -> Pinned)` | 715.49 | 22.3 | 5828 | 122.8 |
| `Memcpy HtoD (Pinned -> Device)` | 630.67 | 19.6 | 5873 | 107.4 |
| `void marlin_moe_wna16::Marlin<>(int4 const*, int4 const*, int4*, int4*, int4 const*, int4 const*, float con...` | 374.95 | 11.7 | 574 | 653.2 |
| `_qsa_sparse_paged_gqa_splitk_kernel` | 290.87 | 9.1 | 44 | 6610.6 |
| `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_tn` | 197.43 | 6.1 | 1035 | 190.8 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | 149.63 | 4.7 | 131 | 1142.2 |
| `_hc_combine_norm_kernel` | 125.62 | 3.9 | 451 | 278.5 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x256_32x3_tn_align8::Params)` | 103.53 | 3.2 | 165 | 627.4 |
| `_hc_gate_mix_kernel` | 87.45 | 2.7 | 459 | 190.5 |
| `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_tn` | 54.02 | 1.7 | 246 | 219.6 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<>, int, unsigned int)` | 47.21 | 1.5 | 250 | 188.8 |
| `void at::native::vectorized_elementwise_kernel<>)` | 46.97 | 1.5 | 1391 | 33.8 |
