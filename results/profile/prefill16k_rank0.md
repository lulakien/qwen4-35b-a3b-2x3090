GPU events 29771  streams 8  span 2187.85 ms  busy(union) 2163.18 ms (98.9%)  sum(kernel) 2168.19 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| nccl/allreduce | 800.19 | 36.9 | 1222 |
| gemm | 414.47 | 19.1 | 7957 |
| moe_marlin | 323.72 | 14.9 | 1318 |
| qsa_attn | 272.86 | 12.6 | 597 |
| hc | 150.68 | 6.9 | 4043 |
| copy/elementwise | 42.69 | 2.0 | 4230 |
| gdn | 40.52 | 1.9 | 1740 |
| moe_other | 40.40 | 1.9 | 2652 |
| other | 36.11 | 1.7 | 2029 |
| norm/act | 19.46 | 0.9 | 2416 |
| indexer_topk | 11.51 | 0.5 | 176 |
| gpu_memcpy | 5.75 | 0.3 | 798 |
| ple_ngram | 5.48 | 0.3 | 132 |
| hostar | 3.95 | 0.2 | 207 |
| gpu_memset | 0.33 | 0.0 | 238 |
| sampling | 0.05 | 0.0 | 16 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `ncclDevKernel_AllReduce_bf16_RING(ncclDevKernelArgsStorage<>)` | 768.30 | 35.4 | 1176 | 653.3 |
| `void marlin_moe_wna16::Marlin<>(int4 const*, int4 const*, int4*, int4*, int4 const*, int4 const*, float con...` | 323.72 | 14.9 | 1318 | 245.6 |
| `_qsa_sparse_paged_gqa_splitk_kernel` | 255.62 | 11.8 | 179 | 1428.1 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8::Params)` | 187.75 | 8.7 | 1120 | 167.6 |
| `_hc_combine_norm_kernel` | 84.69 | 3.9 | 1321 | 64.1 |
| `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_tn` | 65.89 | 3.0 | 1146 | 57.5 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x6_tn_align8::Params)` | 62.33 | 2.9 | 1066 | 58.5 |
| `_hc_gate_mix_kernel` | 62.16 | 2.9 | 1353 | 45.9 |
| `void vllm::moe::moe_sum_vec_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, int, long, long, int const...` | 29.71 | 1.4 | 659 | 45.1 |
| `ncclDevKernel_AllGather_RING(ncclDevKernelArgsStorage<>)` | 26.48 | 1.2 | 30 | 882.7 |
| `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | 18.56 | 0.9 | 420 | 44.2 |
| `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_tn` | 17.44 | 0.8 | 619 | 28.2 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | 17.37 | 0.8 | 42 | 413.6 |
| `chunk_fwd_kernel_o` | 16.20 | 0.7 | 420 | 38.6 |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_32x6_tn` | 15.31 | 0.7 | 559 | 27.4 |
| `merge_16x16_to_64x64_inverse_kernel` | 14.35 | 0.7 | 420 | 34.2 |
| `void at::native::vectorized_elementwise_kernel<>)` | 12.97 | 0.6 | 2042 | 6.4 |
| `_qsa_mqa_paged_prefill_kernel` | 12.27 | 0.6 | 154 | 79.7 |
| `void gdn_conv::gdn_prefill_conv_kernel<>(gdn_conv::Ptrs)` | 12.08 | 0.6 | 420 | 28.8 |
| `void vllm::persistent::persistent_topk_kernel<>)` | 11.51 | 0.5 | 176 | 65.4 |
| `void vllm::act_and_mul_kernel<>(c10::BFloat16*, c10::BFloat16 const*, int, float, float, float)` | 11.41 | 0.5 | 1318 | 8.7 |
| `ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_tn` | 11.31 | 0.5 | 539 | 21.0 |
| `recompute_w_u_fwd_kernel` | 10.14 | 0.5 | 420 | 24.1 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 9.58 | 0.4 | 691 | 13.9 |
| `void gemv2T_kernel_val<>, float, float)` | 8.77 | 0.4 | 55 | 159.4 |
| `ampere_bf16_s16816gemm_bf16_64x128_ldg8_f2f_stages_32x6_tn` | 8.36 | 0.4 | 82 | 101.9 |
| `_skinny_kernel` | 7.78 | 0.4 | 833 | 9.3 |
| `layer_norm_fwd_kernel` | 5.84 | 0.3 | 420 | 13.9 |
| `Memcpy DtoD (Device -> Device)` | 5.59 | 0.3 | 616 | 9.1 |
| `ncclDevKernel_AllReduce_u8_RING(ncclDevKernelArgsStorage<>)` | 5.41 | 0.2 | 16 | 338.3 |
