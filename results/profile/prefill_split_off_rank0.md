GPU events 25303  streams 5  span 2272.76 ms  busy(union) 2247.16 ms (98.9%)  sum(kernel) 3198.52 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| gpu_memcpy | 1362.78 | 42.6 | 11865 |
| gemm | 578.12 | 18.1 | 3046 |
| moe_marlin | 383.02 | 12.0 | 574 |
| qsa_attn | 324.07 | 10.1 | 140 |
| hc | 218.75 | 6.8 | 1715 |
| copy/elementwise | 88.27 | 2.8 | 2036 |
| other | 75.41 | 2.4 | 3011 |
| gdn | 55.46 | 1.7 | 480 |
| moe_other | 45.87 | 1.4 | 578 |
| norm/act | 29.36 | 0.9 | 985 |
| indexer_topk | 20.14 | 0.6 | 48 |
| nccl/allreduce | 6.44 | 0.2 | 4 |
| ple_ngram | 6.19 | 0.2 | 28 |
| gpu_memset | 3.50 | 0.1 | 781 |
| sampling | 0.62 | 0.0 | 8 |
| hostar | 0.54 | 0.0 | 4 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `Memcpy DtoH (Device -> Pinned)` | 714.82 | 22.3 | 5828 | 122.7 |
| `Memcpy HtoD (Pinned -> Device)` | 638.91 | 20.0 | 5873 | 108.8 |
| `void marlin_moe_wna16::Marlin<>(int4 const*, int4 const*, int4*, int4*, int4 const*, int4 const*, float con...` | 383.02 | 12.0 | 574 | 667.3 |
| `_qsa_sparse_paged_gqa_splitk_kernel` | 301.58 | 9.4 | 44 | 6854.1 |
| `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_tn` | 197.86 | 6.2 | 1148 | 172.4 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8::Params)` | 166.23 | 5.2 | 298 | 557.8 |
| `_hc_combine_norm_kernel` | 126.38 | 4.0 | 565 | 223.7 |
| `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_tn` | 107.27 | 3.4 | 474 | 226.3 |
| `_hc_gate_mix_kernel` | 88.35 | 2.8 | 573 | 154.2 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x256_32x3_tn_align8::Params)` | 51.14 | 1.6 | 48 | 1065.4 |
| `void at::native::vectorized_elementwise_kernel<>)` | 46.67 | 1.5 | 1391 | 33.5 |
| `void vllm::moe::moe_sum_vec_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, int, long, long, int const...` | 42.47 | 1.3 | 287 | 148.0 |
| `_dequant_kernel` | 26.51 | 0.8 | 2344 | 11.3 |
| `chunk_fwd_kernel_o` | 24.16 | 0.8 | 120 | 201.4 |
| `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | 23.93 | 0.7 | 120 | 199.4 |
| `void vllm::persistent::persistent_topk_kernel<>)` | 20.01 | 0.6 | 44 | 454.9 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | 19.56 | 0.6 | 51 | 383.5 |
| `recompute_w_u_fwd_kernel` | 16.99 | 0.5 | 120 | 141.6 |
| `void vllm::act_and_mul_kernel<>(c10::BFloat16*, c10::BFloat16 const*, int, float, float, float)` | 16.60 | 0.5 | 574 | 28.9 |
| `merge_16x16_to_64x64_inverse_kernel` | 16.12 | 0.5 | 120 | 134.3 |
| `void gdn_conv::gdn_prefill_conv_kernel<>(gdn_conv::Ptrs)` | 15.75 | 0.5 | 120 | 131.2 |
| `_qsa_mqa_paged_prefill_kernel` | 15.64 | 0.5 | 44 | 355.6 |
| `_det_align_kernel` | 14.67 | 0.5 | 287 | 51.1 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<>, int, unsigned int)` | 12.79 | 0.4 | 136 | 94.1 |
| `ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_32x5_tn` | 12.51 | 0.4 | 246 | 50.8 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 11.84 | 0.4 | 295 | 40.1 |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x5_tn` | 11.23 | 0.4 | 414 | 27.1 |
| `layer_norm_fwd_kernel` | 10.85 | 0.3 | 120 | 90.4 |
| `Memcpy DtoD (Device -> Device)` | 9.05 | 0.3 | 164 | 55.2 |
| `_qsa_prepare_kernel` | 6.83 | 0.2 | 44 | 155.2 |
| `chunk_scaled_dot_kkt_fwd_kernel` | 6.69 | 0.2 | 120 | 55.8 |
| `ncclDevKernel_AllReduce_u8_RING(ncclDevKernelArgsStorage<>)` | 6.44 | 0.2 | 4 | 1610.7 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x6_tn_align8::Params)` | 4.92 | 0.2 | 82 | 60.1 |
| `Memset (Device)` | 3.50 | 0.1 | 781 | 4.5 |
| `void vllm::moe::topkGating<>(__nv_bfloat16 const*, bool const*, float*, int, int*, int*, int, int, int, boo...` | 3.39 | 0.1 | 287 | 11.8 |
| `_hc_silu_kernel` | 2.97 | 0.1 | 573 | 5.2 |
| `_ple_gate_kernel` | 2.36 | 0.1 | 4 | 588.9 |
| `void gemv2T_kernel_val<>, float, float)` | 2.34 | 0.1 | 4 | 584.2 |
| `_ple_conv_kernel` | 1.92 | 0.1 | 4 | 478.9 |
| `_grouped_gemma_rmsnorm_kernel` | 1.86 | 0.1 | 8 | 232.3 |
