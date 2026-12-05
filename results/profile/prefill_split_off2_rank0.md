GPU events 25303  streams 5  span 2289.56 ms  busy(union) 2256.55 ms (98.6%)  sum(kernel) 3345.96 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| gpu_memcpy | 1518.47 | 45.4 | 11865 |
| gemm | 573.39 | 17.1 | 3046 |
| moe_marlin | 380.71 | 11.4 | 574 |
| qsa_attn | 321.62 | 9.6 | 140 |
| hc | 218.67 | 6.5 | 1715 |
| copy/elementwise | 88.31 | 2.6 | 2036 |
| other | 75.21 | 2.2 | 3011 |
| gdn | 55.17 | 1.6 | 480 |
| moe_other | 45.86 | 1.4 | 578 |
| norm/act | 29.34 | 0.9 | 985 |
| indexer_topk | 20.02 | 0.6 | 48 |
| ple_ngram | 7.20 | 0.2 | 28 |
| nccl/allreduce | 6.94 | 0.2 | 4 |
| gpu_memset | 3.85 | 0.1 | 781 |
| sampling | 0.63 | 0.0 | 8 |
| hostar | 0.57 | 0.0 | 4 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `Memcpy DtoH (Device -> Pinned)` | 769.36 | 23.0 | 5828 | 132.0 |
| `Memcpy HtoD (Pinned -> Device)` | 740.05 | 22.1 | 5873 | 126.0 |
| `void marlin_moe_wna16::Marlin<>(int4 const*, int4 const*, int4*, int4*, int4 const*, int4 const*, float con...` | 380.71 | 11.4 | 574 | 663.3 |
| `_qsa_sparse_paged_gqa_splitk_kernel` | 299.23 | 8.9 | 44 | 6800.8 |
| `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_tn` | 195.91 | 5.9 | 1148 | 170.6 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8::Params)` | 165.03 | 4.9 | 298 | 553.8 |
| `_hc_combine_norm_kernel` | 126.38 | 3.8 | 565 | 223.7 |
| `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_tn` | 106.37 | 3.2 | 474 | 224.4 |
| `_hc_gate_mix_kernel` | 88.29 | 2.6 | 573 | 154.1 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x256_32x3_tn_align8::Params)` | 50.69 | 1.5 | 48 | 1056.1 |
| `void at::native::vectorized_elementwise_kernel<>)` | 46.72 | 1.4 | 1391 | 33.6 |
| `void vllm::moe::moe_sum_vec_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, int, long, long, int const...` | 42.49 | 1.3 | 287 | 148.0 |
| `_dequant_kernel` | 26.54 | 0.8 | 2344 | 11.3 |
| `chunk_fwd_kernel_o` | 24.07 | 0.7 | 120 | 200.6 |
| `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | 23.74 | 0.7 | 120 | 197.8 |
| `void vllm::persistent::persistent_topk_kernel<>)` | 19.90 | 0.6 | 44 | 452.3 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | 19.43 | 0.6 | 51 | 380.9 |
| `recompute_w_u_fwd_kernel` | 16.97 | 0.5 | 120 | 141.4 |
| `void vllm::act_and_mul_kernel<>(c10::BFloat16*, c10::BFloat16 const*, int, float, float, float)` | 16.60 | 0.5 | 574 | 28.9 |
| `merge_16x16_to_64x64_inverse_kernel` | 15.97 | 0.5 | 120 | 133.1 |
| `void gdn_conv::gdn_prefill_conv_kernel<>(gdn_conv::Ptrs)` | 15.81 | 0.5 | 120 | 131.7 |
| `_qsa_mqa_paged_prefill_kernel` | 15.54 | 0.5 | 44 | 353.2 |
| `_det_align_kernel` | 14.62 | 0.4 | 287 | 50.9 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<>, int, unsigned int)` | 12.78 | 0.4 | 136 | 94.0 |
| `ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_32x5_tn` | 12.41 | 0.4 | 246 | 50.4 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 11.77 | 0.4 | 295 | 39.9 |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x5_tn` | 11.11 | 0.3 | 414 | 26.8 |
| `layer_norm_fwd_kernel` | 10.83 | 0.3 | 120 | 90.3 |
| `Memcpy DtoD (Device -> Device)` | 9.06 | 0.3 | 164 | 55.2 |
| `ncclDevKernel_AllReduce_u8_RING(ncclDevKernelArgsStorage<>)` | 6.94 | 0.2 | 4 | 1736.2 |
| `_qsa_prepare_kernel` | 6.83 | 0.2 | 44 | 155.2 |
| `chunk_scaled_dot_kkt_fwd_kernel` | 6.70 | 0.2 | 120 | 55.8 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x6_tn_align8::Params)` | 5.00 | 0.1 | 82 | 60.9 |
| `Memset (Device)` | 3.85 | 0.1 | 781 | 4.9 |
| `void vllm::moe::topkGating<>(__nv_bfloat16 const*, bool const*, float*, int, int*, int*, int, int, int, boo...` | 3.37 | 0.1 | 287 | 11.7 |
| `_hc_silu_kernel` | 2.95 | 0.1 | 573 | 5.2 |
| `_lookup_ple_embedding_from_pinned_kernel` | 2.89 | 0.1 | 4 | 722.5 |
| `_ple_gate_kernel` | 2.35 | 0.1 | 4 | 588.2 |
| `void gemv2T_kernel_val<>, float, float)` | 2.34 | 0.1 | 4 | 584.6 |
| `_ple_conv_kernel` | 1.89 | 0.1 | 4 | 471.8 |
