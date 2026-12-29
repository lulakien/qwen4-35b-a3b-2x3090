GPU events 21917  streams 5  span 1969.59 ms  busy(union) 1960.08 ms (99.5%)  sum(kernel) 3238.95 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| gpu_memcpy | 1317.16 | 40.7 | 9738 |
| gemm | 639.69 | 19.7 | 2592 |
| moe_marlin | 406.28 | 12.5 | 480 |
| qsa_attn | 328.22 | 10.1 | 126 |
| hc | 212.58 | 6.6 | 1428 |
| copy/elementwise | 83.56 | 2.6 | 1946 |
| other | 78.66 | 2.4 | 2845 |
| gdn | 59.18 | 1.8 | 720 |
| moe_other | 44.81 | 1.4 | 483 |
| norm/act | 28.45 | 0.9 | 906 |
| indexer_topk | 20.26 | 0.6 | 33 |
| ple_ngram | 9.38 | 0.3 | 21 |
| nccl/allreduce | 6.36 | 0.2 | 3 |
| gpu_memset | 3.20 | 0.1 | 587 |
| hostar | 0.62 | 0.0 | 3 |
| sampling | 0.53 | 0.0 | 6 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `Memcpy DtoH (Device -> Pinned)` | 707.60 | 21.8 | 4836 | 146.3 |
| `Memcpy HtoD (Pinned -> Device)` | 607.96 | 18.8 | 4869 | 124.9 |
| `void marlin_moe_wna16::Marlin<>(int4 const*, int4 const*, int4*, int4*, int4 const*, int4 const*, float con...` | 406.28 | 12.5 | 480 | 846.4 |
| `_qsa_sparse_paged_gqa_splitk_kernel` | 306.16 | 9.5 | 60 | 5102.7 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8::Params)` | 179.65 | 5.5 | 326 | 551.1 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | 130.92 | 4.0 | 123 | 1064.4 |
| `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_tn` | 128.47 | 4.0 | 548 | 234.4 |
| `_hc_combine_norm_kernel` | 122.90 | 3.8 | 471 | 260.9 |
| `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_tn` | 119.33 | 3.7 | 757 | 157.6 |
| `_hc_gate_mix_kernel` | 85.72 | 2.6 | 477 | 179.7 |
| `void at::native::vectorized_elementwise_kernel<>)` | 46.49 | 1.4 | 1414 | 32.9 |
| `void vllm::moe::moe_sum_vec_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, int, long, long, int const...` | 41.36 | 1.3 | 240 | 172.3 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x256_32x3_tn_align8::Params)` | 36.56 | 1.1 | 49 | 746.1 |
| `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | 26.58 | 0.8 | 180 | 147.7 |
| `_dequant_kernel` | 25.75 | 0.8 | 2097 | 12.3 |
| `chunk_fwd_kernel_o` | 25.46 | 0.8 | 180 | 141.4 |
| `void vllm::persistent::persistent_topk_kernel<>)` | 20.16 | 0.6 | 30 | 671.9 |
| `merge_16x16_to_64x64_inverse_kernel` | 19.06 | 0.6 | 180 | 105.9 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x4_tn_align8::Params)` | 17.62 | 0.5 | 160 | 110.1 |
| `void vllm::act_and_mul_kernel<>(c10::BFloat16*, c10::BFloat16 const*, int, float, float, float)` | 16.34 | 0.5 | 480 | 34.0 |
| `recompute_w_u_fwd_kernel` | 16.17 | 0.5 | 180 | 89.8 |
| `void gdn_conv::gdn_prefill_conv_kernel<>(gdn_conv::Ptrs)` | 16.12 | 0.5 | 180 | 89.6 |
| `_det_align_kernel` | 16.05 | 0.5 | 240 | 66.9 |
| `_qsa_mqa_paged_prefill_kernel` | 15.74 | 0.5 | 30 | 524.7 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 11.87 | 0.4 | 246 | 48.3 |
| `layer_norm_fwd_kernel` | 10.95 | 0.3 | 180 | 60.8 |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x5_tn` | 10.57 | 0.3 | 380 | 27.8 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x64_32x4_tn_align8::Params)` | 9.61 | 0.3 | 160 | 60.1 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<>, int, unsigned int)` | 8.10 | 0.2 | 63 | 128.5 |
| `ncclDevKernel_AllReduce_u8_RING(ncclDevKernelArgsStorage<>)` | 6.36 | 0.2 | 3 | 2120.4 |
| `_qsa_prepare_kernel` | 6.30 | 0.2 | 30 | 210.1 |
| `chunk_scaled_dot_kkt_fwd_kernel` | 6.26 | 0.2 | 180 | 34.8 |
| `_lookup_ple_embedding_from_pinned_kernel` | 5.00 | 0.2 | 3 | 1666.6 |
| `void vllm::moe::topkGating<>(__nv_bfloat16 const*, bool const*, float*, int, int*, int*, int, int, int, boo...` | 3.45 | 0.1 | 240 | 14.4 |
| `Memset (Device)` | 3.20 | 0.1 | 587 | 5.5 |
| `_hc_silu_kernel` | 2.91 | 0.1 | 477 | 6.1 |
| `void gemv2T_kernel_val<>, float, float)` | 2.79 | 0.1 | 43 | 64.9 |
| `_ple_gate_kernel` | 2.36 | 0.1 | 3 | 785.0 |
| `ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_32x5_tn` | 2.27 | 0.1 | 40 | 56.8 |
| `_ple_conv_kernel` | 1.97 | 0.1 | 3 | 656.9 |
