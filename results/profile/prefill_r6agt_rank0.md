GPU events 21917  streams 5  span 1969.55 ms  busy(union) 1945.45 ms (98.8%)  sum(kernel) 3041.28 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| gpu_memcpy | 1237.37 | 40.7 | 9738 |
| gemm | 591.04 | 19.4 | 2592 |
| moe_marlin | 377.50 | 12.4 | 480 |
| qsa_attn | 304.63 | 10.0 | 126 |
| hc | 210.35 | 6.9 | 1428 |
| copy/elementwise | 82.79 | 2.7 | 1946 |
| other | 75.77 | 2.5 | 2845 |
| gdn | 55.91 | 1.8 | 720 |
| moe_other | 44.88 | 1.5 | 483 |
| norm/act | 28.56 | 0.9 | 906 |
| indexer_topk | 18.77 | 0.6 | 33 |
| nccl/allreduce | 6.22 | 0.2 | 3 |
| ple_ngram | 6.11 | 0.2 | 21 |
| gpu_memset | 0.74 | 0.0 | 587 |
| sampling | 0.49 | 0.0 | 6 |
| hostar | 0.15 | 0.0 | 3 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `Memcpy DtoH (Device -> Pinned)` | 633.16 | 20.8 | 4836 | 130.9 |
| `Memcpy HtoD (Pinned -> Device)` | 602.60 | 19.8 | 4869 | 123.8 |
| `void marlin_moe_wna16::Marlin<>(int4 const*, int4 const*, int4*, int4*, int4 const*, int4 const*, float con...` | 377.50 | 12.4 | 480 | 786.5 |
| `_qsa_sparse_paged_gqa_splitk_kernel` | 283.69 | 9.3 | 60 | 4728.1 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8::Params)` | 165.52 | 5.4 | 326 | 507.7 |
| `_hc_combine_norm_kernel` | 121.64 | 4.0 | 471 | 258.3 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | 120.73 | 4.0 | 123 | 981.5 |
| `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_tn` | 117.90 | 3.9 | 548 | 215.2 |
| `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_tn` | 110.96 | 3.6 | 757 | 146.6 |
| `_hc_gate_mix_kernel` | 84.87 | 2.8 | 477 | 177.9 |
| `void at::native::vectorized_elementwise_kernel<>)` | 46.10 | 1.5 | 1414 | 32.6 |
| `void vllm::moe::moe_sum_vec_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, int, long, long, int const...` | 41.67 | 1.4 | 240 | 173.6 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x256_32x3_tn_align8::Params)` | 33.62 | 1.1 | 49 | 686.0 |
| `_dequant_kernel` | 25.49 | 0.8 | 2097 | 12.2 |
| `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | 24.50 | 0.8 | 180 | 136.1 |
| `chunk_fwd_kernel_o` | 24.39 | 0.8 | 180 | 135.5 |
| `void vllm::persistent::persistent_topk_kernel<>)` | 18.67 | 0.6 | 30 | 622.4 |
| `merge_16x16_to_64x64_inverse_kernel` | 17.66 | 0.6 | 180 | 98.1 |
| `void vllm::act_and_mul_kernel<>(c10::BFloat16*, c10::BFloat16 const*, int, float, float, float)` | 16.40 | 0.5 | 480 | 34.2 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x4_tn_align8::Params)` | 16.24 | 0.5 | 160 | 101.5 |
| `recompute_w_u_fwd_kernel` | 16.17 | 0.5 | 180 | 89.8 |
| `void gdn_conv::gdn_prefill_conv_kernel<>(gdn_conv::Ptrs)` | 16.14 | 0.5 | 180 | 89.7 |
| `_det_align_kernel` | 14.84 | 0.5 | 240 | 61.8 |
| `_qsa_mqa_paged_prefill_kernel` | 14.65 | 0.5 | 30 | 488.4 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 11.47 | 0.4 | 246 | 46.6 |
| `layer_norm_fwd_kernel` | 11.04 | 0.4 | 180 | 61.3 |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x5_tn` | 10.40 | 0.3 | 380 | 27.4 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x64_32x4_tn_align8::Params)` | 8.91 | 0.3 | 160 | 55.7 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<>, int, unsigned int)` | 8.10 | 0.3 | 63 | 128.6 |
| `_qsa_prepare_kernel` | 6.27 | 0.2 | 30 | 209.1 |
| `ncclDevKernel_AllReduce_u8_RING(ncclDevKernelArgsStorage<>)` | 6.22 | 0.2 | 3 | 2071.7 |
| `chunk_scaled_dot_kkt_fwd_kernel` | 6.17 | 0.2 | 180 | 34.3 |
| `void vllm::moe::topkGating<>(__nv_bfloat16 const*, bool const*, float*, int, int*, int*, int, int, int, boo...` | 3.21 | 0.1 | 240 | 13.4 |
| `_hc_silu_kernel` | 2.78 | 0.1 | 477 | 5.8 |
| `void gemv2T_kernel_val<>, float, float)` | 2.78 | 0.1 | 43 | 64.6 |
| `_ple_gate_kernel` | 2.35 | 0.1 | 3 | 783.9 |
| `ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_32x5_tn` | 2.10 | 0.1 | 40 | 52.4 |
| `_grouped_gemma_rmsnorm_kernel` | 1.88 | 0.1 | 6 | 313.6 |
| `_ple_conv_kernel` | 1.88 | 0.1 | 3 | 626.7 |
| `_lookup_ple_embedding_from_pinned_kernel` | 1.82 | 0.1 | 3 | 608.0 |
