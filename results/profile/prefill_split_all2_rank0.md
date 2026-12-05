GPU events 26482  streams 5  span 2107.19 ms  busy(union) 2073.86 ms (98.4%)  sum(kernel) 3170.09 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| gpu_memcpy | 1294.75 | 40.8 | 11775 |
| gemm | 596.23 | 18.8 | 3211 |
| moe_marlin | 391.22 | 12.3 | 574 |
| qsa_attn | 338.99 | 10.7 | 173 |
| hc | 218.50 | 6.9 | 1715 |
| copy/elementwise | 83.59 | 2.6 | 2312 |
| other | 79.10 | 2.5 | 3356 |
| gdn | 56.52 | 1.8 | 840 |
| moe_other | 46.25 | 1.5 | 578 |
| norm/act | 29.61 | 0.9 | 1075 |
| indexer_topk | 20.89 | 0.7 | 48 |
| nccl/allreduce | 6.26 | 0.2 | 4 |
| ple_ngram | 6.16 | 0.2 | 28 |
| gpu_memset | 1.13 | 0.0 | 781 |
| sampling | 0.63 | 0.0 | 8 |
| hostar | 0.25 | 0.0 | 4 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `Memcpy DtoH (Device -> Pinned)` | 663.49 | 20.9 | 5828 | 113.8 |
| `Memcpy HtoD (Pinned -> Device)` | 628.91 | 19.8 | 5873 | 107.1 |
| `void marlin_moe_wna16::Marlin<>(int4 const*, int4 const*, int4*, int4*, int4 const*, int4 const*, float con...` | 391.22 | 12.3 | 574 | 681.6 |
| `_qsa_sparse_paged_gqa_splitk_kernel` | 315.92 | 10.0 | 77 | 4102.9 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8::Params)` | 295.75 | 9.3 | 616 | 480.1 |
| `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_tn` | 129.01 | 4.1 | 720 | 179.2 |
| `_hc_combine_norm_kernel` | 126.23 | 4.0 | 565 | 223.4 |
| `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_tn` | 121.02 | 3.8 | 902 | 134.2 |
| `_hc_gate_mix_kernel` | 88.24 | 2.8 | 573 | 154.0 |
| `void at::native::vectorized_elementwise_kernel<>)` | 47.86 | 1.5 | 1661 | 28.8 |
| `void vllm::moe::moe_sum_vec_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, int, long, long, int const...` | 42.78 | 1.3 | 287 | 149.1 |
| `_dequant_kernel` | 29.92 | 0.9 | 2509 | 11.9 |
| `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | 24.95 | 0.8 | 210 | 118.8 |
| `chunk_fwd_kernel_o` | 24.46 | 0.8 | 210 | 116.5 |
| `void vllm::persistent::persistent_topk_kernel<>)` | 20.77 | 0.7 | 44 | 471.9 |
| `merge_16x16_to_64x64_inverse_kernel` | 17.05 | 0.5 | 210 | 81.2 |
| `void vllm::act_and_mul_kernel<>(c10::BFloat16*, c10::BFloat16 const*, int, float, float, float)` | 16.79 | 0.5 | 574 | 29.2 |
| `_qsa_mqa_paged_prefill_kernel` | 16.17 | 0.5 | 44 | 367.5 |
| `void gdn_conv::gdn_prefill_conv_kernel<>(gdn_conv::Ptrs)` | 16.07 | 0.5 | 210 | 76.5 |
| `recompute_w_u_fwd_kernel` | 16.01 | 0.5 | 210 | 76.2 |
| `_det_align_kernel` | 15.01 | 0.5 | 287 | 52.3 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 11.87 | 0.4 | 295 | 40.2 |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x5_tn` | 11.48 | 0.4 | 426 | 27.0 |
| `layer_norm_fwd_kernel` | 10.90 | 0.3 | 210 | 51.9 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | 10.40 | 0.3 | 45 | 231.1 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x256_32x3_tn_align8::Params)` | 10.06 | 0.3 | 18 | 559.1 |
| `_qsa_prepare_kernel` | 6.88 | 0.2 | 44 | 156.4 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<>, int, unsigned int)` | 6.63 | 0.2 | 52 | 127.5 |
| `ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_32x5_tn` | 6.39 | 0.2 | 123 | 51.9 |
| `ncclDevKernel_AllReduce_u8_RING(ncclDevKernelArgsStorage<>)` | 6.26 | 0.2 | 4 | 1566.2 |
| `chunk_scaled_dot_kkt_fwd_kernel` | 6.21 | 0.2 | 210 | 29.6 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x6_tn_align8::Params)` | 4.98 | 0.2 | 82 | 60.7 |
| `void vllm::moe::topkGating<>(__nv_bfloat16 const*, bool const*, float*, int, int*, int*, int, int, int, boo...` | 3.46 | 0.1 | 287 | 12.0 |
| `_hc_silu_kernel` | 2.98 | 0.1 | 573 | 5.2 |
| `Memcpy DtoD (Device -> Device)` | 2.35 | 0.1 | 74 | 31.8 |
| `_ple_gate_kernel` | 2.34 | 0.1 | 4 | 584.6 |
| `void gemv2T_kernel_val<>, float, float)` | 2.34 | 0.1 | 4 | 584.2 |
| `_ple_conv_kernel` | 1.90 | 0.1 | 4 | 475.0 |
| `_grouped_gemma_rmsnorm_kernel` | 1.86 | 0.1 | 8 | 232.1 |
| `_lookup_ple_embedding_from_pinned_kernel` | 1.85 | 0.1 | 4 | 462.3 |
