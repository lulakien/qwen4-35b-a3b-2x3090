GPU events 25303  streams 5  span 2289.53 ms  busy(union) 2259.38 ms (98.7%)  sum(kernel) 3432.96 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| gpu_memcpy | 1529.72 | 44.6 | 11865 |
| gemm | 604.54 | 17.6 | 3046 |
| moe_marlin | 401.96 | 11.7 | 574 |
| qsa_attn | 336.96 | 9.8 | 140 |
| hc | 218.81 | 6.4 | 1715 |
| copy/elementwise | 88.90 | 2.6 | 2036 |
| other | 77.25 | 2.3 | 3011 |
| gdn | 57.57 | 1.7 | 480 |
| moe_other | 46.08 | 1.3 | 578 |
| norm/act | 29.52 | 0.9 | 985 |
| indexer_topk | 21.07 | 0.6 | 48 |
| ple_ngram | 9.45 | 0.3 | 28 |
| nccl/allreduce | 6.88 | 0.2 | 4 |
| gpu_memset | 3.39 | 0.1 | 781 |
| sampling | 0.64 | 0.0 | 8 |
| hostar | 0.20 | 0.0 | 4 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `Memcpy DtoH (Device -> Pinned)` | 780.17 | 22.7 | 5828 | 133.9 |
| `Memcpy HtoD (Pinned -> Device)` | 740.49 | 21.6 | 5873 | 126.1 |
| `void marlin_moe_wna16::Marlin<>(int4 const*, int4 const*, int4*, int4*, int4 const*, int4 const*, float con...` | 401.96 | 11.7 | 574 | 700.3 |
| `_qsa_sparse_paged_gqa_splitk_kernel` | 313.78 | 9.1 | 44 | 7131.3 |
| `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_tn` | 206.79 | 6.0 | 1148 | 180.1 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8::Params)` | 174.60 | 5.1 | 298 | 585.9 |
| `_hc_combine_norm_kernel` | 126.29 | 3.7 | 565 | 223.5 |
| `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_tn` | 112.87 | 3.3 | 474 | 238.1 |
| `_hc_gate_mix_kernel` | 88.41 | 2.6 | 573 | 154.3 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x256_32x3_tn_align8::Params)` | 53.16 | 1.5 | 48 | 1107.5 |
| `void at::native::vectorized_elementwise_kernel<>)` | 46.90 | 1.4 | 1391 | 33.7 |
| `void vllm::moe::moe_sum_vec_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, int, long, long, int const...` | 42.52 | 1.2 | 287 | 148.2 |
| `_dequant_kernel` | 26.74 | 0.8 | 2344 | 11.4 |
| `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | 25.13 | 0.7 | 120 | 209.4 |
| `chunk_fwd_kernel_o` | 24.96 | 0.7 | 120 | 208.0 |
| `void vllm::persistent::persistent_topk_kernel<>)` | 20.94 | 0.6 | 44 | 475.9 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | 20.10 | 0.6 | 51 | 394.1 |
| `recompute_w_u_fwd_kernel` | 17.07 | 0.5 | 120 | 142.2 |
| `merge_16x16_to_64x64_inverse_kernel` | 16.89 | 0.5 | 120 | 140.8 |
| `void vllm::act_and_mul_kernel<>(c10::BFloat16*, c10::BFloat16 const*, int, float, float, float)` | 16.70 | 0.5 | 574 | 29.1 |
| `_qsa_mqa_paged_prefill_kernel` | 16.33 | 0.5 | 44 | 371.1 |
| `void gdn_conv::gdn_prefill_conv_kernel<>(gdn_conv::Ptrs)` | 15.92 | 0.5 | 120 | 132.7 |
| `_det_align_kernel` | 15.43 | 0.4 | 287 | 53.8 |
| `ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_32x5_tn` | 13.14 | 0.4 | 246 | 53.4 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<>, int, unsigned int)` | 12.81 | 0.4 | 136 | 94.2 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 12.05 | 0.4 | 295 | 40.9 |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x5_tn` | 11.17 | 0.3 | 414 | 27.0 |
| `layer_norm_fwd_kernel` | 10.88 | 0.3 | 120 | 90.7 |
| `Memcpy DtoD (Device -> Device)` | 9.06 | 0.3 | 164 | 55.3 |
| `ncclDevKernel_AllReduce_u8_RING(ncclDevKernelArgsStorage<>)` | 6.88 | 0.2 | 4 | 1719.5 |
| `_qsa_prepare_kernel` | 6.84 | 0.2 | 44 | 155.4 |
| `chunk_scaled_dot_kkt_fwd_kernel` | 6.78 | 0.2 | 120 | 56.5 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x6_tn_align8::Params)` | 5.14 | 0.1 | 82 | 62.7 |
| `_lookup_ple_embedding_from_pinned_kernel` | 5.10 | 0.1 | 4 | 1273.9 |
| `void vllm::moe::topkGating<>(__nv_bfloat16 const*, bool const*, float*, int, int*, int*, int, int, int, boo...` | 3.56 | 0.1 | 287 | 12.4 |
| `Memset (Device)` | 3.39 | 0.1 | 781 | 4.3 |
| `_hc_silu_kernel` | 3.05 | 0.1 | 573 | 5.3 |
| `_ple_gate_kernel` | 2.36 | 0.1 | 4 | 589.8 |
| `void gemv2T_kernel_val<>, float, float)` | 2.34 | 0.1 | 4 | 584.3 |
| `_ple_conv_kernel` | 1.93 | 0.1 | 4 | 482.8 |
