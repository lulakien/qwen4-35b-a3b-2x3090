GPU events 26482  streams 5  span 2110.05 ms  busy(union) 2077.54 ms (98.5%)  sum(kernel) 3175.47 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| gpu_memcpy | 1293.53 | 40.7 | 11775 |
| gemm | 597.76 | 18.8 | 3211 |
| moe_marlin | 393.94 | 12.4 | 574 |
| qsa_attn | 340.70 | 10.7 | 173 |
| hc | 218.54 | 6.9 | 1715 |
| copy/elementwise | 83.65 | 2.6 | 2312 |
| other | 79.29 | 2.5 | 3356 |
| gdn | 56.51 | 1.8 | 840 |
| moe_other | 46.24 | 1.5 | 578 |
| norm/act | 29.63 | 0.9 | 1075 |
| indexer_topk | 20.94 | 0.7 | 48 |
| nccl/allreduce | 6.43 | 0.2 | 4 |
| ple_ngram | 6.35 | 0.2 | 28 |
| gpu_memset | 1.08 | 0.0 | 781 |
| sampling | 0.63 | 0.0 | 8 |
| hostar | 0.25 | 0.0 | 4 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `Memcpy DtoH (Device -> Pinned)` | 661.76 | 20.8 | 5828 | 113.5 |
| `Memcpy HtoD (Pinned -> Device)` | 629.42 | 19.8 | 5873 | 107.2 |
| `void marlin_moe_wna16::Marlin<>(int4 const*, int4 const*, int4*, int4*, int4 const*, int4 const*, float con...` | 393.94 | 12.4 | 574 | 686.3 |
| `_qsa_sparse_paged_gqa_splitk_kernel` | 317.54 | 10.0 | 77 | 4123.9 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8::Params)` | 296.24 | 9.3 | 616 | 480.9 |
| `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_tn` | 129.66 | 4.1 | 720 | 180.1 |
| `_hc_combine_norm_kernel` | 126.25 | 4.0 | 565 | 223.5 |
| `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_tn` | 121.40 | 3.8 | 902 | 134.6 |
| `_hc_gate_mix_kernel` | 88.23 | 2.8 | 573 | 154.0 |
| `void at::native::vectorized_elementwise_kernel<>)` | 47.84 | 1.5 | 1661 | 28.8 |
| `void vllm::moe::moe_sum_vec_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, int, long, long, int const...` | 42.73 | 1.3 | 287 | 148.9 |
| `_dequant_kernel` | 29.94 | 0.9 | 2509 | 11.9 |
| `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | 25.01 | 0.8 | 210 | 119.1 |
| `chunk_fwd_kernel_o` | 24.37 | 0.8 | 210 | 116.0 |
| `void vllm::persistent::persistent_topk_kernel<>)` | 20.82 | 0.7 | 44 | 473.1 |
| `merge_16x16_to_64x64_inverse_kernel` | 17.10 | 0.5 | 210 | 81.4 |
| `void vllm::act_and_mul_kernel<>(c10::BFloat16*, c10::BFloat16 const*, int, float, float, float)` | 16.83 | 0.5 | 574 | 29.3 |
| `_qsa_mqa_paged_prefill_kernel` | 16.26 | 0.5 | 44 | 369.5 |
| `void gdn_conv::gdn_prefill_conv_kernel<>(gdn_conv::Ptrs)` | 16.12 | 0.5 | 210 | 76.8 |
| `recompute_w_u_fwd_kernel` | 16.06 | 0.5 | 210 | 76.5 |
| `_det_align_kernel` | 15.10 | 0.5 | 287 | 52.6 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 11.90 | 0.4 | 295 | 40.3 |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x5_tn` | 11.53 | 0.4 | 426 | 27.1 |
| `layer_norm_fwd_kernel` | 10.88 | 0.3 | 210 | 51.8 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | 10.33 | 0.3 | 45 | 229.6 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x256_32x3_tn_align8::Params)` | 10.00 | 0.3 | 18 | 555.3 |
| `_qsa_prepare_kernel` | 6.89 | 0.2 | 44 | 156.5 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<>, int, unsigned int)` | 6.63 | 0.2 | 52 | 127.6 |
| `ncclDevKernel_AllReduce_u8_RING(ncclDevKernelArgsStorage<>)` | 6.43 | 0.2 | 4 | 1607.4 |
| `ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_32x5_tn` | 6.41 | 0.2 | 123 | 52.1 |
| `chunk_scaled_dot_kkt_fwd_kernel` | 6.22 | 0.2 | 210 | 29.6 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x6_tn_align8::Params)` | 4.99 | 0.2 | 82 | 60.8 |
| `void vllm::moe::topkGating<>(__nv_bfloat16 const*, bool const*, float*, int, int*, int*, int, int, int, boo...` | 3.51 | 0.1 | 287 | 12.2 |
| `_hc_silu_kernel` | 3.01 | 0.1 | 573 | 5.2 |
| `_ple_gate_kernel` | 2.36 | 0.1 | 4 | 589.8 |
| `Memcpy DtoD (Device -> Device)` | 2.36 | 0.1 | 74 | 31.9 |
| `void gemv2T_kernel_val<>, float, float)` | 2.34 | 0.1 | 4 | 584.0 |
| `_lookup_ple_embedding_from_pinned_kernel` | 2.00 | 0.1 | 4 | 499.3 |
| `_ple_conv_kernel` | 1.92 | 0.1 | 4 | 480.5 |
| `_grouped_gemma_rmsnorm_kernel` | 1.90 | 0.1 | 8 | 238.0 |
