GPU events 73123  streams 11  span 536.20 ms  busy(union) 421.47 ms (78.6%)  sum(kernel) 501.67 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| other | 196.95 | 39.3 | 22674 |
| moe_marlin | 77.64 | 15.5 | 4788 |
| gemm | 72.77 | 14.5 | 5705 |
| hc | 60.77 | 12.1 | 9945 |
| norm/act | 18.28 | 3.6 | 9006 |
| moe_other | 17.34 | 3.5 | 4845 |
| copy/elementwise | 16.34 | 3.3 | 7565 |
| qsa_attn | 11.36 | 2.3 | 2907 |
| nccl/allreduce | 9.31 | 1.9 | 113 |
| gpu_memcpy | 5.91 | 1.2 | 2072 |
| hostar | 5.72 | 1.1 | 115 |
| gdn | 4.78 | 1.0 | 1800 |
| ple_ngram | 2.33 | 0.5 | 568 |
| indexer_topk | 1.08 | 0.2 | 627 |
| sampling | 1.03 | 0.2 | 340 |
| gpu_memset | 0.04 | 0.0 | 53 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `_skinny_kernel` | 109.24 | 21.8 | 13557 | 8.1 |
| `void marlin_moe_wna16::Marlin<>(int4 const*, int4 const*, int4*, int4*, int4 const*, int4 const*, float con...` | 77.64 | 15.5 | 4788 | 16.2 |
| `_hc_mix_kernel` | 50.34 | 10.0 | 4875 | 10.3 |
| `void hostll_kernel<>(__nv_bfloat16 const*, __nv_bfloat16*, long, char*, long, int, unsigned int*)` | 34.04 | 6.8 | 4875 | 7.0 |
| `_w8_kernel` | 33.73 | 6.7 | 171 | 197.3 |
| `ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_tn` | 32.85 | 6.5 | 97 | 338.6 |
| `void dot_kernel<>)` | 22.23 | 4.4 | 2394 | 9.3 |
| `_moefast_kernel` | 12.38 | 2.5 | 2353 | 5.3 |
| `_gdn_mtp_update_kernel` | 11.57 | 2.3 | 1680 | 6.9 |
| `void vllm::act_and_mul_kernel<>(c10::BFloat16*, c10::BFloat16 const*, int, float, float, float)` | 11.26 | 2.2 | 4788 | 2.4 |
| `_hc_combine_norm_kernel` | 9.94 | 2.0 | 4845 | 2.1 |
| `ncclDevKernel_AllGather_RING(ncclDevKernelArgsStorage<>)` | 8.39 | 1.7 | 56 | 149.8 |
| `void at::native::vectorized_elementwise_kernel<>)` | 8.28 | 1.7 | 5595 | 1.5 |
| `void reduce_1Block_kernel<>)` | 7.90 | 1.6 | 2394 | 3.3 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 7.43 | 1.5 | 2508 | 3.0 |
| `hostag_kernel(uint4 const*, uint4*, long, char*, long, int, unsigned int*)` | 5.72 | 1.1 | 115 | 49.8 |
| `void vllm::moe::moe_sum_vec_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, int, long, long, int const...` | 4.77 | 1.0 | 2394 | 2.0 |
| `_causal_conv1d_update_kernel` | 4.27 | 0.9 | 1680 | 2.5 |
| `_dequant_kernel` | 4.05 | 0.8 | 364 | 11.1 |
| `_qsa_sparse_paged_gqa_splitk_kernel` | 3.85 | 0.8 | 684 | 5.6 |
| `void cutlass::Kernel2<>(cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x1_tn_align8::Params)` | 3.06 | 0.6 | 56 | 54.6 |
| `_qsa_prepare_kernel` | 2.91 | 0.6 | 684 | 4.3 |
| `_gdn_mtp_gated_rmsnorm_kernel` | 2.50 | 0.5 | 1680 | 1.5 |
| `_qsa_merge_splitk_kernel` | 2.41 | 0.5 | 684 | 3.5 |
| `Memcpy HtoD (Pinned -> Device)` | 2.28 | 0.5 | 569 | 4.0 |
| `Memcpy DtoH (Device -> Pinned)` | 2.27 | 0.5 | 394 | 5.8 |
| `_qsa_mqa_paged_uniform_kernel` | 1.74 | 0.3 | 616 | 2.8 |
| `void at::native::index_elementwise_kernel<>)::{lambda(char*, char const*, long)#1} const&, bool)::{lambda(i...` | 1.61 | 0.3 | 515 | 3.1 |
| `Memcpy DtoD (Device -> Device)` | 1.36 | 0.3 | 1109 | 1.2 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | 1.29 | 0.3 | 30 | 43.0 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x5_tn_align8::Params)` | 1.11 | 0.2 | 85 | 13.1 |
| `ampere_bf16_s16816gemm_bf16_64x128_ldg8_f2f_stages_64x4_tn` | 1.09 | 0.2 | 84 | 13.0 |
| `void vllm::persistent::persistent_topk_kernel<>)` | 1.08 | 0.2 | 627 | 1.7 |
| `ncclDevKernel_AllReduce_u8_RING(ncclDevKernelArgsStorage<>)` | 0.92 | 0.2 | 57 | 16.1 |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_32x6_tn` | 0.88 | 0.2 | 83 | 10.6 |
| `void at::native::unrolled_elementwise_kernel<>)` | 0.78 | 0.2 | 284 | 2.8 |
| `memset32` | 0.68 | 0.1 | 616 | 1.1 |
| `void gemv2T_kernel_val<>, float, float)` | 0.58 | 0.1 | 1 | 579.1 |
| `_lookup_ple_embedding_from_pinned_kernel` | 0.53 | 0.1 | 57 | 9.2 |
| `void cublasLt::splitKreduce_kernel<>, __nv_bfloat16 const*, __nv_bfloat16 const*, __nv_bfloat16*, __nv_bflo...` | 0.50 | 0.1 | 227 | 2.2 |
