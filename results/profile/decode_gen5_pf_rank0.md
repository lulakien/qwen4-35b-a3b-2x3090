GPU events 73351  streams 13  span 540.83 ms  busy(union) 408.25 ms (75.5%)  sum(kernel) 488.40 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| other | 187.25 | 38.3 | 22674 |
| moe_marlin | 77.87 | 15.9 | 4788 |
| gemm | 73.48 | 15.0 | 5705 |
| hc | 52.30 | 10.7 | 9945 |
| norm/act | 18.39 | 3.8 | 9006 |
| moe_other | 17.63 | 3.6 | 4845 |
| nccl/allreduce | 17.46 | 3.6 | 227 |
| copy/elementwise | 17.11 | 3.5 | 7793 |
| qsa_attn | 11.40 | 2.3 | 2907 |
| gpu_memcpy | 5.92 | 1.2 | 2072 |
| gdn | 4.66 | 1.0 | 1800 |
| ple_ngram | 2.10 | 0.4 | 568 |
| sampling | 1.10 | 0.2 | 340 |
| indexer_topk | 1.09 | 0.2 | 627 |
| hostar | 0.63 | 0.1 | 1 |
| gpu_memset | 0.03 | 0.0 | 53 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `_skinny_kernel` | 109.18 | 22.4 | 13557 | 8.1 |
| `void marlin_moe_wna16::Marlin<>(int4 const*, int4 const*, int4*, int4*, int4 const*, int4 const*, float con...` | 77.87 | 15.9 | 4788 | 16.3 |
| `void hostll_kernel<>(__nv_bfloat16 const*, __nv_bfloat16*, long, char*, long, int, unsigned int*, int, char...` | 44.41 | 9.1 | 4875 | 9.1 |
| `_hc_mix_kernel` | 41.98 | 8.6 | 4875 | 8.6 |
| `ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_tn` | 32.91 | 6.7 | 97 | 339.3 |
| `void dot_kernel<>)` | 21.96 | 4.5 | 2394 | 9.2 |
| `ncclDevKernel_AllGather_RING(ncclDevKernelArgsStorage<>)` | 15.67 | 3.2 | 170 | 92.2 |
| `_w8_kernel` | 13.92 | 2.8 | 171 | 81.4 |
| `_moefast_kernel` | 12.49 | 2.6 | 2353 | 5.3 |
| `_gdn_mtp_update_kernel` | 11.59 | 2.4 | 1680 | 6.9 |
| `void vllm::act_and_mul_kernel<>(c10::BFloat16*, c10::BFloat16 const*, int, float, float, float)` | 11.32 | 2.3 | 4788 | 2.4 |
| `_hc_combine_norm_kernel` | 9.85 | 2.0 | 4845 | 2.0 |
| `void at::native::vectorized_elementwise_kernel<>)` | 8.70 | 1.8 | 5709 | 1.5 |
| `void reduce_1Block_kernel<>)` | 8.09 | 1.7 | 2394 | 3.4 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 7.42 | 1.5 | 2508 | 3.0 |
| `void vllm::moe::moe_sum_vec_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, int, long, long, int const...` | 4.92 | 1.0 | 2394 | 2.1 |
| `_causal_conv1d_update_kernel` | 4.14 | 0.8 | 1680 | 2.5 |
| `_dequant_kernel` | 4.09 | 0.8 | 364 | 11.2 |
| `_qsa_sparse_paged_gqa_splitk_kernel` | 3.88 | 0.8 | 684 | 5.7 |
| `void cutlass::Kernel2<>(cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x1_tn_align8::Params)` | 3.03 | 0.6 | 56 | 54.1 |
| `_qsa_prepare_kernel` | 2.91 | 0.6 | 684 | 4.3 |
| `_gdn_mtp_gated_rmsnorm_kernel` | 2.49 | 0.5 | 1680 | 1.5 |
| `_qsa_merge_splitk_kernel` | 2.42 | 0.5 | 684 | 3.5 |
| `Memcpy HtoD (Pinned -> Device)` | 2.37 | 0.5 | 569 | 4.2 |
| `Memcpy DtoH (Device -> Pinned)` | 2.17 | 0.4 | 394 | 5.5 |
| `void at::native::index_elementwise_kernel<>)::{lambda(char*, char const*, long)#1} const&, bool)::{lambda(i...` | 2.12 | 0.4 | 629 | 3.4 |
| `ncclDevKernel_AllReduce_u8_RING(ncclDevKernelArgsStorage<>)` | 1.79 | 0.4 | 57 | 31.4 |
| `_qsa_mqa_paged_uniform_kernel` | 1.74 | 0.4 | 616 | 2.8 |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_32x6_tn` | 1.52 | 0.3 | 83 | 18.4 |
| `Memcpy DtoD (Device -> Device)` | 1.38 | 0.3 | 1109 | 1.2 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | 1.29 | 0.3 | 30 | 42.8 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x5_tn_align8::Params)` | 1.12 | 0.2 | 85 | 13.2 |
| `ampere_bf16_s16816gemm_bf16_64x128_ldg8_f2f_stages_64x4_tn` | 1.11 | 0.2 | 84 | 13.3 |
| `void vllm::persistent::persistent_topk_kernel<>)` | 1.09 | 0.2 | 627 | 1.7 |
| `void at::native::unrolled_elementwise_kernel<>)` | 0.80 | 0.2 | 284 | 2.8 |
| `memset32` | 0.69 | 0.1 | 616 | 1.1 |
| `hostag_kernel(uint4 const*, uint4*, long, char*, long, int, unsigned int*)` | 0.63 | 0.1 | 1 | 627.7 |
| `void gemv2T_kernel_val<>, float, float)` | 0.58 | 0.1 | 1 | 579.5 |
| `void cublasLt::splitKreduce_kernel<>, __nv_bfloat16 const*, __nv_bfloat16 const*, __nv_bfloat16*, __nv_bflo...` | 0.52 | 0.1 | 227 | 2.3 |
| `memcpy32_post` | 0.50 | 0.1 | 448 | 1.1 |
