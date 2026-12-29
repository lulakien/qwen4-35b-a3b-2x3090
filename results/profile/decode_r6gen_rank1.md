GPU events 72372  streams 11  span 520.12 ms  busy(union) 393.87 ms (75.7%)  sum(kernel) 476.25 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| other | 205.33 | 43.1 | 25450 |
| moe_marlin | 79.28 | 16.6 | 4870 |
| hc | 52.57 | 11.0 | 10112 |
| gemm | 43.77 | 9.2 | 1014 |
| norm/act | 20.37 | 4.3 | 9160 |
| moe_other | 18.14 | 3.8 | 4928 |
| copy/elementwise | 17.38 | 3.7 | 7923 |
| gpu_memcpy | 13.21 | 2.8 | 2387 |
| qsa_attn | 11.80 | 2.5 | 2953 |
| gdn | 5.01 | 1.1 | 1830 |
| hostar | 3.19 | 0.7 | 116 |
| ple_ngram | 2.28 | 0.5 | 578 |
| nccl/allreduce | 1.75 | 0.4 | 58 |
| indexer_topk | 1.12 | 0.2 | 638 |
| sampling | 1.04 | 0.2 | 344 |
| gpu_memset | 0.01 | 0.0 | 11 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `_skinny_kernel` | 140.09 | 29.4 | 16188 | 8.7 |
| `void marlin_moe_wna16::Marlin<>(int4 const*, int4 const*, int4*, int4*, int4 const*, int4 const*, float con...` | 79.28 | 16.6 | 4870 | 16.3 |
| `_hc_mix_kernel` | 41.72 | 8.8 | 4959 | 8.4 |
| `ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_tn` | 33.53 | 7.0 | 98 | 342.1 |
| `void hostll_kernel<>(__nv_bfloat16 const*, __nv_bfloat16*, long, char*, long, int, unsigned int*, int, char...` | 31.08 | 6.5 | 4959 | 6.3 |
| `_w8_kernel` | 14.05 | 3.0 | 172 | 81.7 |
| `_moefast_kernel` | 12.95 | 2.7 | 2394 | 5.4 |
| `_gdn_mtp_update_kernel` | 11.95 | 2.5 | 1710 | 7.0 |
| `void vllm::act_and_mul_kernel<>(c10::BFloat16*, c10::BFloat16 const*, int, float, float, float)` | 11.91 | 2.5 | 4870 | 2.4 |
| `_hc_combine_norm_kernel` | 10.35 | 2.2 | 4927 | 2.1 |
| `void at::native::vectorized_elementwise_kernel<>)` | 9.89 | 2.1 | 5805 | 1.7 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 7.43 | 1.6 | 2551 | 2.9 |
| `Memcpy DtoH (Device -> Pinned)` | 5.86 | 1.2 | 512 | 11.4 |
| `Memcpy HtoD (Pinned -> Device)` | 5.77 | 1.2 | 690 | 8.4 |
| `void vllm::moe::moe_sum_vec_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, int, long, long, int const...` | 4.98 | 1.0 | 2435 | 2.0 |
| `_causal_conv1d_update_kernel` | 4.48 | 0.9 | 1710 | 2.6 |
| `_dequant_kernel` | 4.07 | 0.9 | 364 | 11.2 |
| `_qsa_sparse_paged_gqa_splitk_kernel` | 4.01 | 0.8 | 695 | 5.8 |
| `hostag_kernel(uint4 const*, uint4*, long, char*, long, int, unsigned int*)` | 3.19 | 0.7 | 116 | 27.5 |
| `void cutlass::Kernel2<>(cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x1_tn_align8::Params)` | 3.06 | 0.6 | 57 | 53.7 |
| `_qsa_prepare_kernel` | 3.03 | 0.6 | 695 | 4.4 |
| `_gdn_mtp_gated_rmsnorm_kernel` | 2.60 | 0.5 | 1710 | 1.5 |
| `_qsa_merge_splitk_kernel` | 2.50 | 0.5 | 695 | 3.6 |
| `void at::native::index_elementwise_kernel<>)::{lambda(char*, char const*, long)#1} const&, bool)::{lambda(i...` | 2.24 | 0.5 | 639 | 3.5 |
| `_qsa_mqa_paged_uniform_kernel` | 1.79 | 0.4 | 627 | 2.9 |
| `ncclDevKernel_AllReduce_u8_RING(ncclDevKernelArgsStorage<>)` | 1.75 | 0.4 | 58 | 30.2 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | 1.71 | 0.4 | 41 | 41.8 |
| `Memcpy DtoD (Device -> Device)` | 1.58 | 0.3 | 1185 | 1.3 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x5_tn_align8::Params)` | 1.13 | 0.2 | 85 | 13.3 |
| `void vllm::persistent::persistent_topk_kernel<>)` | 1.12 | 0.2 | 638 | 1.8 |
| `ampere_bf16_s16816gemm_bf16_64x128_ldg8_f2f_stages_64x4_tn` | 1.12 | 0.2 | 84 | 13.3 |
| `void at::native::unrolled_elementwise_kernel<>)` | 0.82 | 0.2 | 289 | 2.8 |
| `memset32` | 0.71 | 0.1 | 627 | 1.1 |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x5_tn` | 0.67 | 0.1 | 42 | 16.0 |
| `void gemv2T_kernel_val<>, float, float)` | 0.58 | 0.1 | 1 | 580.6 |
| `void cublasLt::splitKreduce_kernel<>, __nv_bfloat16 const*, __nv_bfloat16 const*, __nv_bfloat16*, __nv_bflo...` | 0.56 | 0.1 | 238 | 2.4 |
| `memcpy32_post` | 0.51 | 0.1 | 456 | 1.1 |
| `void at::native::elementwise_kernel<>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::Tens...` | 0.47 | 0.1 | 173 | 2.7 |
| `_resample_kernel` | 0.47 | 0.1 | 57 | 8.2 |
| `_lookup_ple_embedding_from_pinned_kernel` | 0.45 | 0.1 | 58 | 7.8 |
