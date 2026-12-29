GPU events 72372  streams 11  span 520.12 ms  busy(union) 394.56 ms (75.9%)  sum(kernel) 475.75 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| other | 206.50 | 43.4 | 25450 |
| moe_marlin | 78.97 | 16.6 | 4870 |
| hc | 51.77 | 10.9 | 10112 |
| gemm | 44.24 | 9.3 | 1014 |
| norm/act | 19.86 | 4.2 | 9160 |
| moe_other | 17.83 | 3.7 | 4928 |
| copy/elementwise | 17.18 | 3.6 | 7923 |
| gpu_memcpy | 12.98 | 2.7 | 2387 |
| qsa_attn | 11.59 | 2.4 | 2953 |
| gdn | 4.79 | 1.0 | 1830 |
| hostar | 4.08 | 0.9 | 116 |
| ple_ngram | 2.23 | 0.5 | 578 |
| nccl/allreduce | 1.58 | 0.3 | 58 |
| indexer_topk | 1.09 | 0.2 | 638 |
| sampling | 1.05 | 0.2 | 344 |
| gpu_memset | 0.01 | 0.0 | 11 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `_skinny_kernel` | 138.72 | 29.2 | 16188 | 8.6 |
| `void marlin_moe_wna16::Marlin<>(int4 const*, int4 const*, int4*, int4*, int4 const*, int4 const*, float con...` | 78.97 | 16.6 | 4870 | 16.2 |
| `_hc_mix_kernel` | 41.13 | 8.6 | 4959 | 8.3 |
| `void hostll_kernel<>(__nv_bfloat16 const*, __nv_bfloat16*, long, char*, long, int, unsigned int*, int, char...` | 33.67 | 7.1 | 4959 | 6.8 |
| `ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_tn` | 33.55 | 7.1 | 98 | 342.4 |
| `_w8_kernel` | 14.02 | 2.9 | 172 | 81.5 |
| `_moefast_kernel` | 12.69 | 2.7 | 2394 | 5.3 |
| `_gdn_mtp_update_kernel` | 11.78 | 2.5 | 1710 | 6.9 |
| `void vllm::act_and_mul_kernel<>(c10::BFloat16*, c10::BFloat16 const*, int, float, float, float)` | 11.62 | 2.4 | 4870 | 2.4 |
| `_hc_combine_norm_kernel` | 10.16 | 2.1 | 4927 | 2.1 |
| `void at::native::vectorized_elementwise_kernel<>)` | 9.62 | 2.0 | 5805 | 1.7 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 7.38 | 1.6 | 2551 | 2.9 |
| `Memcpy HtoD (Pinned -> Device)` | 5.77 | 1.2 | 690 | 8.4 |
| `Memcpy DtoH (Device -> Pinned)` | 5.66 | 1.2 | 512 | 11.0 |
| `void vllm::moe::moe_sum_vec_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, int, long, long, int const...` | 4.92 | 1.0 | 2435 | 2.0 |
| `_causal_conv1d_update_kernel` | 4.27 | 0.9 | 1710 | 2.5 |
| `_dequant_kernel` | 4.19 | 0.9 | 364 | 11.5 |
| `hostag_kernel(uint4 const*, uint4*, long, char*, long, int, unsigned int*)` | 4.08 | 0.9 | 116 | 35.2 |
| `_qsa_sparse_paged_gqa_splitk_kernel` | 3.94 | 0.8 | 695 | 5.7 |
| `void cutlass::Kernel2<>(cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x1_tn_align8::Params)` | 3.08 | 0.6 | 57 | 54.0 |
| `_qsa_prepare_kernel` | 2.98 | 0.6 | 695 | 4.3 |
| `_gdn_mtp_gated_rmsnorm_kernel` | 2.58 | 0.5 | 1710 | 1.5 |
| `_qsa_merge_splitk_kernel` | 2.46 | 0.5 | 695 | 3.5 |
| `void at::native::index_elementwise_kernel<>)::{lambda(char*, char const*, long)#1} const&, bool)::{lambda(i...` | 2.19 | 0.5 | 639 | 3.4 |
| `_qsa_mqa_paged_uniform_kernel` | 1.76 | 0.4 | 627 | 2.8 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | 1.71 | 0.4 | 41 | 41.8 |
| `ncclDevKernel_AllReduce_u8_RING(ncclDevKernelArgsStorage<>)` | 1.58 | 0.3 | 58 | 27.2 |
| `Memcpy DtoD (Device -> Device)` | 1.56 | 0.3 | 1185 | 1.3 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x5_tn_align8::Params)` | 1.11 | 0.2 | 85 | 13.1 |
| `ampere_bf16_s16816gemm_bf16_64x128_ldg8_f2f_stages_64x4_tn` | 1.11 | 0.2 | 84 | 13.2 |
| `void vllm::persistent::persistent_topk_kernel<>)` | 1.09 | 0.2 | 638 | 1.7 |
| `void at::native::unrolled_elementwise_kernel<>)` | 0.80 | 0.2 | 289 | 2.8 |
| `memset32` | 0.70 | 0.1 | 627 | 1.1 |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x5_tn` | 0.67 | 0.1 | 42 | 15.9 |
| `void gemv2T_kernel_val<>, float, float)` | 0.58 | 0.1 | 1 | 580.2 |
| `void cublasLt::splitKreduce_kernel<>, __nv_bfloat16 const*, __nv_bfloat16 const*, __nv_bfloat16*, __nv_bflo...` | 0.57 | 0.1 | 238 | 2.4 |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_32x6_tn` | 0.50 | 0.1 | 41 | 12.3 |
| `memcpy32_post` | 0.50 | 0.1 | 456 | 1.1 |
| `void at::native::elementwise_kernel<>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::Tens...` | 0.47 | 0.1 | 173 | 2.7 |
| `_resample_kernel` | 0.45 | 0.1 | 57 | 8.0 |
