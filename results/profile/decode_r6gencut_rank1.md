GPU events 72372  streams 11  span 544.31 ms  busy(union) 399.13 ms (73.3%)  sum(kernel) 481.93 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| gemm | 223.56 | 46.4 | 22741 |
| moe_marlin | 79.73 | 16.5 | 4870 |
| hc | 52.84 | 11.0 | 10112 |
| other | 33.61 | 7.0 | 6215 |
| moe_other | 18.36 | 3.8 | 4928 |
| norm/act | 17.48 | 3.6 | 7305 |
| copy/elementwise | 16.85 | 3.5 | 7630 |
| gpu_memcpy | 13.23 | 2.7 | 2387 |
| qsa_attn | 11.81 | 2.5 | 2953 |
| gdn | 5.02 | 1.0 | 1830 |
| hostar | 3.49 | 0.7 | 116 |
| nccl/allreduce | 2.50 | 0.5 | 58 |
| ple_ngram | 2.29 | 0.5 | 578 |
| indexer_topk | 1.13 | 0.2 | 638 |
| gpu_memset | 0.01 | 0.0 | 11 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `cutlass__skinny_kernel` | 141.45 | 29.4 | 16188 | 8.7 |
| `void marlin_moe_wna16::Marlin<>(int4 const*, int4 const*, int4*, int4*, int4 const*, int4 const*, float con...` | 79.73 | 16.5 | 4870 | 16.4 |
| `cutlass__hc_mix_kernel` | 42.03 | 8.7 | 4959 | 8.5 |
| `ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_tn` | 33.53 | 7.0 | 98 | 342.1 |
| `void hostll_kernel<>(__nv_bfloat16 const*, __nv_bfloat16*, long, char*, long, int, unsigned int*, int, char...` | 32.08 | 6.7 | 4959 | 6.5 |
| `cutlass__w8_kernel` | 13.99 | 2.9 | 172 | 81.3 |
| `cutlass__moefast_kernel` | 13.11 | 2.7 | 2394 | 5.5 |
| `cutlass__gdn_mtp_update_kernel` | 12.98 | 2.7 | 1710 | 7.6 |
| `void vllm::act_and_mul_kernel<>(c10::BFloat16*, c10::BFloat16 const*, int, float, float, float)` | 12.00 | 2.5 | 4870 | 2.5 |
| `cutlass__hc_combine_norm_kernel` | 10.31 | 2.1 | 4927 | 2.1 |
| `void at::native::vectorized_elementwise_kernel<>)` | 9.90 | 2.1 | 5805 | 1.7 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 7.38 | 1.5 | 2551 | 2.9 |
| `Memcpy DtoH (Device -> Pinned)` | 5.88 | 1.2 | 512 | 11.5 |
| `Memcpy HtoD (Pinned -> Device)` | 5.76 | 1.2 | 690 | 8.3 |
| `void vllm::moe::moe_sum_vec_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, int, long, long, int const...` | 5.04 | 1.0 | 2435 | 2.1 |
| `cutlass__causal_conv1d_update_kernel` | 4.50 | 0.9 | 1710 | 2.6 |
| `cutlass__dequant_kernel` | 4.07 | 0.8 | 364 | 11.2 |
| `cutlass__qsa_sparse_paged_gqa_splitk_kernel` | 3.96 | 0.8 | 695 | 5.7 |
| `hostag_kernel(uint4 const*, uint4*, long, char*, long, int, unsigned int*)` | 3.49 | 0.7 | 116 | 30.1 |
| `void cutlass::Kernel2<>(cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x1_tn_align8::Params)` | 3.07 | 0.6 | 57 | 53.9 |
| `cutlass__qsa_prepare_kernel` | 3.05 | 0.6 | 695 | 4.4 |
| `cutlass__gdn_mtp_gated_rmsnorm_kernel` | 2.62 | 0.5 | 1710 | 1.5 |
| `cutlass__qsa_merge_splitk_kernel` | 2.51 | 0.5 | 695 | 3.6 |
| `ncclDevKernel_AllReduce_u8_RING(ncclDevKernelArgsStorage<>)` | 2.50 | 0.5 | 58 | 43.2 |
| `void at::native::index_elementwise_kernel<>)::{lambda(char*, char const*, long)#1} const&, bool)::{lambda(i...` | 2.27 | 0.5 | 639 | 3.5 |
| `cutlass__qsa_mqa_paged_uniform_kernel` | 1.82 | 0.4 | 627 | 2.9 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | 1.71 | 0.4 | 41 | 41.8 |
| `Memcpy DtoD (Device -> Device)` | 1.59 | 0.3 | 1185 | 1.3 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x5_tn_align8::Params)` | 1.13 | 0.2 | 85 | 13.3 |
| `void vllm::persistent::persistent_topk_kernel<>)` | 1.13 | 0.2 | 638 | 1.8 |
| `ampere_bf16_s16816gemm_bf16_64x128_ldg8_f2f_stages_64x4_tn` | 1.12 | 0.2 | 84 | 13.3 |
| `void at::native::unrolled_elementwise_kernel<>)` | 0.83 | 0.2 | 289 | 2.9 |
| `memset32` | 0.72 | 0.1 | 627 | 1.1 |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x5_tn` | 0.67 | 0.1 | 42 | 16.0 |
| `void gemv2T_kernel_val<>, float, float)` | 0.58 | 0.1 | 1 | 580.4 |
| `void cublasLt::splitKreduce_kernel<>, __nv_bfloat16 const*, __nv_bfloat16 const*, __nv_bfloat16*, __nv_bflo...` | 0.56 | 0.1 | 238 | 2.4 |
| `memcpy32_post` | 0.51 | 0.1 | 456 | 1.1 |
| `void at::native::(anonymous namespace)::indexSelectSmallIndex<>, int, int, unsigned int, long)` | 0.50 | 0.1 | 116 | 4.3 |
| `cutlass__resample_kernel` | 0.48 | 0.1 | 57 | 8.4 |
| `void at::native::elementwise_kernel<>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::Tens...` | 0.48 | 0.1 | 173 | 2.7 |
