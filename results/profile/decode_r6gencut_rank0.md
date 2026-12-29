GPU events 72372  streams 11  span 544.31 ms  busy(union) 395.70 ms (72.7%)  sum(kernel) 478.26 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| gemm | 222.65 | 46.6 | 22741 |
| moe_marlin | 78.95 | 16.5 | 4870 |
| hc | 52.24 | 10.9 | 10112 |
| other | 35.46 | 7.4 | 6215 |
| moe_other | 17.96 | 3.8 | 4928 |
| norm/act | 17.04 | 3.6 | 7305 |
| copy/elementwise | 16.54 | 3.5 | 7630 |
| gpu_memcpy | 13.26 | 2.8 | 2387 |
| qsa_attn | 11.59 | 2.4 | 2953 |
| gdn | 4.95 | 1.0 | 1830 |
| hostar | 3.33 | 0.7 | 116 |
| ple_ngram | 2.25 | 0.5 | 578 |
| indexer_topk | 1.11 | 0.2 | 638 |
| nccl/allreduce | 0.91 | 0.2 | 58 |
| gpu_memset | 0.01 | 0.0 | 11 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `cutlass__skinny_kernel` | 140.84 | 29.4 | 16188 | 8.7 |
| `void marlin_moe_wna16::Marlin<>(int4 const*, int4 const*, int4*, int4*, int4 const*, int4 const*, float con...` | 78.95 | 16.5 | 4870 | 16.2 |
| `cutlass__hc_mix_kernel` | 41.64 | 8.7 | 4959 | 8.4 |
| `void hostll_kernel<>(__nv_bfloat16 const*, __nv_bfloat16*, long, char*, long, int, unsigned int*, int, char...` | 33.88 | 7.1 | 4959 | 6.8 |
| `ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_tn` | 33.51 | 7.0 | 98 | 341.9 |
| `cutlass__w8_kernel` | 14.04 | 2.9 | 172 | 81.6 |
| `cutlass__gdn_mtp_update_kernel` | 12.84 | 2.7 | 1710 | 7.5 |
| `cutlass__moefast_kernel` | 12.84 | 2.7 | 2394 | 5.4 |
| `void vllm::act_and_mul_kernel<>(c10::BFloat16*, c10::BFloat16 const*, int, float, float, float)` | 11.78 | 2.5 | 4870 | 2.4 |
| `cutlass__hc_combine_norm_kernel` | 10.11 | 2.1 | 4927 | 2.1 |
| `void at::native::vectorized_elementwise_kernel<>)` | 9.68 | 2.0 | 5805 | 1.7 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 7.20 | 1.5 | 2551 | 2.8 |
| `Memcpy DtoH (Device -> Pinned)` | 5.92 | 1.2 | 512 | 11.6 |
| `Memcpy HtoD (Pinned -> Device)` | 5.78 | 1.2 | 690 | 8.4 |
| `void vllm::moe::moe_sum_vec_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, int, long, long, int const...` | 4.92 | 1.0 | 2435 | 2.0 |
| `cutlass__causal_conv1d_update_kernel` | 4.44 | 0.9 | 1710 | 2.6 |
| `cutlass__dequant_kernel` | 4.06 | 0.8 | 364 | 11.1 |
| `cutlass__qsa_sparse_paged_gqa_splitk_kernel` | 3.89 | 0.8 | 695 | 5.6 |
| `hostag_kernel(uint4 const*, uint4*, long, char*, long, int, unsigned int*)` | 3.33 | 0.7 | 116 | 28.7 |
| `void cutlass::Kernel2<>(cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x1_tn_align8::Params)` | 3.09 | 0.6 | 57 | 54.2 |
| `cutlass__qsa_prepare_kernel` | 2.97 | 0.6 | 695 | 4.3 |
| `cutlass__gdn_mtp_gated_rmsnorm_kernel` | 2.59 | 0.5 | 1710 | 1.5 |
| `cutlass__qsa_merge_splitk_kernel` | 2.49 | 0.5 | 695 | 3.6 |
| `void at::native::index_elementwise_kernel<>)::{lambda(char*, char const*, long)#1} const&, bool)::{lambda(i...` | 2.18 | 0.5 | 639 | 3.4 |
| `cutlass__qsa_mqa_paged_uniform_kernel` | 1.78 | 0.4 | 627 | 2.8 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | 1.71 | 0.4 | 41 | 41.6 |
| `Memcpy DtoD (Device -> Device)` | 1.57 | 0.3 | 1185 | 1.3 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x5_tn_align8::Params)` | 1.12 | 0.2 | 85 | 13.2 |
| `void vllm::persistent::persistent_topk_kernel<>)` | 1.11 | 0.2 | 638 | 1.7 |
| `ampere_bf16_s16816gemm_bf16_64x128_ldg8_f2f_stages_64x4_tn` | 1.10 | 0.2 | 84 | 13.1 |
| `ncclDevKernel_AllReduce_u8_RING(ncclDevKernelArgsStorage<>)` | 0.91 | 0.2 | 58 | 15.7 |
| `void at::native::unrolled_elementwise_kernel<>)` | 0.81 | 0.2 | 289 | 2.8 |
| `memset32` | 0.71 | 0.1 | 627 | 1.1 |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x5_tn` | 0.65 | 0.1 | 42 | 15.5 |
| `void gemv2T_kernel_val<>, float, float)` | 0.58 | 0.1 | 1 | 579.9 |
| `void cublasLt::splitKreduce_kernel<>, __nv_bfloat16 const*, __nv_bfloat16 const*, __nv_bfloat16*, __nv_bflo...` | 0.55 | 0.1 | 238 | 2.3 |
| `memcpy32_post` | 0.51 | 0.1 | 456 | 1.1 |
| `void at::native::(anonymous namespace)::indexSelectSmallIndex<>, int, int, unsigned int, long)` | 0.50 | 0.1 | 116 | 4.3 |
| `cutlass__resample_kernel` | 0.48 | 0.1 | 57 | 8.4 |
| `void at::native::elementwise_kernel<>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::Tens...` | 0.47 | 0.1 | 173 | 2.7 |
