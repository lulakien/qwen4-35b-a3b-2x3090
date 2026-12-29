GPU events 46040  streams 91  span 347.21 ms  busy(union) 323.46 ms (93.2%)  sum(kernel) 387.70 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| gemm | 150.63 | 38.9 | 15269 |
| moe_marlin | 73.74 | 19.0 | 2800 |
| hostar | 39.63 | 10.2 | 3210 |
| hc | 31.26 | 8.1 | 5716 |
| copy/elementwise | 19.01 | 4.9 | 4551 |
| norm/act | 18.99 | 4.9 | 5182 |
| gpu_memcpy | 13.64 | 3.5 | 1303 |
| moe_other | 12.09 | 3.1 | 2835 |
| nccl/allreduce | 10.43 | 2.7 | 116 |
| qsa_attn | 8.67 | 2.2 | 1645 |
| gdn | 4.04 | 1.0 | 1140 |
| other | 2.18 | 0.6 | 1424 |
| indexer_topk | 1.91 | 0.5 | 490 |
| ple_ngram | 1.48 | 0.4 | 348 |
| gpu_memset | 0.01 | 0.0 | 11 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `cutlass__skinny_kernel` | 86.06 | 22.2 | 10125 | 8.5 |
| `void marlin_moe_wna16::Marlin<>(int4 const*, int4 const*, int4*, int4*, int4 const*, int4 const*, float con...` | 73.74 | 19.0 | 2800 | 26.3 |
| `void hostar_kernel<>(__nv_bfloat16 const*, __nv_bfloat16*, long, char*, long, int, unsigned int*, int, char...` | 38.71 | 10.0 | 3139 | 12.3 |
| `cutlass__hc_mix_kernel` | 24.76 | 6.4 | 2754 | 9.0 |
| `ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_tn` | 21.03 | 5.4 | 115 | 182.9 |
| `cutlass__gdn_mtp_update_kernel` | 17.34 | 4.5 | 1020 | 17.0 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 12.80 | 3.3 | 1470 | 8.7 |
| `void at::native::vectorized_elementwise_kernel<>)` | 12.64 | 3.3 | 3330 | 3.8 |
| `ncclDevKernel_AllReduce_bf16_RING(ncclDevKernelArgsStorage<>)` | 9.01 | 2.3 | 81 | 111.3 |
| `cutlass__moefast_kernel` | 8.63 | 2.2 | 1360 | 6.3 |
| `void vllm::act_and_mul_kernel<>(c10::BFloat16*, c10::BFloat16 const*, int, float, float, float)` | 7.46 | 1.9 | 2975 | 2.5 |
| `Memcpy DtoH (Device -> Pinned)` | 6.42 | 1.7 | 342 | 18.8 |
| `Memcpy HtoD (Pinned -> Device)` | 6.31 | 1.6 | 381 | 16.6 |
| `cutlass__hc_combine_norm_kernel` | 6.05 | 1.6 | 2765 | 2.2 |
| `cutlass__w8_kernel` | 4.31 | 1.1 | 36 | 119.7 |
| `cutlass__dequant_kernel` | 4.29 | 1.1 | 352 | 12.2 |
| `cutlass__causal_conv1d_update_kernel` | 3.50 | 0.9 | 1020 | 3.4 |
| `void vllm::moe::moe_sum_vec_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, int, long, long, int const...` | 3.29 | 0.8 | 1400 | 2.4 |
| `cutlass__qsa_prepare_kernel` | 2.32 | 0.6 | 350 | 6.6 |
| `cutlass__gdn_mtp_gated_rmsnorm_kernel` | 2.19 | 0.6 | 1020 | 2.1 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_tn_align8::Params)` | 2.17 | 0.6 | 210 | 10.3 |
| `cutlass__qsa_sparse_paged_gqa_splitk_kernel` | 2.03 | 0.5 | 350 | 5.8 |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x6_tn` | 1.96 | 0.5 | 34 | 57.7 |
| `void flash::flash_fwd_splitkv_kernel<>(flash::Flash_fwd_params)` | 1.82 | 0.5 | 175 | 10.4 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | 1.72 | 0.4 | 40 | 43.1 |
| `ncclDevKernel_AllReduce_u8_RING(ncclDevKernelArgsStorage<>)` | 1.42 | 0.4 | 35 | 40.5 |
| `void cublasLt::splitKreduce_kernel<>, __nv_bfloat16 const*, __nv_bfloat16 const*, __nv_bfloat16*, __nv_bflo...` | 1.18 | 0.3 | 441 | 2.7 |
| `cutlass__qsa_mqa_paged_uniform_kernel` | 1.18 | 0.3 | 340 | 3.5 |
| `cutlass__qsa_merge_splitk_kernel` | 1.12 | 0.3 | 350 | 3.2 |
| `ampere_bf16_s16816gemm_bf16_64x128_ldg8_f2f_stages_64x4_tn` | 1.07 | 0.3 | 81 | 13.2 |
| `void flashinfer::sampling::RadixTopKKernel_Unified<>(__nv_bfloat16*, int*, __nv_bfloat16*, int const*, int*...` | 1.06 | 0.3 | 70 | 15.2 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x5_tn_align8::Params)` | 1.06 | 0.3 | 82 | 12.9 |
| `void at::native::unrolled_elementwise_kernel<>)` | 1.06 | 0.3 | 279 | 3.8 |
| `hostag_kernel(uint4 const*, uint4*, long, char*, long, int, unsigned int*)` | 0.93 | 0.2 | 71 | 13.1 |
| `cutlass__dflash2_grouped_conv_kernel` | 0.93 | 0.2 | 700 | 1.3 |
| `void vllm::rms_norm_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, long, long, long, long, c10::BFloa...` | 0.92 | 0.2 | 457 | 2.0 |
| `Memcpy DtoD (Device -> Device)` | 0.91 | 0.2 | 580 | 1.6 |
| `std::enable_if<>(c10::BFloat16*, long, c10::BFloat16*, c10::BFloat16 const*, float, int, int, long)` | 0.81 | 0.2 | 350 | 2.3 |
| `void cutlass::Kernel2<>(cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_tn_align8::Params)` | 0.75 | 0.2 | 70 | 10.7 |
| `void at::native::index_elementwise_kernel<>)::{lambda(char*, char const*, long)#1} const&, bool)::{lambda(i...` | 0.74 | 0.2 | 247 | 3.0 |
