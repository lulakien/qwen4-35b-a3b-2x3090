GPU events 46040  streams 91  span 346.96 ms  busy(union) 319.56 ms (92.1%)  sum(kernel) 383.29 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| gemm | 148.77 | 38.8 | 15269 |
| moe_marlin | 72.95 | 19.0 | 2800 |
| hostar | 42.16 | 11.0 | 3210 |
| hc | 30.33 | 7.9 | 5716 |
| norm/act | 19.62 | 5.1 | 5182 |
| copy/elementwise | 18.10 | 4.7 | 4551 |
| gpu_memcpy | 13.45 | 3.5 | 1303 |
| moe_other | 11.70 | 3.1 | 2835 |
| qsa_attn | 8.42 | 2.2 | 1645 |
| nccl/allreduce | 8.36 | 2.2 | 116 |
| gdn | 3.96 | 1.0 | 1140 |
| other | 2.13 | 0.6 | 1424 |
| indexer_topk | 1.87 | 0.5 | 490 |
| ple_ngram | 1.47 | 0.4 | 348 |
| gpu_memset | 0.01 | 0.0 | 11 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `cutlass__skinny_kernel` | 85.18 | 22.2 | 10125 | 8.4 |
| `void marlin_moe_wna16::Marlin<>(int4 const*, int4 const*, int4*, int4*, int4 const*, int4 const*, float con...` | 72.95 | 19.0 | 2800 | 26.1 |
| `void hostar_kernel<>(__nv_bfloat16 const*, __nv_bfloat16*, long, char*, long, int, unsigned int*, int, char...` | 41.37 | 10.8 | 3139 | 13.2 |
| `cutlass__hc_mix_kernel` | 24.00 | 6.3 | 2754 | 8.7 |
| `ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_tn` | 20.97 | 5.5 | 115 | 182.3 |
| `cutlass__gdn_mtp_update_kernel` | 16.67 | 4.4 | 1020 | 16.3 |
| `void at::native::vectorized_elementwise_kernel<>)` | 13.41 | 3.5 | 3330 | 4.0 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 12.03 | 3.1 | 1470 | 8.2 |
| `cutlass__moefast_kernel` | 8.34 | 2.2 | 1360 | 6.1 |
| `ncclDevKernel_AllReduce_bf16_RING(ncclDevKernelArgsStorage<>)` | 7.72 | 2.0 | 81 | 95.3 |
| `void vllm::act_and_mul_kernel<>(c10::BFloat16*, c10::BFloat16 const*, int, float, float, float)` | 7.31 | 1.9 | 2975 | 2.5 |
| `Memcpy DtoH (Device -> Pinned)` | 6.29 | 1.6 | 342 | 18.4 |
| `Memcpy HtoD (Pinned -> Device)` | 6.27 | 1.6 | 381 | 16.5 |
| `cutlass__hc_combine_norm_kernel` | 5.90 | 1.5 | 2765 | 2.1 |
| `cutlass__w8_kernel` | 4.30 | 1.1 | 36 | 119.4 |
| `cutlass__dequant_kernel` | 4.27 | 1.1 | 352 | 12.1 |
| `cutlass__causal_conv1d_update_kernel` | 3.45 | 0.9 | 1020 | 3.4 |
| `void vllm::moe::moe_sum_vec_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, int, long, long, int const...` | 3.20 | 0.8 | 1400 | 2.3 |
| `cutlass__qsa_prepare_kernel` | 2.27 | 0.6 | 350 | 6.5 |
| `cutlass__gdn_mtp_gated_rmsnorm_kernel` | 2.17 | 0.6 | 1020 | 2.1 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_tn_align8::Params)` | 2.15 | 0.6 | 210 | 10.2 |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x6_tn` | 1.95 | 0.5 | 34 | 57.4 |
| `cutlass__qsa_sparse_paged_gqa_splitk_kernel` | 1.95 | 0.5 | 350 | 5.6 |
| `void flash::flash_fwd_splitkv_kernel<>(flash::Flash_fwd_params)` | 1.77 | 0.5 | 175 | 10.1 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | 1.73 | 0.5 | 40 | 43.2 |
| `cutlass__qsa_mqa_paged_uniform_kernel` | 1.15 | 0.3 | 340 | 3.4 |
| `void cublasLt::splitKreduce_kernel<>, __nv_bfloat16 const*, __nv_bfloat16 const*, __nv_bfloat16*, __nv_bflo...` | 1.13 | 0.3 | 441 | 2.6 |
| `cutlass__qsa_merge_splitk_kernel` | 1.08 | 0.3 | 350 | 3.1 |
| `void flashinfer::sampling::RadixTopKKernel_Unified<>(__nv_bfloat16*, int*, __nv_bfloat16*, int const*, int*...` | 1.04 | 0.3 | 70 | 14.9 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x5_tn_align8::Params)` | 1.04 | 0.3 | 82 | 12.7 |
| `ampere_bf16_s16816gemm_bf16_64x128_ldg8_f2f_stages_64x4_tn` | 1.04 | 0.3 | 81 | 12.8 |
| `void at::native::unrolled_elementwise_kernel<>)` | 1.03 | 0.3 | 279 | 3.7 |
| `cutlass__dflash2_grouped_conv_kernel` | 0.91 | 0.2 | 700 | 1.3 |
| `void vllm::rms_norm_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, long, long, long, long, c10::BFloa...` | 0.90 | 0.2 | 457 | 2.0 |
| `Memcpy DtoD (Device -> Device)` | 0.89 | 0.2 | 580 | 1.5 |
| `hostag_kernel(uint4 const*, uint4*, long, char*, long, int, unsigned int*)` | 0.79 | 0.2 | 71 | 11.1 |
| `std::enable_if<>(c10::BFloat16*, long, c10::BFloat16*, c10::BFloat16 const*, float, int, int, long)` | 0.78 | 0.2 | 350 | 2.2 |
| `void cutlass::Kernel2<>(cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_tn_align8::Params)` | 0.78 | 0.2 | 70 | 11.1 |
| `void at::native::index_elementwise_kernel<>)::{lambda(char*, char const*, long)#1} const&, bool)::{lambda(i...` | 0.72 | 0.2 | 247 | 2.9 |
| `void at::native::elementwise_kernel<>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::Tens...` | 0.71 | 0.2 | 246 | 2.9 |
