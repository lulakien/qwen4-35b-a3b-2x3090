GPU events 46055  streams 89  span 336.12 ms  busy(union) 317.57 ms (94.5%)  sum(kernel) 379.33 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| other | 106.40 | 28.1 | 12872 |
| moe_marlin | 69.69 | 18.4 | 2720 |
| gemm | 50.11 | 13.2 | 3848 |
| hostar | 36.17 | 9.5 | 3116 |
| hc | 34.52 | 9.1 | 5555 |
| norm/act | 19.64 | 5.2 | 6054 |
| nccl/allreduce | 18.19 | 4.8 | 148 |
| copy/elementwise | 16.45 | 4.3 | 4552 |
| moe_other | 11.26 | 3.0 | 2754 |
| qsa_attn | 8.06 | 2.1 | 1598 |
| gdn | 3.84 | 1.0 | 1110 |
| indexer_topk | 2.04 | 0.5 | 476 |
| ple_ngram | 1.49 | 0.4 | 338 |
| gpu_memcpy | 0.87 | 0.2 | 837 |
| sampling | 0.61 | 0.2 | 66 |
| gpu_memset | 0.01 | 0.0 | 11 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `void marlin_moe_wna16::Marlin<>(int4 const*, int4 const*, int4*, int4*, int4 const*, int4 const*, float con...` | 69.69 | 18.4 | 2720 | 25.6 |
| `_skinny_kernel` | 67.26 | 17.7 | 8100 | 8.3 |
| `void hostar_kernel<>(__nv_bfloat16 const*, __nv_bfloat16*, long, char*, long, int, unsigned int*)` | 35.32 | 9.3 | 3047 | 11.6 |
| `_hc_mix_kernel` | 28.36 | 7.5 | 2673 | 10.6 |
| `ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_tn` | 20.34 | 5.4 | 114 | 178.4 |
| `_gdn_mtp_update_kernel` | 14.71 | 3.9 | 990 | 14.9 |
| `_w8_kernel` | 14.54 | 3.8 | 443 | 32.8 |
| `void at::native::vectorized_elementwise_kernel<>)` | 11.41 | 3.0 | 3236 | 3.5 |
| `ncclDevKernel_AllGather_RING(ncclDevKernelArgsStorage<>)` | 11.17 | 2.9 | 33 | 338.4 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 10.31 | 2.7 | 1428 | 7.2 |
| `void reduce_1Block_kernel<>)` | 10.20 | 2.7 | 1320 | 7.7 |
| `void dot_kernel<>)` | 8.49 | 2.2 | 1320 | 6.4 |
| `_moefast_kernel` | 8.10 | 2.1 | 1320 | 6.1 |
| `void vllm::act_and_mul_kernel<>(c10::BFloat16*, c10::BFloat16 const*, int, float, float, float)` | 7.10 | 1.9 | 2890 | 2.5 |
| `ncclDevKernel_AllReduce_bf16_RING(ncclDevKernelArgsStorage<>)` | 6.42 | 1.7 | 81 | 79.3 |
| `_hc_combine_norm_kernel` | 5.73 | 1.5 | 2686 | 2.1 |
| `_dequant_kernel` | 4.27 | 1.1 | 352 | 12.1 |
| `_causal_conv1d_update_kernel` | 3.32 | 0.9 | 990 | 3.4 |
| `void vllm::moe::moe_sum_vec_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, int, long, long, int const...` | 3.00 | 0.8 | 1360 | 2.2 |
| `_qsa_prepare_kernel` | 2.16 | 0.6 | 340 | 6.4 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_tn_align8::Params)` | 2.11 | 0.6 | 204 | 10.3 |
| `_gdn_mtp_gated_rmsnorm_kernel` | 2.09 | 0.6 | 990 | 2.1 |
| `_qsa_sparse_paged_gqa_splitk_kernel` | 1.92 | 0.5 | 340 | 5.6 |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x6_tn` | 1.89 | 0.5 | 33 | 57.3 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | 1.72 | 0.5 | 40 | 42.9 |
| `void flash::flash_fwd_splitkv_kernel<>(flash::Flash_fwd_params)` | 1.67 | 0.4 | 170 | 9.8 |
| `void flashinfer::sampling::RadixTopKKernel_Unified<>(__nv_bfloat16*, int*, __nv_bfloat16*, int const*, int*...` | 1.25 | 0.3 | 68 | 18.4 |
| `void cublasLt::splitKreduce_kernel<>, __nv_bfloat16 const*, __nv_bfloat16 const*, __nv_bfloat16*, __nv_bflo...` | 1.14 | 0.3 | 435 | 2.6 |
| `_qsa_mqa_paged_uniform_kernel` | 1.07 | 0.3 | 330 | 3.2 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x5_tn_align8::Params)` | 1.05 | 0.3 | 82 | 12.8 |
| `_qsa_merge_splitk_kernel` | 1.04 | 0.3 | 340 | 3.0 |
| `ampere_bf16_s16816gemm_bf16_64x128_ldg8_f2f_stages_64x4_tn` | 1.03 | 0.3 | 81 | 12.8 |
| `void at::native::unrolled_elementwise_kernel<>)` | 1.00 | 0.3 | 271 | 3.7 |
| `_dflash2_grouped_conv_kernel` | 0.87 | 0.2 | 680 | 1.3 |
| `void vllm::rms_norm_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, long, long, long, long, c10::BFloa...` | 0.86 | 0.2 | 444 | 1.9 |
| `hostag_kernel(uint4 const*, uint4*, long, char*, long, int, unsigned int*)` | 0.84 | 0.2 | 69 | 12.2 |
| `std::enable_if<>(c10::BFloat16*, long, c10::BFloat16*, c10::BFloat16 const*, float, int, int, long)` | 0.76 | 0.2 | 340 | 2.2 |
| `void cutlass::Kernel2<>(cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_tn_align8::Params)` | 0.75 | 0.2 | 70 | 10.8 |
| `_reduce` | 0.70 | 0.2 | 409 | 1.7 |
| `void at::native::elementwise_kernel<>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::Tens...` | 0.69 | 0.2 | 239 | 2.9 |
