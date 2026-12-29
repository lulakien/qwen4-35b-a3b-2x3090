GPU events 45165  streams 91  span 352.91 ms  busy(union) 305.16 ms (86.5%)  sum(kernel) 368.13 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| other | 110.69 | 30.1 | 14192 |
| moe_marlin | 69.92 | 19.0 | 2720 |
| hostar | 39.32 | 10.7 | 3116 |
| gemm | 31.43 | 8.5 | 1208 |
| hc | 28.98 | 7.9 | 5555 |
| norm/act | 21.30 | 5.8 | 6054 |
| copy/elementwise | 19.04 | 5.2 | 4586 |
| gpu_memcpy | 12.18 | 3.3 | 1266 |
| moe_other | 11.14 | 3.0 | 2754 |
| nccl/allreduce | 8.37 | 2.3 | 115 |
| qsa_attn | 8.08 | 2.2 | 1598 |
| gdn | 3.87 | 1.1 | 1110 |
| indexer_topk | 1.79 | 0.5 | 476 |
| ple_ngram | 1.40 | 0.4 | 338 |
| sampling | 0.59 | 0.2 | 66 |
| gpu_memset | 0.01 | 0.0 | 11 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `_skinny_kernel` | 78.23 | 21.2 | 9420 | 8.3 |
| `void marlin_moe_wna16::Marlin<>(int4 const*, int4 const*, int4*, int4*, int4 const*, int4 const*, float con...` | 69.92 | 19.0 | 2720 | 25.7 |
| `void hostar_kernel<>(__nv_bfloat16 const*, __nv_bfloat16*, long, char*, long, int, unsigned int*, int, char...` | 38.59 | 10.5 | 3047 | 12.7 |
| `_hc_mix_kernel` | 22.87 | 6.2 | 2673 | 8.6 |
| `ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_tn` | 20.36 | 5.5 | 114 | 178.6 |
| `_gdn_mtp_update_kernel` | 14.15 | 3.8 | 990 | 14.3 |
| `void at::native::vectorized_elementwise_kernel<>)` | 13.17 | 3.6 | 3236 | 4.1 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 12.88 | 3.5 | 1428 | 9.0 |
| `_w8_kernel` | 8.46 | 2.3 | 443 | 19.1 |
| `_moefast_kernel` | 8.03 | 2.2 | 1320 | 6.1 |
| `ncclDevKernel_AllReduce_bf16_RING(ncclDevKernelArgsStorage<>)` | 7.33 | 2.0 | 81 | 90.5 |
| `void vllm::act_and_mul_kernel<>(c10::BFloat16*, c10::BFloat16 const*, int, float, float, float)` | 6.99 | 1.9 | 2890 | 2.4 |
| `Memcpy DtoH (Device -> Pinned)` | 5.92 | 1.6 | 332 | 17.8 |
| `_hc_combine_norm_kernel` | 5.68 | 1.5 | 2686 | 2.1 |
| `Memcpy HtoD (Pinned -> Device)` | 5.42 | 1.5 | 370 | 14.6 |
| `_dequant_kernel` | 4.26 | 1.2 | 352 | 12.1 |
| `_causal_conv1d_update_kernel` | 3.35 | 0.9 | 990 | 3.4 |
| `void vllm::moe::moe_sum_vec_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, int, long, long, int const...` | 2.96 | 0.8 | 1360 | 2.2 |
| `_qsa_prepare_kernel` | 2.20 | 0.6 | 340 | 6.5 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_tn_align8::Params)` | 2.09 | 0.6 | 204 | 10.2 |
| `_gdn_mtp_gated_rmsnorm_kernel` | 2.08 | 0.6 | 990 | 2.1 |
| `_qsa_sparse_paged_gqa_splitk_kernel` | 1.90 | 0.5 | 340 | 5.6 |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x6_tn` | 1.89 | 0.5 | 33 | 57.2 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | 1.72 | 0.5 | 40 | 43.0 |
| `void flash::flash_fwd_splitkv_kernel<>(flash::Flash_fwd_params)` | 1.69 | 0.5 | 170 | 9.9 |
| `void cublasLt::splitKreduce_kernel<>, __nv_bfloat16 const*, __nv_bfloat16 const*, __nv_bfloat16*, __nv_bflo...` | 1.12 | 0.3 | 435 | 2.6 |
| `_qsa_mqa_paged_uniform_kernel` | 1.07 | 0.3 | 330 | 3.3 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x5_tn_align8::Params)` | 1.04 | 0.3 | 82 | 12.7 |
| `ampere_bf16_s16816gemm_bf16_64x128_ldg8_f2f_stages_64x4_tn` | 1.04 | 0.3 | 81 | 12.8 |
| `ncclDevKernel_AllReduce_u8_RING(ncclDevKernelArgsStorage<>)` | 1.04 | 0.3 | 34 | 30.5 |
| `_qsa_merge_splitk_kernel` | 1.03 | 0.3 | 340 | 3.0 |
| `void flashinfer::sampling::RadixTopKKernel_Unified<>(__nv_bfloat16*, int*, __nv_bfloat16*, int const*, int*...` | 1.00 | 0.3 | 68 | 14.6 |
| `void at::native::unrolled_elementwise_kernel<>)` | 0.99 | 0.3 | 271 | 3.6 |
| `void vllm::rms_norm_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, long, long, long, long, c10::BFloa...` | 0.86 | 0.2 | 444 | 1.9 |
| `_dflash2_grouped_conv_kernel` | 0.85 | 0.2 | 680 | 1.3 |
| `Memcpy DtoD (Device -> Device)` | 0.85 | 0.2 | 564 | 1.5 |
| `void cutlass::Kernel2<>(cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_tn_align8::Params)` | 0.76 | 0.2 | 70 | 10.9 |
| `std::enable_if<>(c10::BFloat16*, long, c10::BFloat16*, c10::BFloat16 const*, float, int, int, long)` | 0.76 | 0.2 | 340 | 2.2 |
| `hostag_kernel(uint4 const*, uint4*, long, char*, long, int, unsigned int*)` | 0.73 | 0.2 | 69 | 10.6 |
| `void at::native::index_elementwise_kernel<>)::{lambda(char*, char const*, long)#1} const&, bool)::{lambda(i...` | 0.70 | 0.2 | 240 | 2.9 |
