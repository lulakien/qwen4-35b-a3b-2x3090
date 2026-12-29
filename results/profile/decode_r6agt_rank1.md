GPU events 45165  streams 91  span 352.93 ms  busy(union) 306.34 ms (86.8%)  sum(kernel) 370.49 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| other | 112.11 | 30.3 | 14192 |
| moe_marlin | 70.44 | 19.0 | 2720 |
| hostar | 34.93 | 9.4 | 3116 |
| gemm | 31.61 | 8.5 | 1208 |
| hc | 30.03 | 8.1 | 5555 |
| norm/act | 22.10 | 6.0 | 6054 |
| copy/elementwise | 19.90 | 5.4 | 4586 |
| gpu_memcpy | 12.29 | 3.3 | 1266 |
| moe_other | 11.56 | 3.1 | 2754 |
| nccl/allreduce | 9.39 | 2.5 | 115 |
| qsa_attn | 8.28 | 2.2 | 1598 |
| gdn | 3.98 | 1.1 | 1110 |
| indexer_topk | 1.83 | 0.5 | 476 |
| ple_ngram | 1.41 | 0.4 | 338 |
| sampling | 0.61 | 0.2 | 66 |
| gpu_memset | 0.01 | 0.0 | 11 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `_skinny_kernel` | 78.65 | 21.2 | 9420 | 8.3 |
| `void marlin_moe_wna16::Marlin<>(int4 const*, int4 const*, int4*, int4*, int4 const*, int4 const*, float con...` | 70.44 | 19.0 | 2720 | 25.9 |
| `void hostar_kernel<>(__nv_bfloat16 const*, __nv_bfloat16*, long, char*, long, int, unsigned int*, int, char...` | 34.25 | 9.2 | 3047 | 11.2 |
| `_hc_mix_kernel` | 23.76 | 6.4 | 2673 | 8.9 |
| `ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_tn` | 20.44 | 5.5 | 114 | 179.3 |
| `_gdn_mtp_update_kernel` | 14.85 | 4.0 | 990 | 15.0 |
| `void at::native::vectorized_elementwise_kernel<>)` | 13.74 | 3.7 | 3236 | 4.2 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 13.52 | 3.7 | 1428 | 9.5 |
| `_w8_kernel` | 8.53 | 2.3 | 443 | 19.3 |
| `_moefast_kernel` | 8.35 | 2.3 | 1320 | 6.3 |
| `ncclDevKernel_AllReduce_bf16_RING(ncclDevKernelArgsStorage<>)` | 8.33 | 2.2 | 81 | 102.9 |
| `void vllm::act_and_mul_kernel<>(c10::BFloat16*, c10::BFloat16 const*, int, float, float, float)` | 7.22 | 1.9 | 2890 | 2.5 |
| `Memcpy DtoH (Device -> Pinned)` | 5.99 | 1.6 | 332 | 18.0 |
| `_hc_combine_norm_kernel` | 5.83 | 1.6 | 2686 | 2.2 |
| `Memcpy HtoD (Pinned -> Device)` | 5.43 | 1.5 | 370 | 14.7 |
| `_dequant_kernel` | 4.29 | 1.2 | 352 | 12.2 |
| `_causal_conv1d_update_kernel` | 3.45 | 0.9 | 990 | 3.5 |
| `void vllm::moe::moe_sum_vec_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, int, long, long, int const...` | 3.04 | 0.8 | 1360 | 2.2 |
| `_qsa_prepare_kernel` | 2.20 | 0.6 | 340 | 6.5 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_tn_align8::Params)` | 2.13 | 0.6 | 204 | 10.4 |
| `_gdn_mtp_gated_rmsnorm_kernel` | 2.10 | 0.6 | 990 | 2.1 |
| `_qsa_sparse_paged_gqa_splitk_kernel` | 1.98 | 0.5 | 340 | 5.8 |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x6_tn` | 1.90 | 0.5 | 33 | 57.5 |
| `void flash::flash_fwd_splitkv_kernel<>(flash::Flash_fwd_params)` | 1.74 | 0.5 | 170 | 10.3 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | 1.72 | 0.5 | 40 | 43.1 |
| `void cublasLt::splitKreduce_kernel<>, __nv_bfloat16 const*, __nv_bfloat16 const*, __nv_bfloat16*, __nv_bflo...` | 1.15 | 0.3 | 435 | 2.6 |
| `_qsa_mqa_paged_uniform_kernel` | 1.10 | 0.3 | 330 | 3.3 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x5_tn_align8::Params)` | 1.07 | 0.3 | 82 | 13.1 |
| `ampere_bf16_s16816gemm_bf16_64x128_ldg8_f2f_stages_64x4_tn` | 1.07 | 0.3 | 81 | 13.2 |
| `_qsa_merge_splitk_kernel` | 1.06 | 0.3 | 340 | 3.1 |
| `ncclDevKernel_AllReduce_u8_RING(ncclDevKernelArgsStorage<>)` | 1.05 | 0.3 | 34 | 31.0 |
| `void at::native::unrolled_elementwise_kernel<>)` | 1.02 | 0.3 | 271 | 3.8 |
| `void flashinfer::sampling::RadixTopKKernel_Unified<>(__nv_bfloat16*, int*, __nv_bfloat16*, int const*, int*...` | 1.02 | 0.3 | 68 | 15.0 |
| `_dflash2_grouped_conv_kernel` | 0.90 | 0.2 | 680 | 1.3 |
| `void vllm::rms_norm_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, long, long, long, long, c10::BFloa...` | 0.88 | 0.2 | 444 | 2.0 |
| `Memcpy DtoD (Device -> Device)` | 0.88 | 0.2 | 564 | 1.6 |
| `std::enable_if<>(c10::BFloat16*, long, c10::BFloat16*, c10::BFloat16 const*, float, int, int, long)` | 0.78 | 0.2 | 340 | 2.3 |
| `void cutlass::Kernel2<>(cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_tn_align8::Params)` | 0.77 | 0.2 | 70 | 11.1 |
| `void at::native::index_elementwise_kernel<>)::{lambda(char*, char const*, long)#1} const&, bool)::{lambda(i...` | 0.74 | 0.2 | 240 | 3.1 |
| `_reduce` | 0.72 | 0.2 | 409 | 1.8 |
