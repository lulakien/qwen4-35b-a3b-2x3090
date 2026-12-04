GPU events 233080  streams 9  span 1478.19 ms  busy(union) 1313.30 ms (88.8%)  sum(kernel) 1621.13 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| gemm | 970.81 | 59.9 | 91191 |
| nccl/allreduce | 221.27 | 13.6 | 12282 |
| moe_marlin | 148.20 | 9.1 | 11316 |
| moe_other | 64.21 | 4.0 | 22770 |
| hc | 54.19 | 3.3 | 34638 |
| other | 43.72 | 2.7 | 8298 |
| copy/elementwise | 35.82 | 2.2 | 17518 |
| norm/act | 35.54 | 2.2 | 17142 |
| qsa_attn | 22.73 | 1.4 | 6348 |
| gdn | 10.76 | 0.7 | 4230 |
| ple_ngram | 4.92 | 0.3 | 1378 |
| gpu_memcpy | 4.47 | 0.3 | 3890 |
| indexer_topk | 2.62 | 0.2 | 1518 |
| sampling | 1.87 | 0.1 | 550 |
| gpu_memset | 0.01 | 0.0 | 11 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `void cutlass::Kernel2<>(cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8::Params)` | 265.42 | 16.4 | 8220 | 32.3 |
| `ncclDevKernel_AllReduce_bf16_RING(ncclDevKernelArgsStorage<>)` | 190.89 | 11.8 | 11592 | 16.5 |
| `ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_tn` | 178.31 | 11.0 | 11686 | 15.3 |
| `void marlin_moe_wna16::Marlin<>(int4 const*, int4 const*, int4*, int4*, int4 const*, int4 const*, float con...` | 148.20 | 9.1 | 11316 | 13.1 |
| `void cutlass::Kernel2<>(cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x1_tn_align8::Params)` | 97.06 | 6.0 | 11645 | 8.3 |
| `void cutlass::Kernel2<>(cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_tn_align8::Params)` | 95.29 | 5.9 | 5688 | 16.8 |
| `void gemv2T_kernel_val<>, float, float)` | 80.32 | 5.0 | 139 | 577.9 |
| `void cublasLt::splitKreduce_kernel<>, __nv_bfloat16 const*, __nv_bfloat16 const*, __nv_bfloat16*, __nv_bflo...` | 52.13 | 3.2 | 23295 | 2.2 |
| `void dot_kernel<>)` | 50.26 | 3.1 | 5658 | 8.9 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_tn_align8::Params)` | 43.92 | 2.7 | 5891 | 7.5 |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x6_tn` | 43.41 | 2.7 | 1507 | 28.8 |
| `void (anonymous namespace)::gdn_decode_post_conv_mtp_kernel<>(__nv_bfloat16 const*, __nv_bfloat16 const*, _...` | 36.38 | 2.2 | 4110 | 8.9 |
| `ncclDevKernel_AllGather_RING(ncclDevKernelArgsStorage<>)` | 28.92 | 1.8 | 552 | 52.4 |
| `void cutlass::Kernel2<>(cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_64x1_tn_align8::Params)` | 26.63 | 1.6 | 5617 | 4.7 |
| `void vllm::act_and_mul_kernel<>(c10::BFloat16*, c10::BFloat16 const*, int, float, float, float)` | 25.74 | 1.6 | 11316 | 2.3 |
| `void vllm::moe::moe_align_block_size_kernel<>(int const*, int*, int*, int*, int*, int, int, int, int, unsig...` | 25.17 | 1.6 | 5658 | 4.4 |
| `_hc_combine_norm_kernel` | 23.41 | 1.4 | 11316 | 2.1 |
| `void cutlass::Kernel2<>(cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_64x1_tn_align8::Params)` | 20.14 | 1.2 | 5617 | 3.6 |
| `void at::native::vectorized_elementwise_kernel<>)` | 18.10 | 1.1 | 12875 | 1.4 |
| `_hc_gate_mix_kernel` | 17.79 | 1.1 | 11592 | 1.5 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 16.67 | 1.0 | 5934 | 2.8 |
| `void vllm::moe::topkGating<>(__nv_bfloat16 const*, bool const*, float*, int, int*, int*, int, int, int, boo...` | 15.79 | 1.0 | 5658 | 2.8 |
| `_hc_silu_kernel` | 12.78 | 0.8 | 11592 | 1.1 |
| `void reduce_1Block_kernel<>)` | 12.61 | 0.8 | 5658 | 2.2 |
| `void vllm::moe::count_and_sort_expert_tokens_kernel<>(int const*, int*, int*, int*, unsigned long, int, int...` | 12.11 | 0.7 | 5658 | 2.1 |
| `void vllm::moe::moe_sum_vec_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, int, long, long, int const...` | 10.95 | 0.7 | 5658 | 1.9 |
| `_causal_conv1d_update_kernel` | 10.23 | 0.6 | 4110 | 2.5 |
| `_qsa_sparse_paged_gqa_splitk_kernel` | 7.53 | 0.5 | 1518 | 5.0 |
| `_qsa_prepare_kernel` | 5.52 | 0.3 | 1518 | 3.6 |
| `_qsa_merge_splitk_kernel` | 5.13 | 0.3 | 1518 | 3.4 |
| `_qsa_mqa_paged_uniform_kernel` | 4.02 | 0.2 | 1507 | 2.7 |
| `void at::native::index_elementwise_kernel<>)::{lambda(char*, char const*, long)#1} const&, bool)::{lambda(i...` | 3.90 | 0.2 | 1244 | 3.1 |
| `Memcpy DtoD (Device -> Device)` | 2.89 | 0.2 | 2372 | 1.2 |
| `void vllm::persistent::persistent_topk_kernel<>)` | 2.62 | 0.2 | 1518 | 1.7 |
| `void at::native::unrolled_elementwise_kernel<>)` | 1.66 | 0.1 | 689 | 2.4 |
| `memset32` | 1.62 | 0.1 | 1507 | 1.1 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | 1.59 | 0.1 | 41 | 38.8 |
| `ncclDevKernel_AllReduce_u8_RING(ncclDevKernelArgsStorage<>)` | 1.46 | 0.1 | 138 | 10.6 |
| `void at::native::elementwise_kernel<>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::Tens...` | 1.44 | 0.1 | 689 | 2.1 |
| `_resample_kernel` | 1.31 | 0.1 | 137 | 9.6 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x5_tn_align8::Params)` | 1.22 | 0.1 | 86 | 14.1 |
| `memcpy32_post` | 1.21 | 0.1 | 1096 | 1.1 |
| `ampere_bf16_s16816gemm_bf16_64x128_ldg8_f2f_stages_64x4_tn` | 1.09 | 0.1 | 84 | 13.0 |
| `Memcpy HtoD (Pinned -> Device)` | 0.89 | 0.1 | 968 | 0.9 |
| `_compute_local_logits_stats_kernel` | 0.88 | 0.1 | 137 | 6.4 |
