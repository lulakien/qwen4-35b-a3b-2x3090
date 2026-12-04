GPU events 25274  streams 5  span 2330.04 ms  busy(union) 2303.04 ms (98.8%)  sum(kernel) 3237.28 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| gpu_memcpy | 1392.73 | 43.0 | 11865 |
| gemm | 566.98 | 17.5 | 2878 |
| moe_marlin | 381.19 | 11.8 | 574 |
| qsa_attn | 319.24 | 9.9 | 140 |
| hc | 218.74 | 6.8 | 1715 |
| copy/elementwise | 89.47 | 2.8 | 2044 |
| other | 56.56 | 1.7 | 2556 |
| gdn | 55.13 | 1.7 | 480 |
| moe_other | 52.57 | 1.6 | 1152 |
| nccl/allreduce | 44.45 | 1.4 | 12 |
| norm/act | 29.32 | 0.9 | 985 |
| indexer_topk | 19.91 | 0.6 | 48 |
| ple_ngram | 6.31 | 0.2 | 28 |
| gpu_memset | 3.51 | 0.1 | 785 |
| sampling | 0.62 | 0.0 | 8 |
| hostar | 0.55 | 0.0 | 4 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `Memcpy DtoH (Device -> Pinned)` | 727.01 | 22.5 | 5828 | 124.7 |
| `Memcpy HtoD (Pinned -> Device)` | 656.67 | 20.3 | 5873 | 111.8 |
| `void marlin_moe_wna16::Marlin<>(int4 const*, int4 const*, int4*, int4*, int4 const*, int4 const*, float con...` | 381.19 | 11.8 | 574 | 664.1 |
| `_qsa_sparse_paged_gqa_splitk_kernel` | 297.00 | 9.2 | 44 | 6749.9 |
| `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_tn` | 194.77 | 6.0 | 1149 | 169.5 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | 152.22 | 4.7 | 131 | 1162.0 |
| `_hc_combine_norm_kernel` | 126.36 | 3.9 | 565 | 223.6 |
| `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_tn` | 106.25 | 3.3 | 474 | 224.1 |
| `_hc_gate_mix_kernel` | 88.40 | 2.7 | 573 | 154.3 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x256_32x3_tn_align8::Params)` | 53.42 | 1.7 | 51 | 1047.4 |
| `void at::native::vectorized_elementwise_kernel<>)` | 46.77 | 1.4 | 1391 | 33.6 |
| `void vllm::moe::moe_sum_vec_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, int, long, long, int const...` | 42.44 | 1.3 | 287 | 147.9 |
| `ncclDevKernel_AllGather_RING(ncclDevKernelArgsStorage<>)` | 38.14 | 1.2 | 8 | 4767.5 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8::Params)` | 24.98 | 0.8 | 130 | 192.1 |
| `chunk_fwd_kernel_o` | 24.09 | 0.7 | 120 | 200.8 |
| `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | 23.69 | 0.7 | 120 | 197.5 |
| `_dequant_kernel` | 22.53 | 0.7 | 2176 | 10.4 |
| `void vllm::persistent::persistent_topk_kernel<>)` | 19.79 | 0.6 | 44 | 449.8 |
| `recompute_w_u_fwd_kernel` | 16.95 | 0.5 | 120 | 141.2 |
| `void vllm::act_and_mul_kernel<>(c10::BFloat16*, c10::BFloat16 const*, int, float, float, float)` | 16.56 | 0.5 | 574 | 28.8 |
| `merge_16x16_to_64x64_inverse_kernel` | 16.01 | 0.5 | 120 | 133.4 |
| `void gdn_conv::gdn_prefill_conv_kernel<>(gdn_conv::Ptrs)` | 15.51 | 0.5 | 120 | 129.2 |
| `_qsa_mqa_paged_prefill_kernel` | 15.41 | 0.5 | 44 | 350.2 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<>, int, unsigned int)` | 12.88 | 0.4 | 136 | 94.7 |
| `ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_32x5_tn` | 12.38 | 0.4 | 246 | 50.3 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 11.78 | 0.4 | 295 | 39.9 |
| `layer_norm_fwd_kernel` | 10.85 | 0.3 | 120 | 90.4 |
| `Memcpy DtoD (Device -> Device)` | 9.05 | 0.3 | 164 | 55.2 |
| `_qsa_prepare_kernel` | 6.82 | 0.2 | 44 | 155.0 |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x5_tn` | 6.67 | 0.2 | 246 | 27.1 |
| `chunk_scaled_dot_kkt_fwd_kernel` | 6.67 | 0.2 | 120 | 55.6 |
| `ncclDevKernel_AllReduce_u8_RING(ncclDevKernelArgsStorage<>)` | 6.31 | 0.2 | 4 | 1577.0 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x6_tn_align8::Params)` | 4.98 | 0.2 | 82 | 60.8 |
| `ampere_bf16_s16816gemm_bf16_64x128_ldg8_f2f_stages_32x6_tn` | 4.13 | 0.1 | 90 | 45.9 |
| `Memset (Device)` | 3.51 | 0.1 | 785 | 4.5 |
| `void vllm::moe::moe_align_block_size_kernel<>(int const*, int*, int*, int*, int*, int, int, int, int, unsig...` | 3.43 | 0.1 | 287 | 12.0 |
| `void vllm::moe::topkGating<>(__nv_bfloat16 const*, bool const*, float*, int, int*, int*, int, int, int, boo...` | 3.37 | 0.1 | 287 | 11.8 |
| `void vllm::moe::count_and_sort_expert_tokens_kernel<>(int const*, int*, int*, int*, unsigned long, int, int...` | 3.33 | 0.1 | 287 | 11.6 |
| `_hc_silu_kernel` | 2.92 | 0.1 | 573 | 5.1 |
| `_ple_gate_kernel` | 2.35 | 0.1 | 4 | 588.3 |
