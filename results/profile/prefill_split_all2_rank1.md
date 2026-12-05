GPU events 26482  streams 5  span 2107.29 ms  busy(union) 2091.65 ms (99.3%)  sum(kernel) 3365.11 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| gpu_memcpy | 1370.49 | 40.7 | 11775 |
| gemm | 641.94 | 19.1 | 3211 |
| moe_marlin | 420.25 | 12.5 | 574 |
| qsa_attn | 365.80 | 10.9 | 173 |
| hc | 220.61 | 6.6 | 1715 |
| copy/elementwise | 84.61 | 2.5 | 2312 |
| other | 81.92 | 2.4 | 3356 |
| gdn | 59.67 | 1.8 | 840 |
| moe_other | 46.25 | 1.4 | 578 |
| norm/act | 29.62 | 0.9 | 1075 |
| indexer_topk | 22.49 | 0.7 | 48 |
| ple_ngram | 9.41 | 0.3 | 28 |
| nccl/allreduce | 6.35 | 0.2 | 4 |
| gpu_memset | 4.35 | 0.1 | 781 |
| hostar | 0.68 | 0.0 | 4 |
| sampling | 0.67 | 0.0 | 8 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `Memcpy DtoH (Device -> Pinned)` | 734.04 | 21.8 | 5828 | 126.0 |
| `Memcpy HtoD (Pinned -> Device)` | 634.10 | 18.8 | 5873 | 108.0 |
| `void marlin_moe_wna16::Marlin<>(int4 const*, int4 const*, int4*, int4*, int4 const*, int4 const*, float con...` | 420.25 | 12.5 | 574 | 732.1 |
| `_qsa_sparse_paged_gqa_splitk_kernel` | 341.55 | 10.1 | 77 | 4435.8 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8::Params)` | 319.37 | 9.5 | 616 | 518.5 |
| `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_tn` | 139.68 | 4.2 | 720 | 194.0 |
| `ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_tn` | 129.77 | 3.9 | 902 | 143.9 |
| `_hc_combine_norm_kernel` | 127.40 | 3.8 | 565 | 225.5 |
| `_hc_gate_mix_kernel` | 89.04 | 2.6 | 573 | 155.4 |
| `void at::native::vectorized_elementwise_kernel<>)` | 48.39 | 1.4 | 1661 | 29.1 |
| `void vllm::moe::moe_sum_vec_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, int, long, long, int const...` | 42.53 | 1.3 | 287 | 148.2 |
| `_dequant_kernel` | 30.32 | 0.9 | 2509 | 12.1 |
| `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` | 26.99 | 0.8 | 210 | 128.5 |
| `chunk_fwd_kernel_o` | 25.43 | 0.8 | 210 | 121.1 |
| `void vllm::persistent::persistent_topk_kernel<>)` | 22.36 | 0.7 | 44 | 508.2 |
| `merge_16x16_to_64x64_inverse_kernel` | 18.33 | 0.5 | 210 | 87.3 |
| `_qsa_mqa_paged_prefill_kernel` | 17.31 | 0.5 | 44 | 393.5 |
| `void vllm::act_and_mul_kernel<>(c10::BFloat16*, c10::BFloat16 const*, int, float, float, float)` | 16.75 | 0.5 | 574 | 29.2 |
| `void gdn_conv::gdn_prefill_conv_kernel<>(gdn_conv::Ptrs)` | 16.15 | 0.5 | 210 | 76.9 |
| `_det_align_kernel` | 16.10 | 0.5 | 287 | 56.1 |
| `recompute_w_u_fwd_kernel` | 16.04 | 0.5 | 210 | 76.4 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 12.28 | 0.4 | 295 | 41.6 |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x5_tn` | 11.64 | 0.3 | 426 | 27.3 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | 11.15 | 0.3 | 45 | 247.8 |
| `layer_norm_fwd_kernel` | 10.88 | 0.3 | 210 | 51.8 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x256_32x3_tn_align8::Params)` | 10.86 | 0.3 | 18 | 603.2 |
| `ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_32x5_tn` | 6.92 | 0.2 | 123 | 56.3 |
| `_qsa_prepare_kernel` | 6.92 | 0.2 | 44 | 157.2 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<>, int, unsigned int)` | 6.64 | 0.2 | 52 | 127.8 |
| `ncclDevKernel_AllReduce_u8_RING(ncclDevKernelArgsStorage<>)` | 6.35 | 0.2 | 4 | 1587.5 |
| `chunk_scaled_dot_kkt_fwd_kernel` | 6.30 | 0.2 | 210 | 30.0 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x6_tn_align8::Params)` | 5.21 | 0.2 | 82 | 63.5 |
| `_lookup_ple_embedding_from_pinned_kernel` | 4.97 | 0.1 | 4 | 1243.2 |
| `Memset (Device)` | 4.35 | 0.1 | 781 | 5.6 |
| `void vllm::moe::topkGating<>(__nv_bfloat16 const*, bool const*, float*, int, int*, int*, int, int, int, boo...` | 3.71 | 0.1 | 287 | 12.9 |
| `_hc_silu_kernel` | 3.11 | 0.1 | 573 | 5.4 |
| `_ple_gate_kernel` | 2.38 | 0.1 | 4 | 594.2 |
| `Memcpy DtoD (Device -> Device)` | 2.36 | 0.1 | 74 | 31.9 |
| `void gemv2T_kernel_val<>, float, float)` | 2.34 | 0.1 | 4 | 584.8 |
| `_ple_conv_kernel` | 1.99 | 0.1 | 4 | 497.4 |
