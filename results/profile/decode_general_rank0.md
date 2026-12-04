GPU events 203578  streams 11  span 1106.71 ms  busy(union) 1048.20 ms (94.7%)  sum(kernel) 1300.98 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| other | 539.44 | 41.5 | 54093 |
| copy/elementwise | 183.88 | 14.1 | 37745 |
| moe_marlin | 147.27 | 11.3 | 9574 |
| hostar | 108.49 | 8.3 | 10512 |
| gemm | 104.38 | 8.0 | 11731 |
| moe_other | 60.85 | 4.7 | 19262 |
| hc | 46.25 | 3.6 | 29631 |
| norm/act | 41.90 | 3.2 | 14618 |
| qsa_attn | 22.80 | 1.8 | 5809 |
| nccl/allreduce | 19.75 | 1.5 | 228 |
| gdn | 8.85 | 0.7 | 3510 |
| gpu_memcpy | 8.37 | 0.6 | 3782 |
| ple_ngram | 4.52 | 0.3 | 1138 |
| indexer_topk | 2.16 | 0.2 | 1254 |
| sampling | 2.06 | 0.2 | 680 |
| gpu_memset | 0.01 | 0.0 | 11 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `_skinny_kernel` | 428.02 | 32.9 | 46556 | 9.2 |
| `void marlin_moe_wna16::Marlin<>(int4 const*, int4 const*, int4*, int4*, int4 const*, int4 const*, float con...` | 147.27 | 11.3 | 9574 | 15.4 |
| `_reduce_kernel` | 117.62 | 9.0 | 22487 | 5.2 |
| `void hostar_kernel<>(__nv_bfloat16 const*, __nv_bfloat16*, long, char*, long, int, unsigned int*)` | 92.76 | 7.1 | 9831 | 9.4 |
| `ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_tn` | 67.77 | 5.2 | 380 | 178.3 |
| `_w8_kernel` | 66.39 | 5.1 | 227 | 292.5 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 47.50 | 3.7 | 5015 | 9.5 |
| `void (anonymous namespace)::gdn_decode_post_conv_mtp_kernel<>(__nv_bfloat16 const*, __nv_bfloat16 const*, _...` | 37.26 | 2.9 | 3390 | 11.0 |
| `void at::native::vectorized_elementwise_kernel<>)` | 27.79 | 2.1 | 11066 | 2.5 |
| `void vllm::moe::moe_align_block_size_kernel<>(int const*, int*, int*, int*, int*, int, int, int, int, unsig...` | 24.29 | 1.9 | 4787 | 5.1 |
| `void vllm::act_and_mul_kernel<>(c10::BFloat16*, c10::BFloat16 const*, int, float, float, float)` | 22.09 | 1.7 | 9574 | 2.3 |
| `_hc_combine_norm_kernel` | 20.06 | 1.5 | 9687 | 2.1 |
| `ncclDevKernel_AllGather_RING(ncclDevKernelArgsStorage<>)` | 17.31 | 1.3 | 114 | 151.8 |
| `void vllm::moe::topkGating<>(__nv_bfloat16 const*, bool const*, float*, int, int*, int*, int, int, int, boo...` | 16.84 | 1.3 | 4787 | 3.5 |
| `hostag_kernel(uint4 const*, uint4*, long, char*, long, int, unsigned int*)` | 15.73 | 1.2 | 681 | 23.1 |
| `_hc_gate_mix_kernel` | 15.07 | 1.2 | 9915 | 1.5 |
| `_hc_silu_kernel` | 10.94 | 0.8 | 9915 | 1.1 |
| `void reduce_1Block_kernel<>)` | 10.77 | 0.8 | 4787 | 2.2 |
| `void vllm::moe::count_and_sort_expert_tokens_kernel<>(int const*, int*, int*, int*, unsigned long, int, int...` | 10.04 | 0.8 | 4787 | 2.1 |
| `void vllm::moe::moe_sum_vec_kernel<>(c10::BFloat16*, c10::BFloat16 const*, long, int, long, long, int const...` | 9.52 | 0.7 | 4787 | 2.0 |
| `void dot_kernel<>)` | 9.06 | 0.7 | 4787 | 1.9 |
| `_causal_conv1d_update_kernel` | 8.33 | 0.6 | 3390 | 2.5 |
| `_qsa_sparse_paged_gqa_splitk_kernel` | 7.91 | 0.6 | 1367 | 5.8 |
| `void cutlass::Kernel2<>(cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x1_tn_align8::Params)` | 6.14 | 0.5 | 113 | 54.3 |
| `_qsa_prepare_kernel` | 5.70 | 0.4 | 1367 | 4.2 |
| `_qsa_merge_splitk_kernel` | 4.76 | 0.4 | 1367 | 3.5 |
| `_qsa_mqa_paged_uniform_kernel` | 3.61 | 0.3 | 1243 | 2.9 |
| `void at::native::index_elementwise_kernel<>)::{lambda(char*, char const*, long)#1} const&, bool)::{lambda(i...` | 3.25 | 0.2 | 1028 | 3.2 |
| `Memcpy HtoD (Pinned -> Device)` | 2.95 | 0.2 | 968 | 3.0 |
| `Memcpy DtoH (Device -> Pinned)` | 2.74 | 0.2 | 622 | 4.4 |
| `Memcpy DtoD (Device -> Device)` | 2.68 | 0.2 | 2192 | 1.2 |
| `ncclDevKernel_AllReduce_u8_RING(ncclDevKernelArgsStorage<>)` | 2.44 | 0.2 | 114 | 21.4 |
| `void vllm::persistent::persistent_topk_kernel<>)` | 2.16 | 0.2 | 1254 | 1.7 |
| `std::enable_if<>)` | 2.13 | 0.2 | 339 | 6.3 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_tn` | 1.59 | 0.1 | 41 | 38.7 |
| `void at::native::unrolled_elementwise_kernel<>)` | 1.58 | 0.1 | 569 | 2.8 |
| `void at::native::elementwise_kernel<>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::Tens...` | 1.53 | 0.1 | 682 | 2.2 |
| `memset32` | 1.38 | 0.1 | 1243 | 1.1 |
| `void cublasLt::splitKreduce_kernel<>, __nv_bfloat16 const*, __nv_bfloat16 const*, __nv_bfloat16*, __nv_bflo...` | 1.26 | 0.1 | 618 | 2.0 |
| `void cutlass::Kernel2<>(cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x5_tn_align8::Params)` | 1.22 | 0.1 | 86 | 14.2 |
