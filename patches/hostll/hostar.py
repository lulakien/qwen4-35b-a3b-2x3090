"""TP2 all-reduce / all-gather through mapped pinned host memory, for GPUs without P2P (RTX 3090 GeForce).

Each rank's kernel: every CTA copies its chunk of the input into this rank's host slot, fences
(__threadfence_system), publishes a per-CTA sequence number in host memory, spins until the peer's CTA
has published the same sequence number, then reads the peer chunk and writes in + peer (fp32 add,
rounded once; a+b == b+a, so both ranks get bit-identical results). The sequence counters live in
device memory and are bumped by the kernel itself, so the op is CUDA-graph safe.
The host buffer is a /dev/shm file mmapped by both processes and cudaHostRegister'ed (mapped).

Ported unchanged from the Inkling 2 Mini recipe for the vLLM 0.1.dev26393 image; only difference:
the elementwise add also accepts float32 (two ranks apply a single fp32 add either way, so it is
still bit-identical to NCCL's two-rank all-reduce).
"""
import ctypes
import mmap
import os

import torch
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <type_traits>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>

// host layout: [flags: 2 ranks x MAXB CTAs x 32 uint32 (128 B each)] [slot(rank, parity): 4 x cap bytes]
// Slots are double-buffered by sequence parity: when a rank starts call k+1 the peer may still be
// reading this rank's slot for call k (it has published call k, so it has finished call k-1).
constexpr int MAXB = 256;

__device__ __forceinline__ unsigned ld_volatile(const unsigned* p) {
  unsigned v; asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}
__device__ __forceinline__ float to_f(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float to_f(__half x) { return __half2float(x); }
__device__ __forceinline__ float to_f(float x) { return x; }
template <typename T> __device__ __forceinline__ T from_f(float x);
template <> __device__ __forceinline__ __nv_bfloat16 from_f(float x) { return __float2bfloat16_rn(x); }
template <> __device__ __forceinline__ __half from_f(float x) { return __float2half_rn(x); }
template <> __device__ __forceinline__ float from_f(float x) { return x; }

// [hostpf] L2 prefetch role: CTAs past the all-reduce's own blocks issue one prefetch.global.L2 per 128-byte line
// of up to two weight ranges (the next HyperConnection mix's int8 weights), so they load while the all-reduce waits
// on PCIe. Fire-and-forget: no data is read into registers and nothing waits on them; a wrong hint only costs time.
__device__ __forceinline__ void l2_prefetch_role(int pb, int npb, const char* p0, int64_t n0, const char* p1,
                                                 int64_t n1) {
#ifdef HOSTPF_DELAY_NS
  __nanosleep(HOSTPF_DELAY_NS);  // let the all-reduce's own stores and loads go first
#endif
  const int64_t stride = (int64_t)npb * blockDim.x * 128;
  for (int64_t off = ((int64_t)pb * blockDim.x + threadIdx.x) * 128; off < n0; off += stride)
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p0 + off));
  for (int64_t off = ((int64_t)pb * blockDim.x + threadIdx.x) * 128; off < n1; off += stride)
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p1 + off));
}

template <typename T>
__global__ void hostar_kernel(const T* inp, T* outp, int64_t n, char* host,
                              int64_t cap, int rank, unsigned* seq, int nb, const char* pf0, int64_t pfn0,
                              const char* pf1, int64_t pfn1) {
  const int b = blockIdx.x;
  if (b >= nb) { l2_prefetch_role(b - nb, gridDim.x - nb, pf0, pfn0, pf1, pfn1); return; }
  unsigned* flags = reinterpret_cast<unsigned*>(host);
  const int64_t nvec = n * sizeof(T) / 16;          // n * sizeof(T) is a multiple of 16 (checked on host)
  const int64_t per = (nvec + nb - 1) / nb;
  const int64_t lo = b * per, hi = min(nvec, lo + per);
  const uint4* d = reinterpret_cast<const uint4*>(inp);
  uint4* o = reinterpret_cast<uint4*>(outp);
  __shared__ unsigned s;
  if (threadIdx.x == 0) { s = seq[b] + 1; seq[b] = s; }
  __syncthreads();
  const unsigned my = s;
  uint4* mine = reinterpret_cast<uint4*>(host + 2 * MAXB * 128 + (rank * 2 + (my & 1)) * cap);
  const uint4* peer = reinterpret_cast<const uint4*>(host + 2 * MAXB * 128 + ((1 - rank) * 2 + (my & 1)) * cap);
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) mine[i] = d[i];
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    volatile unsigned* f = flags + (rank * MAXB + b) * 32;
    *f = my;
    __threadfence_system();
    const unsigned* pf = flags + ((1 - rank) * MAXB + b) * 32;
    while (ld_volatile(pf) - my > 0x7fffffffu) {}  // wait until peer seq >= my (wrap-safe)
  }
  __syncthreads();
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 a = d[i];
    uint4 p;
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(p.x), "=r"(p.y), "=r"(p.z), "=r"(p.w) : "l"(peer + i));
    T* av = reinterpret_cast<T*>(&a);
    const T* pv = reinterpret_cast<const T*>(&p);
#pragma unroll
    for (int j = 0; j < 16 / (int)sizeof(T); ++j) av[j] = from_f<T>(to_f(av[j]) + to_f(pv[j]));
    o[i] = a;
  }
}

// [hostll] LL ("low-latency") variant for small messages, as in NCCL's LL protocol: every 8-byte word in host
// memory carries 4 data bytes plus the call's sequence number as a flag, written by one 16-byte volatile store
// ({d0, seq, d1, seq}). The reader polls the peer's words until both flags equal its own sequence number, so there
// is no __threadfence_system and no separate flag round trip. Same fp32 add as hostar_kernel, so the result is
// bit-identical. LL words live in their own region (never shared with the raw slots), double-buffered by parity.
template <typename T>
__global__ void hostll_kernel(const T* inp, T* outp, int64_t n, char* llbase,
                              int64_t llcap, int rank, unsigned* seq, int nb, const char* pf0, int64_t pfn0,
                              const char* pf1, int64_t pfn1) {
  const int b = blockIdx.x;
  if (b >= nb) { l2_prefetch_role(b - nb, gridDim.x - nb, pf0, pfn0, pf1, pfn1); return; }
  const int64_t nv = n * sizeof(T) / 8;            // 8 data bytes per 16-byte LL store
  const int64_t per = (nv + nb - 1) / nb;
  const int64_t lo = b * per, hi = min(nv, lo + per);
  const uint2* d = reinterpret_cast<const uint2*>(inp);
  uint2* o = reinterpret_cast<uint2*>(outp);
  __shared__ unsigned s;
  if (threadIdx.x == 0) { s = seq[b] + 1; seq[b] = s; }
  __syncthreads();
  const unsigned my = s;
  uint4* mine = reinterpret_cast<uint4*>(llbase + (rank * 2 + (my & 1)) * llcap);
  const uint4* peer = reinterpret_cast<const uint4*>(llbase + ((1 - rank) * 2 + (my & 1)) * llcap);
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint2 v = d[i];
    asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(mine + i), "r"(v.x), "r"(my), "r"(v.y), "r"(my) : "memory");
  }
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 p;
    do {
      asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(p.x), "=r"(p.y), "=r"(p.z), "=r"(p.w) : "l"(peer + i));
    } while (p.y != my || p.w != my);
    uint2 a = d[i];
    uint2 q = make_uint2(p.x, p.z);
    T* av = reinterpret_cast<T*>(&a);
    const T* pv = reinterpret_cast<const T*>(&q);
#pragma unroll
    for (int j = 0; j < 8 / (int)sizeof(T); ++j) av[j] = from_f<T>(to_f(av[j]) + to_f(pv[j]));
    o[i] = a;
  }
}

void hostll(torch::Tensor inp, torch::Tensor out, int64_t ll_ptr, int64_t llcap, int64_t rank,
            torch::Tensor seq, int64_t blocks, int64_t threads,
            int64_t pf0, int64_t pfn0, int64_t pf1, int64_t pfn1, int64_t pf_blocks) {
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous() && inp.numel() == out.numel());
  TORCH_CHECK(inp.scalar_type() == out.scalar_type() && (inp.numel() * inp.element_size()) % 16 == 0);
  TORCH_CHECK(2 * inp.numel() * inp.element_size() <= llcap && blocks <= MAXB && seq.numel() >= blocks);
  const c10::cuda::CUDAGuard guard(inp.device());
  auto stream = c10::cuda::getCurrentCUDAStream(inp.device().index());
  char* ll = reinterpret_cast<char*>(ll_ptr);
  unsigned* sq = reinterpret_cast<unsigned*>(seq.data_ptr());
  if (inp.scalar_type() == at::kBFloat16)
    hostll_kernel<__nv_bfloat16><<<blocks + pf_blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), inp.numel(), ll, llcap, rank, sq, (int)blocks, reinterpret_cast<const char*>(pf0), pfn0, reinterpret_cast<const char*>(pf1), pfn1);
  else if (inp.scalar_type() == at::kHalf)
    hostll_kernel<__half><<<blocks + pf_blocks, threads, 0, stream>>>(
        reinterpret_cast<const __half*>(inp.data_ptr()),
        reinterpret_cast<__half*>(out.data_ptr()), inp.numel(), ll, llcap, rank, sq, (int)blocks, reinterpret_cast<const char*>(pf0), pfn0, reinterpret_cast<const char*>(pf1), pfn1);
  else if (inp.scalar_type() == at::kFloat)
    hostll_kernel<float><<<blocks + pf_blocks, threads, 0, stream>>>(
        reinterpret_cast<const float*>(inp.data_ptr()),
        reinterpret_cast<float*>(out.data_ptr()), inp.numel(), ll, llcap, rank, sq, (int)blocks, reinterpret_cast<const char*>(pf0), pfn0, reinterpret_cast<const char*>(pf1), pfn1);
  else TORCH_CHECK(false, "bf16/fp16/fp32 only");
}

// out = inp (this rank) + inp (peer); out may alias inp.
void hostar(torch::Tensor inp, torch::Tensor out, int64_t host_ptr, int64_t cap, int64_t rank,
            torch::Tensor seq, int64_t blocks, int64_t threads,
            int64_t pf0, int64_t pfn0, int64_t pf1, int64_t pfn1, int64_t pf_blocks) {
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous() && inp.numel() == out.numel());
  TORCH_CHECK(inp.scalar_type() == out.scalar_type() && (inp.numel() * inp.element_size()) % 16 == 0);
  TORCH_CHECK(inp.numel() * inp.element_size() <= cap && blocks <= MAXB && seq.numel() >= blocks);
  const c10::cuda::CUDAGuard guard(inp.device());
  auto stream = c10::cuda::getCurrentCUDAStream(inp.device().index());
  char* host = reinterpret_cast<char*>(host_ptr);
  unsigned* sq = reinterpret_cast<unsigned*>(seq.data_ptr());
  if (inp.scalar_type() == at::kBFloat16)
    hostar_kernel<__nv_bfloat16><<<blocks + pf_blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), inp.numel(), host, cap, rank, sq, (int)blocks, reinterpret_cast<const char*>(pf0), pfn0, reinterpret_cast<const char*>(pf1), pfn1);
  else if (inp.scalar_type() == at::kHalf)
    hostar_kernel<__half><<<blocks + pf_blocks, threads, 0, stream>>>(
        reinterpret_cast<const __half*>(inp.data_ptr()),
        reinterpret_cast<__half*>(out.data_ptr()), inp.numel(), host, cap, rank, sq, (int)blocks, reinterpret_cast<const char*>(pf0), pfn0, reinterpret_cast<const char*>(pf1), pfn1);
  else if (inp.scalar_type() == at::kFloat)
    hostar_kernel<float><<<blocks + pf_blocks, threads, 0, stream>>>(
        reinterpret_cast<const float*>(inp.data_ptr()),
        reinterpret_cast<float*>(out.data_ptr()), inp.numel(), host, cap, rank, sq, (int)blocks, reinterpret_cast<const char*>(pf0), pfn0, reinterpret_cast<const char*>(pf1), pfn1);
  else TORCH_CHECK(false, "bf16/fp16/fp32 only");
}
// All-gather: out = [rank0 input ; rank1 input] (byte copy, any dtype). Same slot/flag/seq protocol.
__global__ void hostag_kernel(const uint4* d, uint4* o, int64_t nvec, char* host, int64_t cap, int rank,
                              unsigned* seq) {
  const int b = blockIdx.x, nb = gridDim.x;
  unsigned* flags = reinterpret_cast<unsigned*>(host);
  const int64_t per = (nvec + nb - 1) / nb;
  const int64_t lo = b * per, hi = min(nvec, lo + per);
  __shared__ unsigned s;
  if (threadIdx.x == 0) { s = seq[b] + 1; seq[b] = s; }
  __syncthreads();
  const unsigned my = s;
  uint4* mine = reinterpret_cast<uint4*>(host + 2 * MAXB * 128 + (rank * 2 + (my & 1)) * cap);
  const uint4* peer = reinterpret_cast<const uint4*>(host + 2 * MAXB * 128 + ((1 - rank) * 2 + (my & 1)) * cap);
  uint4* own_out = o + rank * nvec;
  uint4* peer_out = o + (1 - rank) * nvec;
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) { uint4 v = d[i]; mine[i] = v; own_out[i] = v; }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    volatile unsigned* f = flags + (rank * MAXB + b) * 32;
    *f = my;
    __threadfence_system();
    const unsigned* pf = flags + ((1 - rank) * MAXB + b) * 32;
    while (ld_volatile(pf) - my > 0x7fffffffu) {}
  }
  __syncthreads();
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 p;
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(p.x), "=r"(p.y), "=r"(p.z), "=r"(p.w) : "l"(peer + i));
    peer_out[i] = p;
  }
}

void hostag(torch::Tensor inp, torch::Tensor out, int64_t host_ptr, int64_t cap, int64_t rank,
            torch::Tensor seq, int64_t blocks, int64_t threads) {
  const int64_t nbytes = inp.numel() * inp.element_size();
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous() && out.numel() == 2 * inp.numel());
  TORCH_CHECK(inp.scalar_type() == out.scalar_type() && nbytes % 16 == 0 && nbytes <= cap);
  TORCH_CHECK(blocks <= MAXB && seq.numel() >= blocks);
  const c10::cuda::CUDAGuard guard(inp.device());
  auto stream = c10::cuda::getCurrentCUDAStream(inp.device().index());
  hostag_kernel<<<blocks, threads, 0, stream>>>(reinterpret_cast<const uint4*>(inp.data_ptr()),
      reinterpret_cast<uint4*>(out.data_ptr()), nbytes / 16, reinterpret_cast<char*>(host_ptr), cap, rank,
      reinterpret_cast<unsigned*>(seq.data_ptr()));
}
// [hostdx] Dense, checksummed all-reduce / all-gather. Data travels as plain 16-byte vectors (LL's flag words double
// the PCIe bytes; the raw path waits for two fence round trips before the peer may read). Every warp moves 1 KB
// chunks and writes, next to the data, one 16-byte tag {64-bit keyed checksum of the chunk + f(seq), seq}. The reader
// loads chunk and tag together and accepts them only if the checksum of the bytes it actually received matches the tag
// of this call; otherwise it reads both again. So no PCIe / host-memory ordering or line-atomicity assumption is made
// (NCCL's LL128 needs 128-byte store atomicity, which a PCIe path does not promise): a chunk that is stale, torn or
// reordered fails its checksum (random odd 64-bit keys, ~2^-64 to pass) and is simply re-read.
// SM loads and stores to host memory share ~13.5 GB/s in total on this GPU (half duplex), so bytes, extra tags and
// useless polls all cost time; polling the tags first or pacing the writes was slower (patches/hostdx/bench).
// Same double buffering by parity as hostll, with its own region and per-CTA counters and a fixed CTA count.
typedef unsigned long long dx_u64;
constexpr dx_u64 DX_SC = 0xD6E8FEB86659FD93ull, DX_S0 = 0xA0761D6478BD642Full;
__device__ __forceinline__ dx_u64 dx_mix(dx_u64 x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
__device__ __forceinline__ dx_u64 dx_shx(dx_u64 v, int m) {
  const unsigned l = __shfl_xor_sync(~0u, (unsigned)v, m), h = __shfl_xor_sync(~0u, (unsigned)(v >> 32), m);
  return ((dx_u64)h << 32) | l;
}
struct DxHash {  // keyed checksum of up to 2 x (32 lanes x 16 bytes); the same value on every lane
  dx_u64 k[8], sk;
  __device__ __forceinline__ DxHash(int lane, unsigned seq) : sk(seq * DX_SC + DX_S0) {
#pragma unroll
    for (int j = 0; j < 8; ++j) k[j] = dx_mix((j >> 2) * 128 + lane * 4 + (j & 3)) | 1;
  }
  __device__ __forceinline__ dx_u64 part(uint4 v, int l) const {
    return v.x * k[4 * l] + v.y * k[4 * l + 1] + v.z * k[4 * l + 2] + v.w * k[4 * l + 3];
  }
  __device__ __forceinline__ dx_u64 sum(dx_u64 h) const {
    h += dx_shx(h, 16); h += dx_shx(h, 8); h += dx_shx(h, 4); h += dx_shx(h, 2); h += dx_shx(h, 1);
    return h + sk;
  }
  __device__ __forceinline__ dx_u64 operator()(uint4 v) const { return sum(part(v, 0)); }
  __device__ __forceinline__ dx_u64 operator()(uint4 v, uint4 w) const { return sum(part(v, 0) + part(w, 1)); }
};
__device__ __forceinline__ uint4 dx_ld(const uint4* a) {
  uint4 p;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(p.x), "=r"(p.y), "=r"(p.z), "=r"(p.w) : "l"(a));
  return p;
}
__device__ __forceinline__ void dx_st(uint4* a, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
struct DxGather {};
template <typename T> __device__ __forceinline__ uint4 dx_add(uint4 a, uint4 p) {
  T* av = reinterpret_cast<T*>(&a);
  const T* pv = reinterpret_cast<const T*>(&p);
#pragma unroll
  for (int j = 0; j < 16 / (int)sizeof(T); ++j) av[j] = from_f<T>(to_f(av[j]) + to_f(pv[j]));
  return a;
}
__device__ __forceinline__ unsigned dx_addb(unsigned a, unsigned b) {  // four byte sums mod 256
  return ((a & 0x7f7f7f7fu) + (b & 0x7f7f7f7fu)) ^ ((a ^ b) & 0x80808080u);
}
template <> __device__ __forceinline__ uint4 dx_add<unsigned char>(uint4 a, uint4 p) {
  return make_uint4(dx_addb(a.x, p.x), dx_addb(a.y, p.y), dx_addb(a.z, p.z), dx_addb(a.w, p.w));
}

template <typename T>
__global__ void hostdx_kernel(const uint4* d, uint4* o, int64_t nv, char* base, int64_t cap, int rank, unsigned* seq,
                              int nb, const char* pf0, int64_t pfn0, const char* pf1, int64_t pfn1) {
  constexpr bool GATHER = std::is_same<T, DxGather>::value;
  const int b = blockIdx.x;
  if (b >= nb) { l2_prefetch_role(b - nb, gridDim.x - nb, pf0, pfn0, pf1, pfn1); return; }
  const int nw = blockDim.x / 32, W = nb * nw, w = b * nw + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  const int64_t nc = (nv + 63) / 64;
  const unsigned my = seq[b] + 1;  // written back only after every thread is done (end of kernel)
  const DxHash hash(lane, my);
  char* tags = base + 4 * cap;
  const int64_t ms = rank * 2 + (my & 1), ps = (1 - rank) * 2 + (my & 1);
  uint4* mine = reinterpret_cast<uint4*>(base + ms * cap);
  const uint4* peer = reinterpret_cast<const uint4*>(base + ps * cap);
  uint4* mt = reinterpret_cast<uint4*>(tags + ms * (cap / 64));
  const uint4* pt = reinterpret_cast<const uint4*>(tags + ps * (cap / 64));
  const uint4 z = make_uint4(0, 0, 0, 0);
  uint4 v0 = z, v1 = z;
  for (int64_t c = w; c < nc; c += W) {
    const int64_t i = c * 64 + lane, j = i + 32;
    v0 = i < nv ? d[i] : z;
    v1 = j < nv ? d[j] : z;
#ifdef DX_FAULT  // test only: tag before data, data in torn pieces, so the reader must reject and re-read
    if ((c + my) % 3 == 0) {
      const dx_u64 h = hash(v0, v1);
      if (lane == 0) dx_st(mt + c, make_uint4((unsigned)h, (unsigned)(h >> 32), my, 0));
      for (int part = 0; part < 4; ++part) {
        for (const unsigned t0 = (unsigned)clock(); (unsigned)clock() - t0 < 1500;) {}
        if ((lane & 3) == part && i < nv) dx_st(mine + i, v0);
        if (((lane + 1) & 3) == part && j < nv) dx_st(mine + j, v1);
      }
    } else
#endif
    {
      if (i < nv) dx_st(mine + i, v0);
      if (j < nv) dx_st(mine + j, v1);
      const dx_u64 h = hash(v0, v1);  // after the stores, so the data is already on its way
      if (lane == 0) dx_st(mt + c, make_uint4((unsigned)h, (unsigned)(h >> 32), my, 0));
    }
    if constexpr (GATHER) {
      if (i < nv) o[rank * nv + i] = v0;
      if (j < nv) o[rank * nv + j] = v1;
    }
  }
  for (int64_t c = w; c < nc; c += W) {
    const int64_t i = c * 64 + lane, j = i + 32;
    uint4 p0, p1;
    while (true) {
      p0 = i < nv ? dx_ld(peer + i) : z;
      p1 = j < nv ? dx_ld(peer + j) : z;
      const uint4 t = lane == 0 ? dx_ld(pt + c) : z;
      const dx_u64 h = hash(p0, p1);
      const int ok = lane == 0 && t.x == (unsigned)h && t.y == (unsigned)(h >> 32) && t.z == my;
      if (__shfl_sync(~0u, ok, 0)) break;
    }
    if constexpr (GATHER) {
      if (i < nv) o[(1 - rank) * nv + i] = p0;
      if (j < nv) o[(1 - rank) * nv + j] = p1;
    } else {
      if (i < nv) o[i] = dx_add<T>(nc <= W ? v0 : d[i], p0);
      if (j < nv) o[j] = dx_add<T>(nc <= W ? v1 : d[j], p1);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) seq[b] = my;
}

void hostdx(torch::Tensor inp, torch::Tensor out, int64_t base, int64_t cap, int64_t rank, torch::Tensor seq,
            int64_t blocks, int64_t threads, bool gather,
            int64_t pf0, int64_t pfn0, int64_t pf1, int64_t pfn1, int64_t pf_blocks) {
  const int64_t nbytes = inp.numel() * inp.element_size();
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous() && inp.scalar_type() == out.scalar_type());
  TORCH_CHECK(out.numel() == (gather ? 2 : 1) * inp.numel() && nbytes % 16 == 0 && nbytes > 0 && nbytes <= cap);
  TORCH_CHECK(cap % 4096 == 0 && blocks <= MAXB && seq.numel() >= blocks && threads % 32 == 0);
  const c10::cuda::CUDAGuard guard(inp.device());
  auto stream = c10::cuda::getCurrentCUDAStream(inp.device().index());
#define DX_LAUNCH(T) hostdx_kernel<T><<<blocks + pf_blocks, threads, 0, stream>>>( \
      reinterpret_cast<const uint4*>(inp.data_ptr()), reinterpret_cast<uint4*>(out.data_ptr()), nbytes / 16, \
      reinterpret_cast<char*>(base), cap, rank, reinterpret_cast<unsigned*>(seq.data_ptr()), (int)blocks, \
      reinterpret_cast<const char*>(pf0), pfn0, reinterpret_cast<const char*>(pf1), pfn1)
  const auto st = inp.scalar_type();
  if (gather) DX_LAUNCH(DxGather);
  else if (st == at::kBFloat16) DX_LAUNCH(__nv_bfloat16);
  else if (st == at::kHalf) DX_LAUNCH(__half);
  else if (st == at::kFloat) DX_LAUNCH(float);
  else if (st == at::kByte || st == at::kChar) DX_LAUNCH(unsigned char);
  else TORCH_CHECK(false, "bf16/fp16/fp32/int8 only");
}
// [hostam] Vocab-parallel argmax in one launch: every CTA scans 4096 columns of one row of this rank's bf16 score
// slice, the last CTA to finish swaps one 16-byte word per row with the peer ({64-bit key, seq, check}) and writes
// ids[winner]. key = order-preserving value bits << 32 | ~column, so the result is the first column holding the
// maximum over both slices (NaN counts as -inf), as greedy_argmax over the gathered row. Own region and counter.
__global__ void hostam_kernel(const __nv_bfloat16* x, int64_t rows, int64_t n, const int64_t* ids, int64_t* out,
                              char* base, int rank, unsigned* seq, unsigned* count, unsigned long long* acc) {
  constexpr int COLS = 4096;
  const int splits = gridDim.y;
  const int64_t row = blockIdx.x, c0 = (int64_t)blockIdx.y * COLS, c1 = min(n, c0 + COLS);
  unsigned long long best = 0;
  for (int64_t c = c0 + threadIdx.x * 8; c < c1; c += blockDim.x * 8) {
    const uint4 q = c + 8 <= c1 ? *reinterpret_cast<const uint4*>(x + row * n + c) : make_uint4(0, 0, 0, 0);
    const unsigned w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (c + j >= c1) break;
      unsigned v = c + 8 <= c1 ? ((w[j >> 1] >> (16 * (j & 1))) & 0xffff)
                               : *reinterpret_cast<const unsigned short*>(x + row * n + c + j);
      if ((v & 0x7fff) > 0x7f80) v = 0xff80;                 // NaN -> -inf
      const unsigned u = (v & 0x8000) ? (~v & 0xffff) : (v | 0x8000);
      const unsigned long long k = ((unsigned long long)u << 32) | (0xffffffffu - (unsigned)(rank * n + c + j));
      best = k > best ? k : best;
    }
  }
  for (int m = 16; m; m >>= 1) { const unsigned long long o = dx_shx(best, m); best = o > best ? o : best; }
  __shared__ unsigned long long sh[32];
  __shared__ int last;
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = best;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 1; i < blockDim.x / 32; ++i) best = sh[i] > best ? sh[i] : best;
    atomicMax(acc + row, best);
    __threadfence();
    last = atomicAdd(count, 1u) == (unsigned)(rows * splits - 1);
    __threadfence();
  }
  __syncthreads();
  if (!last) return;
  const unsigned my = *seq + 1;
  const int t = threadIdx.x;
  if (t < rows) {
    const unsigned long long k = ld_volatile(reinterpret_cast<const unsigned*>(acc + t)) |
                                 ((unsigned long long)ld_volatile(reinterpret_cast<const unsigned*>(acc + t) + 1) << 32);
    uint4* slot = reinterpret_cast<uint4*>(base) + (rank * 2 + (my & 1)) * 64 + t;
    const uint4* peer = reinterpret_cast<const uint4*>(base) + ((1 - rank) * 2 + (my & 1)) * 64 + t;
    const unsigned lo = (unsigned)k, hi = (unsigned)(k >> 32);
    dx_st(slot, make_uint4(lo, hi, my, (lo * 0x9E3779B1u) ^ (hi * 0x85EBCA77u) ^ (my * 0xC2B2AE3Du)));
    uint4 p;
    do { p = dx_ld(peer); }
    while (p.z != my || p.w != ((p.x * 0x9E3779B1u) ^ (p.y * 0x85EBCA77u) ^ (my * 0xC2B2AE3Du)));
    const unsigned long long pk = p.x | ((unsigned long long)p.y << 32), w = pk > k ? pk : k;
    out[t] = ids[0xffffffffu - (unsigned)w];
    acc[t] = 0;
  }
  __syncthreads();
  if (t == 0) { *seq = my; *count = 0; }
}

void hostam(torch::Tensor x, torch::Tensor ids, torch::Tensor out, int64_t base, int64_t rank, torch::Tensor state) {
  TORCH_CHECK(x.is_contiguous() && x.dim() == 2 && x.scalar_type() == at::kBFloat16 && x.size(0) <= 64);
  TORCH_CHECK(x.size(1) % 8 == 0 && ids.scalar_type() == at::kLong && ids.numel() >= 2 * x.size(1));
  TORCH_CHECK(out.numel() == x.size(0) && out.scalar_type() == at::kLong && state.numel() >= 2 + 64);
  const c10::cuda::CUDAGuard guard(x.device());
  auto stream = c10::cuda::getCurrentCUDAStream(x.device().index());
  int64_t* st = state.data_ptr<int64_t>();  // [seq, count, acc x 64]
  hostam_kernel<<<dim3(x.size(0), (x.size(1) + 4095) / 4096), 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), x.size(0), x.size(1), ids.data_ptr<int64_t>(),
      out.data_ptr<int64_t>(), reinterpret_cast<char*>(base), rank, reinterpret_cast<unsigned*>(st),
      reinterpret_cast<unsigned*>(st + 1), reinterpret_cast<unsigned long long*>(st + 2));
}
// [hosttk] Vocab-parallel top-16 in three launches (group maxima; a threshold that at least 16 columns reach;
// collect + exchange + merge). Both ranks merge the same 2 x 16 {value, column} keys, so they return the same sorted
// (value desc, column asc) list: ids[M, k], raw bf16 values[M, k]. Used for draft candidates only.
constexpr int TK_K = 16, TK_GRP = 64, TK_COLS = 4096, TK_CAND = 1024, TK_ROWS = 64, TK_GM = 1024;
__device__ __forceinline__ unsigned tk_key(unsigned v) {  // bf16 bits -> order-preserving 16-bit key, NaN = -inf
  if ((v & 0x7fff) > 0x7f80) v = 0xff80;
  return (v & 0x8000) ? (~v & 0xffff) : (v | 0x8000);
}
__global__ void hosttk_max(const __nv_bfloat16* x, int64_t n, unsigned short* gm) {
  const int64_t row = blockIdx.x, c0 = (int64_t)blockIdx.y * TK_COLS, c1 = min(n, c0 + TK_COLS);
  const unsigned short* r = reinterpret_cast<const unsigned short*>(x + row * n);
  for (int64_t c = c0 + threadIdx.x * 8; c < c0 + TK_COLS; c += blockDim.x * 8) {
    unsigned m = 0;
    if (c < c1) {  // n % 8 == 0
      const uint4 q = *reinterpret_cast<const uint4*>(r + c);
      const unsigned w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int j = 0; j < 8; ++j) m = max(m, tk_key((w[j >> 1] >> (16 * (j & 1))) & 0xffff));
    }
    m = max(m, __shfl_xor_sync(~0u, m, 4)); m = max(m, __shfl_xor_sync(~0u, m, 2)); m = max(m, __shfl_xor_sync(~0u, m, 1));
    if ((threadIdx.x & 7) == 0 && c < c1) gm[row * TK_GM + c / TK_GRP] = (unsigned short)m;
  }
}
__global__ void hosttk_thr(const unsigned short* gm, int64_t n, unsigned* tau, unsigned* cnt) {  // one CTA per row
  const int row = blockIdx.x, ng = (int)((n + TK_GRP - 1) / TK_GRP);
  __shared__ unsigned h[16];
  unsigned v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) { const int g = threadIdx.x + j * blockDim.x; v[j] = g < ng ? gm[row * TK_GM + g] : 0x10000u; }
  unsigned pre = 0, need = TK_K;  // 16-way radix select of the TK_K-th largest group maximum
  for (int sh = 12; sh >= 0; sh -= 4) {
    if (threadIdx.x < 16) h[threadIdx.x] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) if (v[j] < 0x10000u && (v[j] >> (sh + 4)) == pre) atomicAdd(&h[(v[j] >> sh) & 15], 1u);
    __syncthreads();
    int d = 15;
    for (; d > 0 && h[d] < need; --d) need -= h[d];
    pre = (pre << 4) | d;
    __syncthreads();
  }
  if (threadIdx.x == 0) { tau[row] = pre; cnt[row] = 0; }
}
typedef unsigned long long tk_u64;
// lanes hold two key lists a (running, lanes 0..15) and b; returns the 16 largest, sorted, in lanes 0..15 (keys unique)
__device__ __forceinline__ tk_u64 tk_merge(tk_u64 a, tk_u64 b, int lane) {
  tk_u64 r = 0;
  for (int i = 0; i < TK_K; ++i) {
    tk_u64 m = a > b ? a : b;
    for (int k = 16; k; k >>= 1) { const tk_u64 o = dx_shx(m, k); m = o > m ? o : m; }
    if (a == m) a = 0;
    if (b == m) b = 0;
    if (lane == i) r = m;
  }
  return r;
}
__global__ void hosttk_fin(const __nv_bfloat16* x, int64_t rows, int64_t n, const unsigned* tau, unsigned* cnt,
                           tk_u64* cand, unsigned* seq, unsigned* count, char* base, int rank, const int64_t* ids,
                           int64_t* oid, unsigned short* oval, int k) {
  const int64_t row = blockIdx.x, c0 = (int64_t)blockIdx.y * TK_COLS, c1 = min(n, c0 + TK_COLS);
  const unsigned short* r = reinterpret_cast<const unsigned short*>(x + row * n);
  const unsigned th = tau[row];
  for (int64_t c = c0 + threadIdx.x * 8; c < c1; c += blockDim.x * 8) {
    const uint4 q = *reinterpret_cast<const uint4*>(r + c);
    const unsigned w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const unsigned u = tk_key((w[j >> 1] >> (16 * (j & 1))) & 0xffff);
      if (u >= th) {
        const unsigned p = atomicAdd(cnt + row, 1u);
        if (p < TK_CAND) cand[row * TK_CAND + p] = ((tk_u64)u << 32) | (0xffffffffu - (unsigned)(rank * n + c + j));
      }
    }
  }
  __threadfence();
  __syncthreads();
  __shared__ int last;
  if (threadIdx.x == 0) { last = atomicAdd(count, 1u) == (unsigned)(rows * gridDim.y - 1); __threadfence(); }
  __syncthreads();
  if (!last) return;
  const unsigned my = *seq + 1;
  const int lane = threadIdx.x & 31;
  const DxHash hash(lane, my);
  for (int64_t t = threadIdx.x >> 5; t < rows; t += blockDim.x / 32) {
    const int nc = min((int)ld_volatile(cnt + t), TK_CAND);
    tk_u64 a = 0;
    for (int i = 0; i < nc; i += 32) {
      const tk_u64 b = i + lane < nc ? *(const volatile tk_u64*)(cand + t * TK_CAND + i + lane) : 0;
      a = tk_merge(a, b, lane);
    }
    // 16 keys = 8 vectors (lanes 0, 2, 4, ..: own key + the next lane's) + a tag vector
    const unsigned nlo = __shfl_sync(~0u, (unsigned)a, (lane + 1) & 31), nhi = __shfl_sync(~0u, (unsigned)(a >> 32), (lane + 1) & 31);
    const bool act = lane < TK_K && !(lane & 1);
    uint4* slot = reinterpret_cast<uint4*>(base) + ((rank * 2 + (my & 1)) * TK_ROWS + t) * 16;
    const uint4* peer = reinterpret_cast<const uint4*>(base) + (((1 - rank) * 2 + (my & 1)) * TK_ROWS + t) * 16;
    const uint4 z = make_uint4(0, 0, 0, 0), v = act ? make_uint4((unsigned)a, (unsigned)(a >> 32), nlo, nhi) : z;
    dx_u64 h = hash(v);
    if (act) dx_st(slot + lane / 2, v);
    if (lane == 0) dx_st(slot + 8, make_uint4((unsigned)h, (unsigned)(h >> 32), my, 0));
    uint4 p;
    while (true) {
      p = act ? dx_ld(peer + lane / 2) : z;
      const uint4 g = lane == 0 ? dx_ld(peer + 8) : z;
      h = hash(p);
      if (__shfl_sync(~0u, (int)(lane == 0 && g.x == (unsigned)h && g.y == (unsigned)(h >> 32) && g.z == my), 0)) break;
    }
    const unsigned plo = __shfl_sync(~0u, p.z, (lane - 1) & 31), phi = __shfl_sync(~0u, p.w, (lane - 1) & 31);
    tk_u64 b = 0;
    if (lane < TK_K) b = act ? (p.x | ((tk_u64)p.y << 32)) : (plo | ((tk_u64)phi << 32));
    a = tk_merge(a, b, lane);
    if (lane < k) {
      const unsigned u = (unsigned)(a >> 32);
      oid[t * k + lane] = ids[0xffffffffu - (unsigned)a];
      oval[t * k + lane] = (unsigned short)((u & 0x8000) ? (u & 0x7fff) : (~u & 0xffff));
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) { *seq = my; *count = 0; }
}
void hosttk(torch::Tensor x, torch::Tensor ids, torch::Tensor oid, torch::Tensor oval, int64_t base, int64_t rank,
            torch::Tensor state, torch::Tensor gm, torch::Tensor cand) {
  const int64_t rows = x.size(0), n = x.size(1), k = oid.size(1);
  TORCH_CHECK(x.is_contiguous() && x.dim() == 2 && x.scalar_type() == at::kBFloat16 && rows <= TK_ROWS && k <= TK_K);
  TORCH_CHECK(n % 8 == 0 && n <= TK_GM * TK_GRP && n >= TK_K * TK_GRP && ids.numel() >= 2 * n);
  TORCH_CHECK(oid.is_contiguous() && oval.is_contiguous() && oval.scalar_type() == at::kBFloat16 && oval.numel() == rows * k);
  const c10::cuda::CUDAGuard guard(x.device());
  auto stream = c10::cuda::getCurrentCUDAStream(x.device().index());
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  unsigned* st = reinterpret_cast<unsigned*>(state.data_ptr());  // [seq, -, count, -, tau x 64, cnt x 64]
  auto* g = reinterpret_cast<unsigned short*>(gm.data_ptr());
  const dim3 grid(rows, (n + TK_COLS - 1) / TK_COLS);
  hosttk_max<<<grid, 256, 0, stream>>>(xp, n, g);
  hosttk_thr<<<rows, 256, 0, stream>>>(g, n, st + 4, st + 68);
  hosttk_fin<<<grid, 256, 0, stream>>>(xp, rows, n, st + 4, st + 68, reinterpret_cast<tk_u64*>(cand.data_ptr()), st,
      st + 2, reinterpret_cast<char*>(base), rank, ids.data_ptr<int64_t>(), oid.data_ptr<int64_t>(),
      reinterpret_cast<unsigned short*>(oval.data_ptr()), (int)k);
}
"""
CPP_SRC = ("void hostar(torch::Tensor inp, torch::Tensor out, int64_t host_ptr, int64_t cap, int64_t rank, "
           "torch::Tensor seq, int64_t blocks, int64_t threads, int64_t pf0, int64_t pfn0, int64_t pf1, "
           "int64_t pfn1, int64_t pf_blocks);\n"
           "void hostll(torch::Tensor inp, torch::Tensor out, int64_t ll_ptr, int64_t llcap, int64_t rank, "
           "torch::Tensor seq, int64_t blocks, int64_t threads, int64_t pf0, int64_t pfn0, int64_t pf1, "
           "int64_t pfn1, int64_t pf_blocks);\n"
           "void hostam(torch::Tensor x, torch::Tensor ids, torch::Tensor out, int64_t base, int64_t rank, "
           "torch::Tensor state);\n"
           "void hosttk(torch::Tensor x, torch::Tensor ids, torch::Tensor oid, torch::Tensor oval, int64_t base, "
           "int64_t rank, torch::Tensor state, torch::Tensor gm, torch::Tensor cand);\n"
           "void hostdx(torch::Tensor inp, torch::Tensor out, int64_t base, int64_t cap, int64_t rank, torch::Tensor seq, "
           "int64_t blocks, int64_t threads, bool gather, int64_t pf0, int64_t pfn0, "
           "int64_t pf1, int64_t pfn1, int64_t pf_blocks);\n"
           "void hostag(torch::Tensor inp, torch::Tensor out, int64_t host_ptr, int64_t cap, int64_t rank, "
           "torch::Tensor seq, int64_t blocks, int64_t threads);")

MAXB = 256
FLAG_BYTES = 2 * MAXB * 128
_ext = None


def ext():
    """Build (first time, ~1 min) or load the extension from <HOSTAR_BUILD_DIR or this dir>/."""
    global _ext
    if _ext is None:
        build_dir = os.environ.get("HOSTAR_BUILD_DIR") or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "build"
        )
        os.makedirs(build_dir, exist_ok=True)
        delay = int(os.environ.get("HOSTAR_PF_DELAY_NS", "0"))
        fault = os.environ.get("HOSTAR_DX_FAULT", "0") == "1"  # test_dx.py only
        _ext = load_inline("hostar_r6d_ext" + (f"_d{delay}" if delay else "") + ("_fault" if fault else ""), CPP_SRC, cuda_sources=CUDA_SRC,
                           functions=["hostar", "hostag", "hostll", "hostdx", "hostam", "hosttk"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_86,code=sm_86"]
                           + ([f"-DHOSTPF_DELAY_NS={delay}"] if delay else []) + (["-DDX_FAULT"] if fault else []),
                           build_directory=build_dir)
    return _ext


# [hostll] all-reduces of <= LL_MAX bytes take the LL path (0 = off). Its region: 4 slots of 2 * LL_MAX bytes.
LL_MAX = int(os.environ.get("HOSTAR_LL_MAX_BYTES", "0"))
LL_THREADS = int(os.environ.get("HOSTAR_LL_THREADS", "256"))
LL_BLOCKS = int(os.environ.get("HOSTAR_LL_BLOCKS", "0"))  # 0 = same as the raw path's blocks
# [hostdx] dense checksummed path: all-reduces and all-gathers of DX_MIN < bytes <= DX_MAX (0 = off).
DX_MAX = int(os.environ.get("HOSTAR_DX_MAX_BYTES", "0")) // 4096 * 4096
AM_BYTES = 4 * 64 * 16  # [hostam] 4 slots of 64 rows x 16 bytes, after the DX region
TK_BYTES = 4 * 64 * 256  # [hosttk] 4 slots of 64 rows x 256 bytes, after the argmax region
DX_MIN = int(os.environ.get("HOSTAR_DX_MIN_BYTES", "0"))
DX_BLOCKS = int(os.environ.get("HOSTAR_DX_BLOCKS", "8"))
DX_THREADS = int(os.environ.get("HOSTAR_DX_THREADS", "128"))
_DTYPES = (torch.bfloat16, torch.float16, torch.float32) + ((torch.int8, torch.uint8) if DX_MAX > 0 else ())


def shm_size(cap: int) -> int:
    size = FLAG_BYTES + 4 * cap + 4 * 2 * LL_MAX + 4096 + 4 * DX_MAX + DX_MAX // 16 + AM_BYTES + TK_BYTES
    return (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE


def create_shm(name: str, cap: int) -> None:
    """Create (zeroed) the shared host buffer; call once, before either rank constructs HostAllReduce."""
    with open(f"/dev/shm/{name}", "wb") as f:
        f.truncate(shm_size(cap))


# [hostpf] L2 prefetch hint for the next all-reduce: (ptr0, bytes0, ptr1, bytes1), set by the hcfuse mix (the weights
# of the mix that runs after the next all-reduce) and consumed (cleared) by that all-reduce. 0 blocks = off.
PF_BLOCKS = int(os.environ.get("HOSTAR_PF_BLOCKS", "0"))
PF_RANGES = int(os.environ.get("HOSTAR_PF_RANGES", "2"))  # how many of the named weight ranges to prefetch
PENDING = None


def set_prefetch(*tensors) -> None:
    global PENDING
    if PF_BLOCKS <= 0:
        return
    r = [(t.data_ptr(), t.numel() * t.element_size()) for t in tensors[:min(2, PF_RANGES)]]
    r += [(0, 0)] * (2 - len(r))
    PENDING = (r[0][0], r[0][1], r[1][0], r[1][1])


def _take_prefetch():
    global PENDING
    p, PENDING = PENDING, None
    return (p, PF_BLOCKS) if p is not None else ((0, 0, 0, 0), 0)


class HostAllReduce:
    """Both ranks construct this with the same shm name, after create_shm()."""

    def __init__(self, name: str, rank: int, cap: int, device: torch.device, blocks: int = 4,
                 threads: int = 256):
        self.rank, self.cap, self.blocks, self.threads = rank, cap, blocks, threads
        size = shm_size(cap)
        fd = os.open(f"/dev/shm/{name}", os.O_RDWR)
        self.mm = mmap.mmap(fd, size)
        os.close(fd)
        self.ptr = ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
        rt = torch.cuda.cudart()
        err = rt.cudaHostRegister(self.ptr, size, 2 | 1)  # cudaHostRegisterMapped | Portable
        assert int(err) == 0, f"cudaHostRegister failed: {err}"
        # with UVA (64-bit Linux) a registered host address is also its device address
        self.dptr = self.ptr
        self.seq = torch.zeros(MAXB, dtype=torch.int32, device=device)
        # The LL path keeps its own per-CTA counters. Sharing `seq` with the raw path (which launches a different
        # number of CTAs) let LL CTAs drift to different double-buffer parities; two back-to-back LL calls of
        # different sizes could then reuse a word's slot while the peer was still polling it (a hang). With its
        # own counters and a fixed CTA count every LL CTA has the same parity in every call.
        self.ll_seq = torch.zeros(MAXB, dtype=torch.int32, device=device)
        self.ll_max = min(LL_MAX, cap)
        self.ll_ptr = self.dptr + FLAG_BYTES + 4 * cap
        self.ll_blocks = LL_BLOCKS or blocks
        # [hostdx] own region (page aligned) and counters; one launch shape for every call, so all CTAs agree on parity
        self.dx_ptr = (self.ll_ptr + 4 * 2 * LL_MAX + 4095) // 4096 * 4096
        self.dx_seq = torch.zeros(MAXB, dtype=torch.int32, device=device)
        self.dx_max = min(DX_MAX, cap)
        self.am_ptr = self.dx_ptr + 4 * DX_MAX + DX_MAX // 16
        self.tk_ptr = self.am_ptr + AM_BYTES
        self.tk_state = torch.zeros(132, dtype=torch.int32, device=device)
        self.tk_gm = torch.zeros((64, 1024), dtype=torch.int16, device=device)
        self.tk_cand = torch.zeros((64, 1024), dtype=torch.int64, device=device)
        self.am_state = torch.zeros(2 + 64, dtype=torch.int64, device=device)
        ext()

    def eligible(self, x: torch.Tensor) -> bool:
        nbytes = x.numel() * x.element_size()
        return (x.is_cuda and x.is_contiguous()
                and x.dtype in _DTYPES
                and nbytes % 16 == 0
                and 0 < nbytes <= (self.dx_max if x.dtype in (torch.int8, torch.uint8) else self.cap))

    def _dx(self, x, out, gather, pf, pfb):
        ext().hostdx(x, out, self.dx_ptr, DX_MAX, self.rank, self.dx_seq, DX_BLOCKS, DX_THREADS, gather,
                     *pf, pfb)
        return out

    def all_reduce(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        if out is None:
            out = torch.empty_like(x)
        pf, pfb = _take_prefetch()
        nbytes = x.numel() * x.element_size()
        if DX_MIN < nbytes <= self.dx_max or x.dtype in (torch.int8, torch.uint8):
            return self._dx(x, out, False, pf, pfb)
        if x.numel() * x.element_size() <= self.ll_max:
            ext().hostll(x, out, self.ll_ptr, 2 * LL_MAX, self.rank, self.ll_seq, self.ll_blocks, LL_THREADS, *pf, pfb)
        else:
            ext().hostar(x, out, self.dptr, self.cap, self.rank, self.seq, self.blocks, self.threads, *pf, pfb)
        return out

    def topk_ids(self, x: torch.Tensor, ids: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(ids[top-k over (rank 0's x ; rank 1's x)], values), sorted by value; x: this rank's [rows, n] bf16 slice."""
        oid = torch.empty((x.shape[0], k), dtype=torch.int64, device=x.device)
        val = torch.empty((x.shape[0], k), dtype=torch.bfloat16, device=x.device)
        ext().hosttk(x, ids, oid, val, self.tk_ptr, self.rank, self.tk_state, self.tk_gm, self.tk_cand)
        return oid, val

    def argmax_ids(self, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """ids[argmax over (rank 0's x ; rank 1's x)] per row; x: this rank's [rows, n] bf16 slice, ids: [2n]."""
        out = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
        ext().hostam(x, ids, out, self.am_ptr, self.rank, self.am_state)
        return out

    def eligible_gather(self, x: torch.Tensor) -> bool:
        nbytes = x.numel() * x.element_size()
        return x.is_cuda and x.is_contiguous() and nbytes % 16 == 0 and 0 < nbytes <= self.cap

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        """Returns [rank0 x; rank1 x] stacked along dim 0 (NCCL all_gather layout)."""
        out = torch.empty((2 * x.shape[0],) + tuple(x.shape[1:]), dtype=x.dtype, device=x.device)
        if DX_MIN < x.numel() * x.element_size() <= self.dx_max:
            return self._dx(x, out, True, (0, 0, 0, 0), 0)
        ext().hostag(x, out, self.dptr, self.cap, self.rank, self.seq, self.blocks, self.threads)
        return out
