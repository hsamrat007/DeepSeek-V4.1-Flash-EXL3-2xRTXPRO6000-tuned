// Copyright (c) 2026 Diffbot. MIT License (recipe LICENSE).
// cpuexp_gpu.cu (integrate2) -- GPU side of the CPU host-expert path: per MoE layer, enqueued on the side stream (graph-capturable):
//   1. ce_publish  : CTA 0 compacts the cold routes (signed counts > 0 = host-resident, not-cached expert) into the mailbox job list
//                    + compact token/weight rows, marks the tokens with cold routes (device mask); CTAs 1..P copy x (fp16 [T,H])
//                    into the mailbox; the last CTA to finish stamps the header (per-slot sequence number, %globaltimer) and raises
//                    ready[slot] = 1 (st.release.sys) -- or done[slot] = 1 itself when the layer has no cold routes (no CPU trip).
//   2. wait_mode 0 (integrate): cuStreamWaitValue32(done[slot] == 1) ; cuStreamWriteValue32(done[slot] = 0) ; ce_combine
//      wait_mode 1 (integrate2) : ce_wait_combine -- one small kernel (wait_ctas CTAs x 512 threads, default 8 = the SMs the hot
//                    launch leaves free): CTA 0 polls done[slot] in host memory (ld.acquire.sys, ~1 us per PCIe round trip, short
//                    __nanosleep backoff), publishes "go" in device memory, the other CTAs poll it (and, every 8th poll, the host
//                    flag itself, so no CTA depends on CTA 0 being resident); then all CTAs combine (grid-stride over the float4s of
//                    the marked tokens, __ldcv + fp32 atomics); the last CTA to retire resets done[slot] = 0 and go. Saves the
//                    memop's detection latency (it backs off on long waits: handoff_bench W=150/C=140 memop +9.3 us vs spin
//                    +2.5 us) and the separate combine launch -- both on the critical path whenever the CPU leg outlasts the hot
//                    window. Only thread 0 of each CTA spins; the rest sleep in __syncthreads.
//   3. ce_combine  (mode 0): out[t] += res[hdr.res_sel][t] (fp32 atomics; the hot kernel accumulates into `out` concurrently).
// All flag values are constants, so graph replays need no sequence numbers (the header's seq is diagnostics only). The device
// scratch holds per-slot CTA counters (reset by the last CTA), the token mask, the cold-row count, per-slot publish sequence
// numbers, and the wait kernel's per-slot retire counters and go flags.
//
// Build: nvcc -O3 -std=c++17 -arch=sm_120a -Xcompiler -fPIC -shared -cudart shared -o libcpuexp_gpu.so cpuexp_gpu.cu
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "cpuexp_mbox.h"

struct CpgLaunchC {   // C ABI (global scope: an anonymous-namespace parameter type would give cpg_enqueue internal linkage);
                     // mirrored by cpuexp_rt.py CpgLaunch
    uint64_t mbox_dev, xh, cnt, tok, w, out, scratch;
    int32_t slot, T, H, n_exp, N, max_T;
    float limit;
    int32_t pub_ctas;
    int32_t wait_mode;   // 0 = memop wait + combine kernel, 1 = spin-wait fused combine kernel
    int32_t wait_ctas;   // mode 1: CTAs of the fused kernel (0 = 8)
};

namespace {

// device scratch layout (int32): [0, S) CTA counters | [S, +CE_MAX_T) token mask | n_cold rows | pad | [SEQ, +S) publish sequence
// numbers | [WCNT, +S) wait-kernel retire counters | [GO, +S) wait-kernel go flags          (S = CE_MAX_SLOTS)
constexpr int SCR_CNT = 0, SCR_MASK = CE_MAX_SLOTS, SCR_NCOLD = CE_MAX_SLOTS + CE_MAX_T, SCR_SEQ = CE_MAX_SLOTS + CE_MAX_T + 32,
              SCR_WCNT = SCR_SEQ + CE_MAX_SLOTS, SCR_GO = SCR_WCNT + CE_MAX_SLOTS, SCR_INTS = SCR_GO + CE_MAX_SLOTS;
constexpr int PUB_THREADS = 512;
constexpr int WC_THREADS = 512;

using Launch = CpgLaunchC;

typedef CUresult (*PFN_wv32)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
PFN_wv32 g_wait = nullptr, g_write = nullptr;
char g_err[256] = "";

__device__ __forceinline__ void st_release_sys(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_relaxed_sys(uint32_t* p, uint32_t v) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t ld_relaxed_sys(const uint32_t* p) {
    uint32_t v; asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ uint32_t ld_acquire_sys(const uint32_t* p) {
    uint32_t v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ uint32_t ld_acquire_gpu(const uint32_t* p) {
    uint32_t v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void st_release_gpu(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint64_t gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

// block-wide exclusive scan of one int per thread (blockDim.x == PUB_THREADS); returns the exclusive prefix, *total = sum
__device__ int block_excl_scan(int v, int* total) {
    __shared__ int warp_sums[PUB_THREADS / 32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    if (lane == 31) warp_sums[wid] = x;
    __syncthreads();
    if (wid == 0) {
        int s = lane < PUB_THREADS / 32 ? warp_sums[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, s, o); if (lane >= o) s += y; }
        if (lane < PUB_THREADS / 32) warp_sums[lane] = s;   // inclusive warp-sum prefix
    }
    __syncthreads();
    const int base = wid ? warp_sums[wid - 1] : 0;
    *total = warp_sums[PUB_THREADS / 32 - 1];
    __syncthreads();
    return base + x - v;
}

__global__ void __launch_bounds__(PUB_THREADS) ce_publish(Launch a) {
    const CeLayout L = ce_layout(a.H, a.max_T);
    uint8_t* mb = (uint8_t*)a.mbox_dev;
    int* scr = (int*)a.scratch;
    CeHdr* hdr = (CeHdr*)(mb + L.hdr);
    if (blockIdx.x == 0) {
        int32_t* tok_dst = (int32_t*)(mb + L.tok);
        float* w_dst = (float*)(mb + L.w);
        const int64_t* cnt = (const int64_t*)a.cnt;
        const int64_t* tok = (const int64_t*)a.tok;
        const __half* w = (const __half*)a.w;
        const int e = threadIdx.x;
        // signed count per expert (+ the invalid-route sentinel n_exp, never cold for the CPU)
        long long c = e <= a.n_exp ? cnt[e] : 0;
        const int ac = (int)(c < 0 ? -c : c);
        const int cold = (e < a.n_exp && c > 0) ? 1 : 0;
        if (e < a.T) scr[SCR_MASK + e] = 0;
        int tot_all, tot_cold;
        const int off = block_excl_scan(ac, &tot_all);                          // row offset in the sorted arrays
        const int pk = block_excl_scan(cold ? (ac | (1 << 16)) : 0, &tot_cold);  // (job index << 16) | compact row offset
        const int R = tot_cold & 0xffff, n_jobs = tot_cold >> 16;
        __syncthreads();   // mask zeroing before the marks below
        const bool fits = R <= CE_MAX_ROWS && n_jobs <= CE_MAX_JOBS && off + ac <= a.N;
        if (cold && fits) {
            const int j = pk >> 16, crow = pk & 0xffff;
            CeJobEnt je; je.e = e; je.row0 = crow; je.m = ac; je.pad = 0;
            hdr->jobs[j] = je;
            for (int r = 0; r < ac; ++r) {
                const int t = (int)tok[off + r];
                tok_dst[crow + r] = t;
                w_dst[crow + r] = __half2float(w[off + r]);
                if (t >= 0 && t < a.T) scr[SCR_MASK + t] = 1;
            }
        }
        if (threadIdx.x == 0) {
            hdr->slot = (uint32_t)a.slot;
            hdr->n_jobs = fits ? (uint32_t)n_jobs : 0u;
            hdr->R = fits ? (uint32_t)R : 0u;
            hdr->T = (uint32_t)a.T;
            hdr->limit = a.limit;
            scr[SCR_NCOLD] = fits ? R : 0;
        }
    } else {
        // x copy: T*H fp16 as 16-byte vectors, grid-strided over CTAs 1..P
        const uint4* src = (const uint4*)a.xh;
        uint4* dst = (uint4*)(mb + L.x);
        const int n16 = a.T * a.H / 8;
        for (int i = (blockIdx.x - 1) * blockDim.x + threadIdx.x; i < n16; i += (gridDim.x - 1) * blockDim.x) dst[i] = src[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const int prev = atomicAdd(&scr[SCR_CNT + a.slot], 1);
        if (prev == (int)gridDim.x - 1) {
            atomicExch(&scr[SCR_CNT + a.slot], 0);    // graph-replay safe: back to 0 for the next launch
            __threadfence();
            const int R = *(volatile int*)&scr[SCR_NCOLD];
            uint32_t* ready = (uint32_t*)(mb + L.ready) + a.slot;
            uint32_t* done = (uint32_t*)(mb + L.done) + (size_t)a.slot * CE_DONE_STRIDE;
            if (R > 0) {
                const uint32_t seq = (uint32_t)atomicAdd(&scr[SCR_SEQ + a.slot], 1) + 1u;   // diagnostics (profiling)
                const uint64_t t = gtimer();
                hdr->seq = seq;
                hdr->t_pub_lo = (uint32_t)t;
                hdr->t_pub_hi = (uint32_t)(t >> 32);
                st_release_sys(ready, 1u);
            } else {
                st_release_sys(done, 1u);           // no cold routes: release our own wait, the CPU never sees this layer
            }
        }
    }
}

__global__ void __launch_bounds__(256) ce_combine(Launch a) {
    const int t = blockIdx.y;
    const int* scr = (const int*)a.scratch;
    if (t >= a.T || scr[SCR_NCOLD] == 0 || scr[SCR_MASK + t] == 0) return;
    const CeLayout L = ce_layout(a.H, a.max_T);
    const uint8_t* mb = (const uint8_t*)a.mbox_dev;
    __shared__ uint32_t s_sel;
    if (threadIdx.x == 0) s_sel = ld_relaxed_sys(&((const CeHdr*)(mb + L.hdr))->res_sel);
    __syncthreads();
    float* out = (float*)a.out + (size_t)t * a.H;
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (s_sel & 2u) {   // 2026-11-28: fp16 result rows (half the PCIe bytes)
        const __half* srch = (const __half*)(mb + ((s_sel & 1u) ? L.res1 : L.res0)) + (size_t)t * a.H;
        if (i + 3 < a.H) {
            const uint2 u = __ldcv((const uint2*)(srch + i));
            const float2 f0 = __half22float2(*(const __half2*)&u.x), f1 = __half22float2(*(const __half2*)&u.y);
            atomicAdd(out + i + 0, f0.x); atomicAdd(out + i + 1, f0.y); atomicAdd(out + i + 2, f1.x); atomicAdd(out + i + 3, f1.y);
        } else {
            for (int k = i; k < a.H; ++k) atomicAdd(out + k, __half2float(__ldcv((const __half*)srch + k)));
        }
        return;
    }
    const float* src = (const float*)(mb + ((s_sel & 1u) ? L.res1 : L.res0)) + (size_t)t * a.H;
    if (i + 3 < a.H) {
        const float4 v = __ldcv((const float4*)(src + i));   // volatile: never a stale L2 line of host memory
        atomicAdd(out + i + 0, v.x); atomicAdd(out + i + 1, v.y); atomicAdd(out + i + 2, v.z); atomicAdd(out + i + 3, v.w);
    } else {
        for (int k = i; k < a.H; ++k) atomicAdd(out + k, __ldcv(src + k));
    }
}

// wait_mode 1: spin-wait for done[slot], combine, retire (see the header comment)
__global__ void __launch_bounds__(WC_THREADS) ce_wait_combine(Launch a) {
    const CeLayout L = ce_layout(a.H, a.max_T);
    const uint8_t* mb = (const uint8_t*)a.mbox_dev;
    int* scr = (int*)a.scratch;
    uint32_t* done = (uint32_t*)(mb + L.done) + (size_t)a.slot * CE_DONE_STRIDE;
    uint32_t* go = (uint32_t*)&scr[SCR_GO + a.slot];
    __shared__ uint32_t s_sel;
    if (threadIdx.x == 0) {
        uint32_t it = 0;
        while (true) {
            if (blockIdx.x == 0 || (it & 7u) == 7u) {
                if (ld_acquire_sys(done) == 1u) {
                    if (blockIdx.x == 0) st_release_gpu(go, 1u);
                    break;
                }
            } else if (ld_acquire_gpu(go) == 1u) {
                break;
            }
            __nanosleep(it < 256 ? 32 : 256);
            ++it;
        }
        s_sel = ld_relaxed_sys(&((const CeHdr*)(mb + L.hdr))->res_sel);
    }
    __syncthreads();
    if (*(volatile int*)&scr[SCR_NCOLD] != 0) {
        const float* res = (const float*)(mb + ((s_sel & 1u) ? L.res1 : L.res0));
        const __half* resh = (const __half*)res;   // fp16 rows when res_sel bit 1
        const bool h16 = (s_sel & 2u) != 0;
        float* out = (float*)a.out;
        const int H4 = a.H >> 2, nv = a.T * H4;
        const int stride = gridDim.x * blockDim.x;
        const int* mask = &scr[SCR_MASK];
#pragma unroll 4
        for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < nv; v += stride) {
            const int t = v / H4;
            if (!mask[t]) continue;
            const int i = (v - t * H4) * 4;
            float4 x;
            if (h16) {
                const uint2 u = __ldcv((const uint2*)(resh + (size_t)t * a.H + i));
                const float2 f0 = __half22float2(*(const __half2*)&u.x), f1 = __half22float2(*(const __half2*)&u.y);
                x = make_float4(f0.x, f0.y, f1.x, f1.y);
            } else {
                x = __ldcv((const float4*)(res + (size_t)t * a.H + i));
            }
            float* o = out + (size_t)t * a.H + i;
            atomicAdd(o + 0, x.x); atomicAdd(o + 1, x.y); atomicAdd(o + 2, x.z); atomicAdd(o + 3, x.w);
        }
        if ((a.H & 3) && threadIdx.x < 4 && blockIdx.x == 0) {   // H not a multiple of 4 (never for DS4.1): scalar tail
            for (int t = 0; t < a.T; ++t)
                if (mask[t])
                    for (int k = H4 * 4 + threadIdx.x; k < a.H; k += 4)
                        atomicAdd(out + (size_t)t * a.H + k, h16 ? __half2float(__ldcv(resh + (size_t)t * a.H + k)) : __ldcv(res + (size_t)t * a.H + k));
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const int prev = atomicAdd(&scr[SCR_WCNT + a.slot], 1);
        if (prev == (int)gridDim.x - 1) {           // every CTA has seen done == 1: reset for the next replay
            atomicExch(&scr[SCR_WCNT + a.slot], 0);
            atomicExch((int*)go, 0);
            st_relaxed_sys(done, 0u);
            __threadfence_system();
        }
    }
}

int set_err(const char* what, int code) { snprintf(g_err, sizeof(g_err), "%s (%d)", what, code); return code ? code : -1; }

}  // namespace

extern "C" {

int cpg_version() { return 2; }
int cpg_launch_size() { return (int)sizeof(Launch); }
int cpg_scratch_ints() { return SCR_INTS; }
const char* cpg_last_error() { return g_err; }

// Resolve the stream memop entry points and load the kernels (do this outside graph capture). 0 = ok.
int cpg_init(int device) {
    cudaError_t e = cudaSetDevice(device);
    if (e != cudaSuccess) return set_err(cudaGetErrorString(e), (int)e);
    cudaDriverEntryPointQueryResult q;
    void* fw = nullptr; void* fr = nullptr;
    e = cudaGetDriverEntryPointByVersion("cuStreamWaitValue32", &fw, 12000, cudaEnableDefault, &q);
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !fw) return set_err("cuStreamWaitValue32 entry point", (int)e + 1000);
    e = cudaGetDriverEntryPointByVersion("cuStreamWriteValue32", &fr, 12000, cudaEnableDefault, &q);
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !fr) return set_err("cuStreamWriteValue32 entry point", (int)e + 2000);
    g_wait = (PFN_wv32)fw; g_write = (PFN_wv32)fr;
    cudaFuncAttributes fa;
    e = cudaFuncGetAttributes(&fa, ce_publish);
    if (e != cudaSuccess) return set_err(cudaGetErrorString(e), (int)e);
    e = cudaFuncGetAttributes(&fa, ce_combine);
    if (e != cudaSuccess) return set_err(cudaGetErrorString(e), (int)e);
    e = cudaFuncGetAttributes(&fa, ce_wait_combine);
    if (e != cudaSuccess) return set_err(cudaGetErrorString(e), (int)e);
    return 0;
}

// Pinned, mapped, portable host mailbox (zeroed). Returns the host pointer, *dev = its device address.
void* cpg_mbox_alloc(size_t bytes, uint64_t* dev) {
    void* h = nullptr;
    cudaError_t e = cudaHostAlloc(&h, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (e != cudaSuccess) { set_err(cudaGetErrorString(e), (int)e); return nullptr; }
    memset(h, 0, bytes);
    void* d = nullptr;
    e = cudaHostGetDevicePointer(&d, h, 0);
    if (e != cudaSuccess) { set_err(cudaGetErrorString(e), (int)e); cudaFreeHost(h); return nullptr; }
    *dev = (uint64_t)(uintptr_t)d;
    return h;
}

// Enqueue publish -> wait -> (reset) -> combine on `stream` (the MoE side stream; captured into the CUDA graph when capturing).
int cpg_enqueue(void* stream, const Launch* a) {
    if (!g_wait || !g_write) return set_err("cpg_init not called", -1);
    if (a->T < 1 || a->T > a->max_T || a->max_T > CE_MAX_T || a->slot < 0 || a->slot >= CE_MAX_SLOTS || a->n_exp + 1 > PUB_THREADS ||
        (a->H % 8) || a->N < 1 || a->N > CE_MAX_ROWS || a->wait_mode < 0 || a->wait_mode > 1 || a->wait_ctas < 0 || a->wait_ctas > 64)
        return set_err("bad launch args", -2);
    cudaStream_t s = (cudaStream_t)stream;
    const int n16 = a->T * a->H / 8;
    int P = a->pub_ctas > 0 ? a->pub_ctas : (n16 + 2047) / 2048;
    P = P < 1 ? 1 : (P > 16 ? 16 : P);
    ce_publish<<<1 + P, PUB_THREADS, 0, s>>>(*a);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return set_err(cudaGetErrorString(e), (int)e);
    if (a->wait_mode == 1) {
        const int G = a->wait_ctas > 0 ? a->wait_ctas : 8;
        ce_wait_combine<<<G, WC_THREADS, 0, s>>>(*a);
        e = cudaGetLastError();
        if (e != cudaSuccess) return set_err(cudaGetErrorString(e), (int)e);
        return 0;
    }
    const CeLayout L = ce_layout(a->H, a->max_T);
    const CUdeviceptr done = (CUdeviceptr)(a->mbox_dev + L.done + (size_t)a->slot * CE_DONE_STRIDE * 4);
    CUresult r = g_wait((CUstream)s, done, 1u, CU_STREAM_WAIT_VALUE_EQ);
    if (r != CUDA_SUCCESS) return set_err("cuStreamWaitValue32", (int)r + 3000);
    r = g_write((CUstream)s, done, 0u, CU_STREAM_WRITE_VALUE_DEFAULT);
    if (r != CUDA_SUCCESS) return set_err("cuStreamWriteValue32", (int)r + 4000);
    dim3 grid((a->H + 1023) / 1024, a->T);
    ce_combine<<<grid, 256, 0, s>>>(*a);
    e = cudaGetLastError();
    if (e != cudaSuccess) return set_err(cudaGetErrorString(e), (int)e);
    return 0;
}

}  // extern "C"
