// Copyright (c) 2026 Diffbot. MIT License (recipe LICENSE).
// cpuexp_rt.cpp (integrate3 = integrate2 + integrate-pf) -- CPU runtime for host-RAM EXL3 MUL1 3-bit routed experts
// (DeepSeek-V4.1-Flash-1017, TP=2 per-rank halves), serving decode-sized MoE calls captured in CUDA graphs through a pinned,
// GPU-mapped mailbox (cpuexp_mbox.h), and (EXL3_CPU_EXPERTS_PREFILL=1) eager prefill calls through a second mailbox (cpuexp_pf.h).
//
// Build (build.sh): g++ -O3 -march=native -mmwaitx -std=c++20 -fPIC -c cpuexp_rt.cpp; clang++ -O3 -march=native -std=c++20 -fPIC
// -c cpuexp_pf.cpp; g++ -shared -o libcpuexp_rt.so cpuexp_rt.o cpuexp_pf.o -lpthread
//
// Kernel math = the decode feasibility-study kernel / the first runtime version: y = Hb(Hb(x*suh) @ W_hat) * svh, W_hat from
// the 3-bit MUL1 trellis via the bytesum/vpdpbusd trick, per-(row, 128-block) int8 activations (prec 2: hi/lo two passes).
//
// integrate2 (2026-10-19) -- cuts the GPU's wait on the CPU leg (profile of the serving configuration: ~1.8 ms/step of GPU idle at 1 stream).
// From the trace the CPU leg costs ~35 us fixed + ~65 us per cold expert, against a ~150 us hot window.
// New job schedule, sched 2 (EXL3_CPU_EXPERTS_SCHED=2; sched 1 = the integrate job, kept verbatim for A/B):
//   * phase 1 (gate/up) work is split over the pool by k-blocks (8 k-tiles), not by (band, ks) items: every thread gets the same
//     number of weight bytes (+-1 k-block), each band group is covered by the few threads whose ranges overlap it (one partial
//     each); at 42 threads the busiest thread carries 12-14 % fewer k-blocks than under sched 1 for any expert count
//     (split check); the GEMV kernel keeps sched 1's loop structure and prefetch exactly (kernel bench: parity);
//   * phases 3 + 4 merged (EXL3_CPU_EXPERTS_G3=0, default): one item per H band (40) does the down GEMV over all of I for every
//     expert of the job, the output transform and the weighted per-token sum locally, then writes the result rows once;
//     no K split, no partial slabs, no phase-4 barrier (G3 > 0: grouped + K-split down with a separate phase 4);
//   * flag-tree barrier (per-thread epoch flags, per-CCD gather, one release line) instead of the two-level counter barrier,
//     and the job end is a counter only the leader waits on (workers return to their wait loop at once);
//   * barrier waits are productive: a thread that arrives early walks the weight lines of its next phase's work with PREFETCHT1
//     (PfStream, budget EXL3_CPU_EXPERTS_PF_LINES lines per wait) -- phase 0 / 2 / barrier time keeps DRAM busy;
//   * band groups (EXL3_CPU_EXPERTS_G1, default 1 band = 128 columns; 9 = all of I): with g > 1 a thread reads whole k-tile rows
//     of the native layout (g x 768 contiguous bytes per k-tile instead of 768 every 6.9 KB): chunks computed band by band from
//     L1/L2 while each band pass prefetches its share of the next chunk's rows (PfPlan mode 2) -- an A/B option for the
//     DRAM-bound serving regime (slower in the compute-bound few-thread CPU bench);
//   * prec 3 = per-job precision: hi/lo int8 while every expert has <= EXL3_CPU_EXPERTS_HILO_MAX_M rows, else int8.
// CPU-only bench (6-7 threads on separate CCDs, DRAM-resident experts): sched 2 is 20-25 % faster per job
// than sched 1 for 1-4 experts x 1 row, 7-13 % for 4-12 rows; the tree barrier alone is ~9 us of that at 7 CCDs.
// Profiling (EXL3_CPU_EXPERTS_PROF=N): per-job timestamps (flag seen, pool start, phase ends, done), GPU publish time
// (%globaltimer in the header) and per-slot sequence, same-layer expert reuse vs the previous step, bucketed by experts per job;
// the watchdog thread prints one summary line every N jobs (never the leader; the leader's bookkeeping runs after `done`),
// optional raw per-job records (cert_set_prof_file). Same mailbox protocol, watchdog and graph-replay safety as integrate.
// integrate-pf (2026-10-20): + the PREFILL job type (cpuexp_pf.h / cpuexp_pf.cpp, EXL3_CPU_EXPERTS_PREFILL=1): a second, larger
// mailbox per rank (route-major fp16 x / partials), served by the same leader + pool with the GEMM-path kernel (each trellis tile
// decoded once per call); watchdog rescue single-threaded into the same result rows (a taken-over pool stops at its next work
// item). Decode-sized calls now go up to CE_MAX_T = 128 tokens (the prefill chunks' 128-token upper layers).
// integrate3 (2026-10-20) = integrate2 + integrate-pf, both feature sets env-gated and independent: the prefill job type is
// served by the same leader / pool / watchdog whatever the decode schedule (sched 1 or 2, tree or counter barrier); it ends with
// the pool's counter barrier, which sched 2's flag-tree epochs never touch. The decode touched-token mask is 128 bits in both
// schedules (CE_MAX_T 128). Internal names of the prefill job type: PrefillPlan / PFS_* (integrate2 already uses PfPlan for its
// in-kernel prefetch plan and PF_* for its profiling counters).
#include <immintrin.h>
#include <x86intrin.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <pthread.h>
#include <sched.h>
#include <time.h>
#include <cpuid.h>
#include <climits>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#include "cpuexp_mbox.h"
#include "cpuexp_pf.h"

// C ABI structures (global scope so the extern "C" entry points keep external linkage)
struct CeCfg {      // mirrored by the Python ctypes structure (all int32 / float32 / int64 fields, keep order)
    int32_t H, I, max_T, max_rows;
    int32_t prec;           // 1 = int8, 2 = hi/lo two-pass int8, 3 = per job: hi/lo if max rows per expert <= hilo_max_m, else int8
    int32_t rank;           // for log lines
    int32_t ks_gu, ks_d;    // sched 1: 0 = auto
    int32_t log_s;          // periodic stats line every log_s seconds (0 = off)
    int32_t pfd;            // sched 1: software prefetch distance (k-tiles)
    int32_t mwaitx;         // 1 = use MWAITX when the CPU has it
    int32_t mwait_hint;     // MWAITX EAX hint: 0xF0 = stay in C0 (default), 0x00 = C1 (same ~0.4 us wake on the tested Threadripper PRO 9995WX)
    int64_t spin_ns;        // workers stay in MWAITX this long after the last job, then futex
    int64_t lead_short_ns;  // leader MWAITX timeout while active
    int64_t lead_long_ns;   // leader MWAITX timeout when idle (> spin_ns)
    int64_t wd_claim_ns;    // watchdog: rescue a ready job nobody claimed for this long
    int64_t wd_run_ns;      // watchdog: rescue a claimed job still unfinished after this long
    int64_t wd_poll_ns;     // watchdog poll period
    // ---- integrate2 ----
    int32_t sched;          // 1 = integrate job (5 phases, counter barriers), 2 = balanced split + merged down + tree barrier
    int32_t prof_every;     // profiling summary line every N jobs (0 = profiling off)
    int32_t pf_lines;       // sched 2: lines a thread prefetches per barrier wait (0 = off)
    int32_t hilo_max_m;     // prec 3: hi/lo while every expert has <= this many rows
    int32_t g1;             // sched 2: bands (128 columns) per gate/up work group, 1..9
    int32_t g3;             // sched 2: 0 = merged down + output per H band; > 0 = bands per down group (K-split + phase 4)
    int32_t kch_kb;         // sched 2: weight bytes (KiB) per compute chunk; the next chunk is prefetched row-wise meanwhile
    int32_t barrier;        // sched 2: 2 = flag tree, 1 = counter barrier (A/B)
    int64_t reserved[4];
};

struct CeExpertDesc {
    const uint16_t *g_tr, *u_tr, *d_tr;                       // trellis rows (pinned host RAM); NULL = not host-resident
    const uint16_t *g_suh, *g_svh, *u_suh, *u_svh, *d_suh, *d_svh;   // fp16 host copies
};

namespace {

constexpr uint32_t MUL1 = 0x83DCD12Du;
constexpr int BITS = 3;
constexpr int TILE_U16 = 16 * BITS;      // 48 uint16 per 16x16 tile
constexpr int NWORDS = 256 * BITS / 32;  // 24
constexpr float HADS = 0.08838834764831845f;
constexpr int MAXT = 256;                // pool threads

// ---- multishift tables (bits = 3), derived from the exllamav3 dq() bit layout + tensor-core tile permutation -------------
alignas(64) int32_t MS_IDX[8][16];
alignas(64) uint8_t MS_CTL[16][64];

int tc_perm(int i) {  // sequence index -> r*16+c
    int t = i / 8, j = i % 8;
    int r0 = (t % 4) * 2, c0 = t / 4;
    int rr[4] = {r0, r0 + 1, r0 + 8, r0 + 9};
    return rr[j % 4] * 16 + (j < 4 ? c0 : c0 + 8);
}

bool build_tables() {
    for (int a = 0; a < 4; ++a)
        for (int h = 0; h < 2; ++h)
            for (int i = 0; i < 8; ++i) {
                const int t = 4 * i + a, p0 = 8 * t + 4 * h;
                if (tc_perm(p0) != (2 * a) * 16 + i + 8 * h) return false;
                const int b00 = (p0 * BITS + BITS - 16 + 256 * BITS) % (256 * BITS), w = b00 / 32;
                MS_IDX[a * 2 + h][2 * i] = (w + 1) % NWORDS;
                MS_IDX[a * 2 + h][2 * i + 1] = w;
                for (int ps = 0; ps < 2; ++ps)
                    for (int d = 0; d < 2; ++d) {
                        const int p = p0 + 2 * ps + d;
                        if (tc_perm(p) != (2 * a + 8 * ps + d) * 16 + i + 8 * h) return false;
                        const int b0 = (p * BITS + BITS - 16 + 256 * BITS) % (256 * BITS);
                        const int off = (b0 - 32 * w + 256 * BITS) % (256 * BITS);
                        if (off > 48) return false;
                        uint8_t* c = &MS_CTL[(a * 2 + h) * 2 + ps][8 * i + 4 * d];
                        c[0] = (uint8_t)(48 - off); c[1] = (uint8_t)(56 - off); c[2] = 0; c[3] = 0;
                    }
            }
    return true;
}

// reference: the 16-bit trellis state of sequence position p of a tile (exllamav3 bit stream, cyclic), used by the self-test
uint32_t ref_state(const uint16_t* tile, int p) {
    const int nbits = 256 * BITS;
    uint32_t s = 0;
    for (int j = 0; j < 16; ++j) {
        int b = ((p * BITS + BITS - 16 + j) % nbits + nbits) % nbits;
        int w = b / 32, bit = 31 - (b % 32);
        uint32_t word = (uint32_t)tile[2 * w] | ((uint32_t)tile[2 * w + 1] << 16);
        s = (s << 1) | ((word >> bit) & 1u);
    }
    return s;
}

float K_INV, C0;  // codebook scale; mean(GPU fp16 decode - affine decode) over the 65536 states

void init_consts() {
    K_INV = _cvtsh_ss(0x1eee);
    const float kb = _cvtsh_ss(0xc931);
    double acc = 0;
    for (uint32_t s = 0; s < 65536; ++s) {
        uint32_t p = s * MUL1;
        int bs = (p & 0xff) + ((p >> 8) & 0xff) + ((p >> 16) & 0xff) + (p >> 24);
        float gpu = _cvtsh_ss(_cvtss_sh(std::fma(1024.0f + bs, K_INV, kb), 0));
        acc += (double)gpu - ((double)bs - 510.0) * K_INV;
    }
    C0 = (float)(acc / 65536.0);
}

// ---- vector helpers ------------------------------------------------------------------------------------------------------
inline void had128(float* v) {  // in place, unnormalized Sylvester butterfly over 128 floats
    __m512 r[8];
    for (int i = 0; i < 8; ++i) r[i] = _mm512_loadu_ps(v + 16 * i);
    for (int i = 0; i < 8; ++i) {
        __m512 x = r[i], t;
        t = _mm512_permute_ps(x, 0xB1); x = _mm512_mask_sub_ps(_mm512_add_ps(x, t), 0xAAAA, t, x);
        t = _mm512_permute_ps(x, 0x4E); x = _mm512_mask_sub_ps(_mm512_add_ps(x, t), 0xCCCC, t, x);
        t = _mm512_shuffle_f32x4(x, x, 0xB1); x = _mm512_mask_sub_ps(_mm512_add_ps(x, t), 0xF0F0, t, x);
        t = _mm512_shuffle_f32x4(x, x, 0x4E); x = _mm512_mask_sub_ps(_mm512_add_ps(x, t), 0xFF00, t, x);
        r[i] = x;
    }
    for (int w = 1; w < 8; w *= 2)
        for (int b = 0; b < 8; b += 2 * w)
            for (int i = 0; i < w; ++i) {
                __m512 a = r[b + i], c = r[b + w + i];
                r[b + i] = _mm512_add_ps(a, c);
                r[b + w + i] = _mm512_sub_ps(a, c);
            }
    for (int i = 0; i < 8; ++i) _mm512_storeu_ps(v + 16 * i, r[i]);
}

inline __m512 exp512(__m512 x) {  // Cephes-style, ~1 ulp
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.3f)), _mm512_set1_ps(88.3f));
    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 p = _mm512_set1_ps(1.9875691500E-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507E-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073E-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894E-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459E-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201E-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    return _mm512_scalef_ps(p, n);
}

inline __m512 cvt_h16(const uint16_t* p) { return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)p)); }

// int8 quantization of one transformed 128-block -> splat int32 (x8 replicated x4); returns scale q and sum of x8.
inline void quant_block(const float* v, int32_t* splat, float& q, int32_t& sum) {
    __m512 r[8], amax = _mm512_setzero_ps();
    for (int i = 0; i < 8; ++i) { r[i] = _mm512_loadu_ps(v + 16 * i); amax = _mm512_max_ps(amax, _mm512_abs_ps(r[i])); }
    float am = _mm512_reduce_max_ps(amax);
    q = am > 0.f ? am / 127.f : 1.f;
    const __m512 rq = _mm512_set1_ps(am > 0.f ? 127.f / am : 1.f);
    __m512i s = _mm512_setzero_si512();
    const __m512i lo = _mm512_set1_epi32(-127), hi = _mm512_set1_epi32(127), m8 = _mm512_set1_epi32(0xff),
                  rep = _mm512_set1_epi32(0x01010101);
    for (int i = 0; i < 8; ++i) {
        __m512i x = _mm512_cvtps_epi32(_mm512_mul_ps(r[i], rq));
        x = _mm512_min_epi32(hi, _mm512_max_epi32(lo, x));
        s = _mm512_add_epi32(s, x);
        _mm512_storeu_si512(splat + 16 * i, _mm512_mullo_epi32(_mm512_and_si512(x, m8), rep));
    }
    sum = _mm512_reduce_add_epi32(s);
}

// hi/lo two-pass quantization: x ~ q0 * x8_0 + q1 * x8_1, the second pass quantizes the residual of the first.
inline void quant_block_hilo(const float* v, int32_t* splat0, int32_t* splat1, float& q0, float& q1, int32_t& sum0, int32_t& sum1) {
    __m512 r[8], amax = _mm512_setzero_ps();
    for (int i = 0; i < 8; ++i) { r[i] = _mm512_loadu_ps(v + 16 * i); amax = _mm512_max_ps(amax, _mm512_abs_ps(r[i])); }
    const float am = _mm512_reduce_max_ps(amax);
    q0 = am > 0.f ? am / 127.f : 1.f;
    const __m512 rq0 = _mm512_set1_ps(am > 0.f ? 127.f / am : 1.f), vq0 = _mm512_set1_ps(q0);
    const __m512i lo = _mm512_set1_epi32(-127), hi = _mm512_set1_epi32(127), m8 = _mm512_set1_epi32(0xff),
                  rep = _mm512_set1_epi32(0x01010101);
    __m512i s0 = _mm512_setzero_si512(), s1 = _mm512_setzero_si512();
    __m512 res[8], amax1 = _mm512_setzero_ps();
    for (int i = 0; i < 8; ++i) {
        __m512i x = _mm512_cvtps_epi32(_mm512_mul_ps(r[i], rq0));
        x = _mm512_min_epi32(hi, _mm512_max_epi32(lo, x));
        s0 = _mm512_add_epi32(s0, x);
        _mm512_storeu_si512(splat0 + 16 * i, _mm512_mullo_epi32(_mm512_and_si512(x, m8), rep));
        res[i] = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(x), vq0, r[i]);
        amax1 = _mm512_max_ps(amax1, _mm512_abs_ps(res[i]));
    }
    const float am1 = _mm512_reduce_max_ps(amax1);
    q1 = am1 > 0.f ? am1 / 127.f : 1.f;
    const __m512 rq1 = _mm512_set1_ps(am1 > 0.f ? 127.f / am1 : 1.f);
    for (int i = 0; i < 8; ++i) {
        __m512i x = _mm512_cvtps_epi32(_mm512_mul_ps(res[i], rq1));
        x = _mm512_min_epi32(hi, _mm512_max_epi32(lo, x));
        s1 = _mm512_add_epi32(s1, x);
        _mm512_storeu_si512(splat1 + 16 * i, _mm512_mullo_epi32(_mm512_and_si512(x, m8), rep));
    }
    sum0 = _mm512_reduce_add_epi32(s0);
    sum1 = _mm512_reduce_add_epi32(s1);
}

// ---- GEMV band kernel (multishift) ------------------------------------------------------------------------------------
struct Lin {
    const uint16_t* trellis;  // [K/16][N/16][48] native, or band8 layout
    const uint16_t* suh;      // fp16 [K]
    const uint16_t* svh;      // fp16 [N]
    int32_t K, N, layout, _pad;  // layout 0 = native, 1 = band8 (tile (kt,nt) at ((nt/8)*KT + kt)*8 + nt%8)
};

inline const uint16_t* tile_ptr(const Lin& L, int kt, int nt) {
    const int KT = L.K >> 4, NT = L.N >> 4;
    size_t idx = L.layout ? ((size_t)(nt >> 3) * KT + kt) * 8 + (nt & 7) : (size_t)kt * NT + nt;
    return L.trellis + idx * TILE_U16;
}

int g_pfd = 8;  // sched 1: software prefetch distance in k-tiles

// sched 1 (integrate kernel, unchanged). One work item: tiles [nt0, nt0+8) x k-blocks [kb0, kb1), M rows; writes
// yout[mm][nt0*16 .. +128) (fp32, overwritten). Accumulator lanes = (column i, row parity) pairs, folded once per band.
template <int M, int B, bool HOIST>
void gemv_band_ms(const Lin& L, int nt0, int kb0, int kb1, const int32_t* const* splat, const float* const* q, float* const* yout) {
    const __m512i mulv = _mm512_set1_epi32((int)MUL1);
    const __mmask64 keep = 0x3333333333333333ull;
    const int pfd = g_pfd, KT = L.K >> 4;
    for (int sb = 0; sb < 8; sb += B) {
        alignas(64) float yacc[M][B][2][16];
        for (int mm = 0; mm < M; ++mm)
            for (int bi = 0; bi < B; ++bi) { _mm512_store_ps(yacc[mm][bi][0], _mm512_setzero_ps()); _mm512_store_ps(yacc[mm][bi][1], _mm512_setzero_ps()); }
        for (int kb = kb0; kb < kb1; ++kb) {
            __m512i acc[M][B][2];
            for (int mm = 0; mm < M; ++mm)
                for (int bi = 0; bi < B; ++bi) acc[mm][bi][0] = acc[mm][bi][1] = _mm512_setzero_si512();
            for (int k8 = 0; k8 < 8; ++k8) {
                const int kt = kb * 8 + k8;
                if (pfd > 0 && kt + pfd < KT && sb == 0) {
                    const char* pf = (const char*)tile_ptr(L, kt + pfd, nt0);
                    for (int o = 0; o < 8 * 96 + 64; o += 64) _mm_prefetch(pf + o, _MM_HINT_T0);
                }
                __m512i act[HOIST ? M : 1][8];
                if constexpr (HOIST) {
#pragma GCC unroll 8
                    for (int mm = 0; mm < M; ++mm)
#pragma GCC unroll 8
                        for (int j = 0; j < 8; ++j) {
                            int64_t xx; memcpy(&xx, splat[mm] + kt * 16 + 2 * (j >> 1) + 8 * (j & 1), 8);
                            act[mm][j] = _mm512_set1_epi64(xx);
                        }
                }
#pragma GCC unroll 8
                for (int bi = 0; bi < B; ++bi) {
                    const uint16_t* t = tile_ptr(L, kt, nt0 + sb + bi);
                    const __m512i p0 = _mm512_loadu_si512(t);
                    const __m512i p1 = _mm512_maskz_loadu_epi32(0x00FF, t + 32);
#pragma GCC unroll 8
                    for (int ah = 0; ah < 8; ++ah) {
                        const __m512i S = _mm512_permutex2var_epi32(p0, _mm512_load_si512(MS_IDX[ah]), p1);
#pragma GCC unroll 2
                        for (int ps = 0; ps < 2; ++ps) {
                            const __m512i st = _mm512_maskz_multishift_epi64_epi8(keep, _mm512_load_si512(MS_CTL[ah * 2 + ps]), S);
                            const __m512i pr = _mm512_mullo_epi32(st, mulv);
#pragma GCC unroll 8
                            for (int mm = 0; mm < M; ++mm) {
                                __m512i av;
                                if constexpr (HOIST) av = act[mm][(ah >> 1) * 2 + ps];
                                else { int64_t xx; memcpy(&xx, splat[mm] + kt * 16 + 2 * (ah >> 1) + 8 * ps, 8); av = _mm512_set1_epi64(xx); }
                                acc[mm][bi][ah & 1] = _mm512_dpbusd_epi32(acc[mm][bi][ah & 1], pr, av);
                            }
                        }
                    }
                }
            }
            for (int mm = 0; mm < M; ++mm) {
                const __m512 qq = _mm512_set1_ps(q[mm][kb]);
                for (int bi = 0; bi < B; ++bi)
                    for (int h = 0; h < 2; ++h)
                        _mm512_store_ps(yacc[mm][bi][h], _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[mm][bi][h]), qq, _mm512_load_ps(yacc[mm][bi][h])));
            }
        }
        const __m512i even = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
        for (int mm = 0; mm < M; ++mm)
            for (int bi = 0; bi < B; ++bi) {
                __m512 a0 = _mm512_load_ps(yacc[mm][bi][0]), a1 = _mm512_load_ps(yacc[mm][bi][1]);
                a0 = _mm512_add_ps(a0, _mm512_permute_ps(a0, 0xB1));
                a1 = _mm512_add_ps(a1, _mm512_permute_ps(a1, 0xB1));
                _mm512_storeu_ps(yout[mm] + (nt0 + sb + bi) * 16, _mm512_permutex2var_ps(a0, even, a1));
            }
    }
}

// rows -> chunks of the instantiated M values; all chunks of one item run back to back (weights then hit L1/L2)
void gemv_item(const Lin& L, int nt0, int kb0, int kb1, int m, const int32_t* const* splat, const float* const* q, float* const* yout) {
    int r = 0;
    while (r < m) {
        const int left = m - r;
        if (left >= 8)      { gemv_band_ms<8, 1, false>(L, nt0, kb0, kb1, splat + r, q + r, yout + r); r += 8; }
        else if (left >= 4) { gemv_band_ms<4, 2, false>(L, nt0, kb0, kb1, splat + r, q + r, yout + r); r += 4; }
        else if (left == 3) { gemv_band_ms<3, 2, false>(L, nt0, kb0, kb1, splat + r, q + r, yout + r); r += 3; }
        else if (left == 2) { gemv_band_ms<2, 4, true>(L, nt0, kb0, kb1, splat + r, q + r, yout + r); r += 2; }
        else                { gemv_band_ms<1, 8, true>(L, nt0, kb0, kb1, splat + r, q + r, yout + r); r += 1; }
    }
}

// ---- weight-line streams for software prefetch (sched 2) ------------------------------------------------------------------
// The 64-byte lines of bands [b0, b1) x k-tiles [kt0, kt1) of one linear, in memory order: native layout = one contiguous
// segment of (b1-b0)*768 bytes per k-tile row; band8 layout = one contiguous run of (kt1-kt0)*768 bytes per band.
struct SegSpec {
    const Lin* L = nullptr;
    int b0 = 0, b1 = 0, kt0 = 0, kt1 = 0;
};

struct SegLines {
    SegSpec s;
    int outer = 0, outer_end = 0;
    const char* cur = nullptr;
    const char* end = nullptr;
    void open_outer() {
        while (outer < outer_end) {
            const char *a, *b;
            if (s.L->layout == 0) {
                a = (const char*)tile_ptr(*s.L, outer, s.b0 * 8);
                b = a + (size_t)(s.b1 - s.b0) * 768;
            } else {
                a = (const char*)tile_ptr(*s.L, s.kt0, outer * 8);
                b = a + (size_t)(s.kt1 - s.kt0) * 768;
            }
            cur = (const char*)((uintptr_t)a & ~(uintptr_t)63);
            end = b;
            if (cur < end) return;
            ++outer;
        }
        cur = end = nullptr;
    }
    void init(const SegSpec& sp) {
        s = sp;
        if (!s.L || s.b1 <= s.b0 || s.kt1 <= s.kt0) { outer = outer_end = 0; cur = end = nullptr; return; }
        if (s.L->layout == 0) { outer = s.kt0; outer_end = s.kt1; } else { outer = s.b0; outer_end = s.b1; }
        open_outer();
    }
    bool has() const { return cur != nullptr; }
};

// something to do while spinning in a barrier (prefetch weight lines of the next phase)
struct WaitWork {
    virtual int step() = 0;   // issue a few prefetches; 0 = nothing left
    virtual ~WaitWork() = default;
};

// One thread's weight-line stream for one phase, in the order its GEMVs consume the weights (pieces from next_spec()): the
// barrier wait before the phase walks it (step(), a few lines per poll, up to `budget` lines into L2), so a thread that arrives
// early has the start of its next phase's weights on chip when the barrier opens. The GEMVs themselves prefetch inline (PfPlan).
struct PfStream : WaitWork {
    SegLines cur;
    int budget = 0;
    int64_t issued = 0;
    bool done = false;
    virtual bool next_spec(SegSpec& sp) = 0;
    inline int issue(int n) {
        int k = 0;
        while (k < n) {
            if (!cur.cur) {
                if (done) break;
                SegSpec sp;
                if (!next_spec(sp)) { done = true; break; }
                cur.init(sp);
                continue;
            }
            _mm_prefetch(cur.cur, _MM_HINT_T1);   // barrier waits: into L2 (the lead may exceed L1)
            cur.cur += 64; ++k;
            if (cur.cur >= cur.end) { ++cur.outer; cur.open_outer(); }
        }
        issued += k;
        return k;
    }
    int step() override {
        if (budget <= 0) return 0;
        const int k = issue(std::min(4, budget));
        budget -= k;
        return k;
    }
};

// In-kernel prefetch of sched 2 (inline address arithmetic only: an out-of-line call per k-tile would spill every live zmm
// register -- the first v2 cut lost 2x in phase 1 that way). mode 1 (one band): the band's 768 bytes d k-tiles ahead, as sched 1,
// continuing into the thread's next piece (nL...) at the end of this one. mode 2 (band groups, native layout): band pass b of
// chunk c prefetches its share of the next chunk's rows in row-major order -- 12 lines per k-tile step, so the nb passes of a
// chunk together cover the next chunk's rows exactly once and DRAM sees whole rows.
struct PfPlan {
    int mode = 0;            // 0 none, 1 band distance, 2 group rows
    int d = 8;               // mode 1: distance in k-tiles
    const Lin* nL = nullptr; int n_nt0 = 0, n_kt0 = 0, n_kt1 = 0;   // mode 1: next piece
    const Lin* rL = nullptr; int r_b0 = 0, r_nb = 1, r_row0 = 0, r_nrows = 0, r_base = 0;   // mode 2: target rows, line base
};

int g_pf_hint = 1;   // barrier-wait stream hint is T1; kept for the cfg ABI (reserved[1])

// sched 2 kernel: the sched-1 loop structure exactly (k-blocks of 8 k-tiles with a constant inner trip count -- work is split at
// k-block granularity so every range is whole k-blocks), on k-blocks [kb0, kb1); ACC = accumulate into yout instead of
// overwriting; output column c of the band lands at yout[mm][nt0*16 + c - ycol0]. PFM (template, no runtime mode checks in the
// loop): 1 = the band's 768 bytes pd k-tiles ahead inside this range (sched 1's prefetch), 2 = band-group rows (see PfPlan).
template <int M, int B, bool HOIST, bool ACC, int PFM>
void gemv_band_v2(const Lin& L, int nt0, int kb0, int kb1, const int32_t* const* splat, const float* const* q, float* const* yout, int ycol0,
                  const PfPlan* pp) {
    const __m512i mulv = _mm512_set1_epi32((int)MUL1);
    const __mmask64 keep = 0x3333333333333333ull;
    const int pd = pp ? pp->d : 0, kt1 = kb1 * 8;
    for (int sb = 0; sb < 8; sb += B) {
        alignas(64) float yacc[M][B][2][16];
        for (int mm = 0; mm < M; ++mm)
            for (int bi = 0; bi < B; ++bi) { _mm512_store_ps(yacc[mm][bi][0], _mm512_setzero_ps()); _mm512_store_ps(yacc[mm][bi][1], _mm512_setzero_ps()); }
        const bool pfa = PFM != 0 && sb == 0 && pp != nullptr;
        int prow = 0, poff = 0, prowl = 12;   // mode 2: line cursor in the target rows (incremental, no division in the loop)
        if constexpr (PFM == 2) {
            if (pfa) { prowl = pp->r_nb * 12; prow = pp->r_base / prowl; poff = pp->r_base - prow * prowl; }
        }
        for (int kb = kb0; kb < kb1; ++kb) {
            __m512i acc[M][B][2];
            for (int mm = 0; mm < M; ++mm)
                for (int bi = 0; bi < B; ++bi) acc[mm][bi][0] = acc[mm][bi][1] = _mm512_setzero_si512();
            for (int k8 = 0; k8 < 8; ++k8) {
                const int kt = kb * 8 + k8;
                if constexpr (PFM == 1) {
                    if (pfa && kt + pd < kt1) {
                        const char* pf = (const char*)tile_ptr(L, kt + pd, nt0);
                        for (int o = 0; o < 8 * 96 + 64; o += 64) _mm_prefetch(pf + o, _MM_HINT_T0);
                    }
                } else if constexpr (PFM == 2) {
                    if (pfa && prow < pp->r_nrows) {
                        const char* pf = (const char*)tile_ptr(*pp->rL, pp->r_row0 + prow, pp->r_b0 * 8) + (size_t)poff * 64;
                        // T0 (as mode 1): tried T1 for chunks larger than L1 -> 1.2-1.9x slower phase 1 (CPU-only bench)
                        for (int o = 0; o < 12 * 64; o += 64) _mm_prefetch(pf + o, _MM_HINT_T0);
                        poff += 12;
                        if (poff >= prowl) { poff -= prowl; ++prow; }
                    }
                }
                __m512i act[HOIST ? M : 1][8];
                if constexpr (HOIST) {
#pragma GCC unroll 8
                    for (int mm = 0; mm < M; ++mm)
#pragma GCC unroll 8
                        for (int j = 0; j < 8; ++j) {
                            int64_t xx; memcpy(&xx, splat[mm] + kt * 16 + 2 * (j >> 1) + 8 * (j & 1), 8);
                            act[mm][j] = _mm512_set1_epi64(xx);
                        }
                }
#pragma GCC unroll 8
                for (int bi = 0; bi < B; ++bi) {
                    const uint16_t* t = tile_ptr(L, kt, nt0 + sb + bi);
                    const __m512i p0 = _mm512_loadu_si512(t);
                    const __m512i p1 = _mm512_maskz_loadu_epi32(0x00FF, t + 32);
#pragma GCC unroll 8
                    for (int ah = 0; ah < 8; ++ah) {
                        const __m512i S = _mm512_permutex2var_epi32(p0, _mm512_load_si512(MS_IDX[ah]), p1);
#pragma GCC unroll 2
                        for (int ps = 0; ps < 2; ++ps) {
                            const __m512i st = _mm512_maskz_multishift_epi64_epi8(keep, _mm512_load_si512(MS_CTL[ah * 2 + ps]), S);
                            const __m512i pr = _mm512_mullo_epi32(st, mulv);
#pragma GCC unroll 8
                            for (int mm = 0; mm < M; ++mm) {
                                __m512i av;
                                if constexpr (HOIST) av = act[mm][(ah >> 1) * 2 + ps];
                                else { int64_t xx; memcpy(&xx, splat[mm] + kt * 16 + 2 * (ah >> 1) + 8 * ps, 8); av = _mm512_set1_epi64(xx); }
                                acc[mm][bi][ah & 1] = _mm512_dpbusd_epi32(acc[mm][bi][ah & 1], pr, av);
                            }
                        }
                    }
                }
            }
            for (int mm = 0; mm < M; ++mm) {
                const __m512 qq = _mm512_set1_ps(q[mm][kb]);
                for (int bi = 0; bi < B; ++bi)
                    for (int h = 0; h < 2; ++h)
                        _mm512_store_ps(yacc[mm][bi][h], _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[mm][bi][h]), qq, _mm512_load_ps(yacc[mm][bi][h])));
            }
        }
        const __m512i even = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
        for (int mm = 0; mm < M; ++mm)
            for (int bi = 0; bi < B; ++bi) {
                __m512 a0 = _mm512_load_ps(yacc[mm][bi][0]), a1 = _mm512_load_ps(yacc[mm][bi][1]);
                a0 = _mm512_add_ps(a0, _mm512_permute_ps(a0, 0xB1));
                a1 = _mm512_add_ps(a1, _mm512_permute_ps(a1, 0xB1));
                float* dst = yout[mm] + (nt0 + sb + bi) * 16 - ycol0;
                __m512 v = _mm512_permutex2var_ps(a0, even, a1);
                if constexpr (ACC) v = _mm512_add_ps(v, _mm512_loadu_ps(dst));
                _mm512_storeu_ps(dst, v);
            }
    }
}

template <bool ACC, int PFM>
void gemv_item_v2m(const Lin& L, int nt0, int kb0, int kb1, int m, const int32_t* const* splat, const float* const* q, float* const* yout, int ycol0,
                   const PfPlan* pf) {
    int r = 0;
    while (r < m) {
        const int left = m - r;
        // every row chunk prefetches (as sched 1): later chunks re-read the tiles from L2, the prefetch brings them back to L1
        // ahead of use; mode 2 (group rows, DRAM-bound streaming) only once
        const PfPlan* p = (r == 0 || PFM == 1) ? pf : nullptr;
        if (left >= 8)      { gemv_band_v2<8, 1, false, ACC, PFM>(L, nt0, kb0, kb1, splat + r, q + r, yout + r, ycol0, p); r += 8; }
        else if (left >= 4) { gemv_band_v2<4, 2, false, ACC, PFM>(L, nt0, kb0, kb1, splat + r, q + r, yout + r, ycol0, p); r += 4; }
        else if (left == 3) { gemv_band_v2<3, 2, false, ACC, PFM>(L, nt0, kb0, kb1, splat + r, q + r, yout + r, ycol0, p); r += 3; }
        else if (left == 2) { gemv_band_v2<2, 4, true, ACC, PFM>(L, nt0, kb0, kb1, splat + r, q + r, yout + r, ycol0, p); r += 2; }
        else                { gemv_band_v2<1, 8, true, ACC, PFM>(L, nt0, kb0, kb1, splat + r, q + r, yout + r, ycol0, p); r += 1; }
    }
}

template <bool ACC>
void gemv_item_v2(const Lin& L, int nt0, int kb0, int kb1, int m, const int32_t* const* splat, const float* const* q, float* const* yout, int ycol0,
                  const PfPlan* pf) {
    const int mode = pf ? pf->mode : 0;
    if (mode == 1) gemv_item_v2m<ACC, 1>(L, nt0, kb0, kb1, m, splat, q, yout, ycol0, pf);
    else if (mode == 2) gemv_item_v2m<ACC, 2>(L, nt0, kb0, kb1, m, splat, q, yout, ycol0, pf);
    else gemv_item_v2m<ACC, 0>(L, nt0, kb0, kb1, m, splat, q, yout, ycol0, nullptr);
}

int g_kch_kb = 24;   // sched 2: weight KiB per compute chunk of a multi-band group
int g_pfd2 = 8;      // sched 2: one-band prefetch distance (k-tiles)

inline int group_kchb(int nb) { return std::max(1, std::min(8, (g_kch_kb * 1024) / (nb * 768 * 8))); }   // k-blocks per chunk

// The thread's next piece after this one (prefetch continuation); L == nullptr: none. Ranges in k-tiles (multiples of 8).
struct NextPiece { const Lin* L = nullptr; int b0 = 0, b1 = 0, kt0 = 0, kt1 = 0; };

// sched 2: bands [b0, b1) of one linear over k-tiles [kt0, kt1) (whole k-blocks), m rows. One band (or band8 layout): a single
// pass per band in memory order, prefetch pd k-tiles ahead, the first pd k-tiles requested up front. Several bands (native
// layout): chunks of ~g_kch_kb KiB; inside a chunk the bands run one after another from L1/L2 while each band pass prefetches its
// share of the next chunk's rows (or of the next piece's first rows). First chunk overwrites the output columns, later ones add.
void gemv_group(const Lin& L, int b0, int b1, int kt0, int kt1, int m, const int32_t* const* sp, const float* const* q,
                float* const* y, int ycol0, const NextPiece& nx, bool pf_on) {
    const int nb = b1 - b0;
    if (nb <= 0 || kt1 <= kt0 || m <= 0) return;
    const int kb0 = kt0 >> 3, kb1 = kt1 >> 3;
    if (nb == 1 || L.layout != 0) {
        for (int b = b0; b < b1; ++b) {
            PfPlan pp;
            pp.mode = pf_on ? 1 : 0;
            pp.d = g_pfd2;
            if (pf_on) {   // start of the range: what the in-loop prefetch (pd ahead) never covers
                const int n0 = std::min(kt1, kt0 + g_pfd2);
                for (int kt = kt0; kt < n0; ++kt) {
                    const char* pf = (const char*)tile_ptr(L, kt, b * 8);
                    for (int o = 0; o < 8 * 96 + 64; o += 64) _mm_prefetch(pf + o, _MM_HINT_T0);
                }
            }
            gemv_item_v2<false>(L, b * 8, kb0, kb1, m, sp, q, y, ycol0, pf_on ? &pp : nullptr);
        }
        (void)nx;
        return;
    }
    const int kchb = group_kchb(nb);
    for (int c0 = kb0; c0 < kb1;) {
        const int c1 = std::min(kb1, c0 + kchb);
        const int n0 = c1, n1 = std::min(kb1, c1 + kchb);   // next chunk (k-blocks, this piece)
        for (int b = b0; b < b1; ++b) {
            PfPlan pp;
            if (pf_on && n0 < n1) {
                pp.mode = 2; pp.rL = &L; pp.r_b0 = b0; pp.r_nb = nb; pp.r_row0 = n0 * 8; pp.r_nrows = (n1 - n0) * 8;
                pp.r_base = (b - b0) * (c1 - c0) * 8 * 12;
            } else if (pf_on && nx.L && nx.L->layout == 0 && nx.b1 > nx.b0) {   // last chunk: the next piece's first rows
                const int nnb = nx.b1 - nx.b0;
                pp.mode = 2; pp.rL = nx.L; pp.r_b0 = nx.b0; pp.r_nb = nnb; pp.r_row0 = nx.kt0;
                pp.r_nrows = std::min(nx.kt1 - nx.kt0, nnb == 1 ? g_pfd2 : group_kchb(nnb) * 8); pp.r_base = (b - b0) * (c1 - c0) * 8 * 12;
            }
            if (c0 == kb0) gemv_item_v2<false>(L, b * 8, c0, c1, m, sp, q, y, ycol0, pp.mode ? &pp : nullptr);
            else gemv_item_v2<true>(L, b * 8, c0, c1, m, sp, q, y, ycol0, pp.mode ? &pp : nullptr);
        }
        c0 = c1;
    }
}

inline uint64_t now_ns() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + t.tv_nsec; }
inline uint64_t realtime_ns() { timespec t; clock_gettime(CLOCK_REALTIME, &t); return (uint64_t)t.tv_sec * 1000000000ull + t.tv_nsec; }
// t happened more than lim ns before now (false when t is newer than now: another thread stamped it after we read the clock)
inline bool older_than(uint64_t now, uint64_t t, uint64_t lim) { return now > t && now - t > lim; }
inline void sleep_ns(long ns) { timespec d{ns / 1000000000L, ns % 1000000000L}; nanosleep(&d, nullptr); }

bool g_has_mwaitx = false;
unsigned g_mwait_hint = 0xF0u;
double g_tsc_per_ns = 2.5;

bool cpu_has_mwaitx() {
    unsigned a, b, c, d;
    if (!__get_cpuid(0x80000001u, &a, &b, &c, &d)) return false;
    return (c >> 29) & 1u;  // Fn8000_0001_ECX[MwaitExtended]
}

void calibrate_tsc() {
    uint64_t t0 = now_ns(), c0 = __rdtsc();
    while (now_ns() - t0 < 2000000ull) _mm_pause();
    uint64_t t1 = now_ns(), c1 = __rdtsc();
    g_tsc_per_ns = (double)(c1 - c0) / (double)(t1 - t0);
}

// raw futex on an atomic<int> (lock-free, int-sized): bounded wait (a lost wake-up costs <= timeout, never a deadlock)
inline void futex_wait_int(std::atomic<int>* a, int expected, long timeout_ns) {
    timespec ts{timeout_ns / 1000000000L, timeout_ns % 1000000000L};
    syscall(SYS_futex, reinterpret_cast<int*>(a), FUTEX_WAIT_PRIVATE, expected, &ts, nullptr, 0);
}
inline void futex_wake_all(std::atomic<int>* a) { syscall(SYS_futex, reinterpret_cast<int*>(a), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0); }
static_assert(sizeof(std::atomic<int>) == sizeof(int), "futex on atomic<int>");

__attribute__((target("mwaitx"))) inline void mwaitx_wait(const void* addr, uint32_t tsc) {
    _mm_monitorx(const_cast<void*>(addr), 0, 0);
    _mm_mwaitx(2u, g_mwait_hint, tsc);  // ECX bit 1: timer enable; EAX hint (0xF0: stay in C0)
}
__attribute__((target("mwaitx"))) inline void monitorx_arm(const void* addr) { _mm_monitorx(const_cast<void*>(addr), 0, 0); }
__attribute__((target("mwaitx"))) inline void mwaitx_only(uint32_t tsc) { _mm_mwaitx(2u, g_mwait_hint, tsc); }

// ---- thread pool ---------------------------------------------------------------------------------------------------------
struct alignas(64) PadAtomic { std::atomic<int> v{0}; char pad[60]; };
struct alignas(64) PadAtomic64 { std::atomic<uint64_t> v{0}; char pad[56]; };
struct alignas(64) PadU32 { std::atomic<uint32_t> v{0}; char pad[60]; };
struct alignas(64) PadEp { uint32_t v = 0; char pad[60]; };

struct Pool;
using JobFn = void (*)(Pool&, int tid, void* ctx);

struct WaitCfg {
    uint64_t spin_ns = 50000000ull;   // active-wait window after the last job (then futex)
    uint32_t mwait_tsc = 2500;        // worker MWAITX timeout while active (~1 us)
};

struct Pool {
    int n = 1;
    std::vector<std::thread> th;
    PadAtomic gen, quit, bar_count, bar_gen, sleepers;
    JobFn fn = nullptr;
    void* ctx = nullptr;
    PadAtomic next[8];
    int ngroups = 1;
    std::vector<int> tgrp, gsize, gfirst;
    std::vector<std::vector<int>> gmembers;
    PadAtomic gcount[32];
    WaitCfg wc;
    PadAtomic64 last_active;
    // flag-tree barrier (sched 2)
    int tree = 1;
    PadU32 tb_arr[MAXT];
    PadU32 tb_grp[32];
    PadU32 tb_rel;
    PadEp tb_ep[MAXT];

    void barrier(int tid) {
        const int g = bar_gen.v.load(std::memory_order_acquire);
        const int grp = tgrp[tid];
        if (gcount[grp].v.fetch_add(1, std::memory_order_acq_rel) == gsize[grp] - 1) {
            gcount[grp].v.store(0, std::memory_order_relaxed);
            if (bar_count.v.fetch_add(1, std::memory_order_acq_rel) == ngroups - 1) {
                bar_count.v.store(0, std::memory_order_relaxed);
                bar_gen.v.store(g + 1, std::memory_order_release);
                return;
            }
        }
        // short waits spin; a barrier that takes > 2 ms (a stalled worker) backs off to sleeps (power)
        uint32_t it = 0;
        uint64_t t0 = 0;
        while (bar_gen.v.load(std::memory_order_acquire) == g) {
            _mm_pause();
            if ((++it & 1023u) == 0) {
                const uint64_t t = now_ns();
                if (!t0) t0 = t;
                else if (t - t0 > 2000000ull) sleep_ns(100000);
            }
        }
    }
    // spin until cond(); the wait work (prefetches) runs between polls; > 2 ms -> sleep backoff (stalled worker)
    template <typename C>
    static void spin_until(C&& cond, WaitWork* ww) {
        uint32_t it = 0;
        uint64_t t0 = 0;
        bool work = ww != nullptr;
        while (!cond()) {
            if (work) work = ww->step() > 0;
            else _mm_pause();
            if ((++it & 1023u) == 0) {
                const uint64_t t = now_ns();
                if (!t0) t0 = t;
                else if (t - t0 > 2000000ull) sleep_ns(100000);
            }
        }
    }
    // flag tree: every thread publishes its epoch, each group's first thread gathers its group (CCD-local lines), thread 0
    // gathers the groups and releases everyone through one line. All threads call it the same number of times per job.
    void tbar(int tid, WaitWork* ww) {
        if (!tree) {
            if (ww) { while (ww->step() > 0) {} }   // counter barrier: prefetch first, then the plain barrier
            barrier(tid);
            return;
        }
        const uint32_t ep = ++tb_ep[tid].v;
        const int g = tgrp[tid];
        if (tid != gfirst[g]) {
            tb_arr[tid].v.store(ep, std::memory_order_release);
            spin_until([&] { return tb_rel.v.load(std::memory_order_acquire) == ep; }, ww);
            return;
        }
        for (int m : gmembers[g])
            if (m != tid) spin_until([&] { return tb_arr[m].v.load(std::memory_order_acquire) == ep; }, ww);
        if (tid != 0) {
            tb_grp[g].v.store(ep, std::memory_order_release);
            spin_until([&] { return tb_rel.v.load(std::memory_order_acquire) == ep; }, ww);
            return;
        }
        for (int h = 0; h < ngroups; ++h)
            if (h != g) spin_until([&] { return tb_grp[h].v.load(std::memory_order_acquire) == ep; }, ww);
        tb_rel.v.store(ep, std::memory_order_release);
    }
    // seen0 = gen when the pool was created: a thread that starts late must still take part in job 1 (reading gen here
    // instead would let it skip a job the leader already posted, deadlocking that job's first barrier)
    void worker(int tid, int seen0) {
        int seen = seen0;
        while (true) {
            int g;
            // g is always the generation that ended the wait (a stale g would make us run the same job twice)
            while ((g = gen.v.load(std::memory_order_acquire)) == seen) {
                if (quit.v.load(std::memory_order_relaxed)) return;
                const uint64_t t = now_ns();
                if (!older_than(t, last_active.v.load(std::memory_order_relaxed), wc.spin_ns)) {
                    if (g_has_mwaitx) {
                        monitorx_arm(&gen.v);
                        if (gen.v.load(std::memory_order_acquire) != seen) continue;   // re-read g in the loop condition
                        mwaitx_only(wc.mwait_tsc);
                    } else {
                        for (int i = 0; i < 64; ++i) _mm_pause();
                    }
                } else {
                    sleepers.v.fetch_add(1, std::memory_order_seq_cst);
                    if (gen.v.load(std::memory_order_seq_cst) == seen && !quit.v.load(std::memory_order_seq_cst))
                        futex_wait_int(&gen.v, seen, 10000000L);
                    sleepers.v.fetch_sub(1, std::memory_order_seq_cst);
                }
            }
            seen = g;
            if (quit.v.load(std::memory_order_acquire)) return;   // stop() bumps gen to wake us: never run a stale job
            fn(*this, tid, ctx);
        }
    }
    // sched 1 job functions end with barrier(); sched 2 job functions end with a counter only the caller (tid 0) waits on:
    // either way, when the caller returns from f(), every worker is done with ctx.
    void run(JobFn f, void* c) {
        for (int i = 0; i < 8; ++i) next[i].v.store(0, std::memory_order_relaxed);
        fn = f; ctx = c;
        last_active.v.store(now_ns(), std::memory_order_relaxed);
        gen.v.fetch_add(1, std::memory_order_seq_cst);
        if (sleepers.v.load(std::memory_order_seq_cst) > 0) futex_wake_all(&gen.v);
        f(*this, 0, c);
        last_active.v.store(now_ns(), std::memory_order_relaxed);
    }
    void setup_groups(const int* cpus) {
        int map[256]; for (int i = 0; i < 256; ++i) map[i] = -1;
        tgrp.assign(n, 0); gsize.clear();
        for (int i = 0; i < n; ++i) {
            int key = cpus ? ((cpus[i] % 96) / 8) : i / 8;  // CCD = physical core / 8 (tested host: 96 cores, 12 CCDs)
            key = key < 0 ? 0 : key % 256;
            if (map[key] < 0) { map[key] = (int)gsize.size(); gsize.push_back(0); }
            tgrp[i] = map[key]; gsize[map[key]]++;
        }
        ngroups = (int)gsize.size();
        if (ngroups > 32) { tgrp.assign(n, 0); gsize.assign(1, n); ngroups = 1; }
        gfirst.assign(ngroups, -1);
        gmembers.assign(ngroups, {});
        for (int i = 0; i < n; ++i) {
            if (gfirst[tgrp[i]] < 0) gfirst[tgrp[i]] = i;
            gmembers[tgrp[i]].push_back(i);
        }
    }
    void stop() {
        quit.v.store(1);
        gen.v.fetch_add(1, std::memory_order_seq_cst);
        futex_wake_all(&gen.v);
        for (auto& t : th) if (t.joinable()) t.join();
        th.clear();
    }
};

void pin_to(int cpu) {
    if (cpu < 0) return;
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s);
    pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
}

// ---- layer job -------------------------------------------------------------------------------------------------------------
struct Expert { Lin w1, w3, w2; };  // gate, up, down (per-rank halves)
// the prefill kernel (cpuexp_pf.cpp) reads the registered experts through its own C view of the same layout
static_assert(sizeof(Lin) == sizeof(CePfLin) && offsetof(Lin, trellis) == offsetof(CePfLin, trellis) &&
              offsetof(Lin, suh) == offsetof(CePfLin, suh) && offsetof(Lin, svh) == offsetof(CePfLin, svh) &&
              offsetof(Lin, K) == offsetof(CePfLin, K) && offsetof(Lin, N) == offsetof(CePfLin, N) &&
              offsetof(Lin, layout) == offsetof(CePfLin, layout), "Lin / CePfLin layout");
static_assert(sizeof(Expert) == sizeof(CePfExpert) && offsetof(Expert, w3) == offsetof(CePfExpert, u) &&
              offsetof(Expert, w2) == offsetof(CePfExpert, d), "Expert / CePfExpert layout");
static_assert(CE_MAX_T <= 128, "touched[] holds 128 tokens");

struct Job {
    const Expert* const* ex;  // [n_exp]
    int n_exp;
    const int* row0;          // [n_exp+1]
    const int* row_e;         // [R] job-local expert index of each row
    const int* tok;           // [R]
    const float* w;           // [R]
    const uint16_t* x;        // [T][H] fp16
    float* out;               // [T][H]: touched rows are zeroed then accumulated
    uint64_t touched[2];      // bit t = token t has cold routes (CE_MAX_T <= 128)
    int T;
    float limit;              // > 0: GPU-order clamp; else none
    int ks_gu, ks_d, NP;
    int H, I, R, RKS;         // RKS: rows allocated per (pass, ks) slab; KS * R <= RKS
    int32_t* sp_gu; float* q_gu; float* qsb_gu; float* y_gu;
    int32_t* sp_d; float* q_d; float* xsb_d; float* y_d;
    const std::atomic<int>* stall;   // debug: while *stall != 0, the last thread waits inside phase 1
    uint64_t t_phase[5];
};

inline void prep_block16(const uint16_t* src, const uint16_t* suh, int blk, int NP, int32_t* sp0, int32_t* sp1, float& q0, float& q1, float& qs) {
    alignas(64) float v[128];
    for (int i = 0; i < 8; ++i)
        _mm512_store_ps(v + 16 * i, _mm512_mul_ps(cvt_h16(src + blk * 128 + 16 * i), cvt_h16(suh + blk * 128 + 16 * i)));
    had128(v);
    for (int i = 0; i < 8; ++i) _mm512_store_ps(v + 16 * i, _mm512_mul_ps(_mm512_load_ps(v + 16 * i), _mm512_set1_ps(HADS)));
    int32_t s0, s1;
    if (NP == 1) { quant_block(v, sp0 + blk * 128, q0, s0); qs = q0 * (float)s0; }
    else { quant_block_hilo(v, sp0 + blk * 128, sp1 + blk * 128, q0, q1, s0, s1); qs = q0 * (float)s0 + q1 * (float)s1; }
}

// final per-row transform of a GEMV output block: sum partials, offset, Hadamard, svh
inline void out_block(const float* part, size_t pstride, int nparts, float off, const uint16_t* svh, int blk, float* dst) {
    alignas(64) float v[128];
    for (int i = 0; i < 8; ++i) {
        __m512 a = _mm512_loadu_ps(part + blk * 128 + 16 * i);
        for (int s = 1; s < nparts; ++s) a = _mm512_add_ps(a, _mm512_loadu_ps(part + s * pstride + blk * 128 + 16 * i));
        _mm512_store_ps(v + 16 * i, _mm512_fmadd_ps(a, _mm512_set1_ps(K_INV), _mm512_set1_ps(off)));
    }
    had128(v);
    for (int i = 0; i < 8; ++i)
        _mm512_store_ps(dst + 16 * i, _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(v + 16 * i), _mm512_set1_ps(HADS)), cvt_h16(svh + blk * 128 + 16 * i)));
}

// same, partial blocks given as pointers (each to the 128 floats of this block)
inline void out_block_ptrs(const float* const* parts, int nparts, float off, const uint16_t* svh, int blk, float* dst) {
    alignas(64) float v[128];
    for (int i = 0; i < 8; ++i) {
        __m512 a = _mm512_loadu_ps(parts[0] + 16 * i);
        for (int s = 1; s < nparts; ++s) a = _mm512_add_ps(a, _mm512_loadu_ps(parts[s] + 16 * i));
        _mm512_store_ps(v + 16 * i, _mm512_fmadd_ps(a, _mm512_set1_ps(K_INV), _mm512_set1_ps(off)));
    }
    had128(v);
    for (int i = 0; i < 8; ++i)
        _mm512_store_ps(dst + 16 * i, _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(v + 16 * i), _mm512_set1_ps(HADS)), cvt_h16(svh + blk * 128 + 16 * i)));
}

// SwiGLU in the GPU kernel's order (a = min(silu(g), lim) * clamp(u, -lim, lim)), then the down input prep of one I block
inline void swiglu_down_prep(const float* g, const float* u, float lim, const uint16_t* suh_d, int b, int NP, int32_t* d0, int32_t* d1,
                             float* qd0, float* qd1, float* xsb) {
    alignas(64) float a[128];
    const __m512 vl = _mm512_set1_ps(lim), nvl = _mm512_set1_ps(-lim), one = _mm512_set1_ps(1.f);
    for (int i = 0; i < 8; ++i) {
        const __m512 gv = _mm512_load_ps(g + 16 * i);
        __m512 sg = _mm512_div_ps(gv, _mm512_add_ps(one, exp512(_mm512_sub_ps(_mm512_setzero_ps(), gv))));
        sg = _mm512_min_ps(sg, vl);
        const __m512 uv = _mm512_max_ps(_mm512_min_ps(_mm512_load_ps(u + 16 * i), vl), nvl);
        _mm512_store_ps(a + 16 * i, _mm512_mul_ps(sg, uv));
    }
    alignas(64) float v[128];
    for (int i = 0; i < 8; ++i) _mm512_store_ps(v + 16 * i, _mm512_mul_ps(_mm512_load_ps(a + 16 * i), cvt_h16(suh_d + b * 128 + 16 * i)));
    had128(v);
    for (int i = 0; i < 8; ++i) _mm512_store_ps(v + 16 * i, _mm512_mul_ps(_mm512_load_ps(v + 16 * i), _mm512_set1_ps(HADS)));
    int32_t s0, s1; float q0, q1;
    if (NP == 1) {
        quant_block(v, d0, q0, s0);
        *qd0 = q0; *xsb = q0 * (float)s0;
    } else {
        quant_block_hilo(v, d0, d1, q0, q1, s0, s1);
        *qd0 = q0; *qd1 = q1; *xsb = q0 * (float)s0 + q1 * (float)s1;
    }
}

int g_static_min = 17;   // sched 1: pools with >= this many threads use static item partitioning (no shared atomic counter)

template <typename F>
inline void for_items(Pool& P, int phase, int tid, int n_items, F&& f) {
    if (P.n >= g_static_min) {
        const int i0 = (int)((int64_t)n_items * tid / P.n), i1 = (int)((int64_t)n_items * (tid + 1) / P.n);
        for (int it = i0; it < i1; ++it) f(it);
    } else {
        for (int it; (it = P.next[phase].v.fetch_add(1, std::memory_order_relaxed)) < n_items;) f(it);
    }
}

template <typename F>
inline void static_items(int n_items, int tid, int P, F&& f) {
    const int i0 = (int)((int64_t)n_items * tid / P), i1 = (int)((int64_t)n_items * (tid + 1) / P);
    for (int it = i0; it < i1; ++it) f(it);
}

// ---- sched 1: the integrate job (5 phases, 5 barriers), unchanged ------------------------------------------------------
void job_fn(Pool& P, int tid, void* vctx) {
    Job& J = *(Job*)vctx;
    const int H = J.H, I = J.I, R = J.R, KBH = H / 128, KBI = I / 128, NP = J.NP;
    const float offc = C0 - 510.f * K_INV;
    const float lim = J.limit > 0.f ? J.limit : INFINITY;
    uint64_t t0 = tid == 0 ? now_ns() : 0;
    // phase 0: gate/up input prep, items (lin, row, 8-block group)
    {
        const int G = (KBH + 7) / 8, n_items = 2 * R * G;
        for_items(P, 0, tid, n_items, [&](int it) {
            const int lin = it / (R * G), row = (it / G) % R, g = it % G;
            const Expert& E = *J.ex[J.row_e[row]];
            const Lin& L = lin ? E.w3 : E.w1;
            const uint16_t* src = J.x + (size_t)J.tok[row] * H;
            int32_t* sp0 = J.sp_gu + ((size_t)(lin * NP + 0) * R + row) * H;
            int32_t* sp1 = J.sp_gu + ((size_t)(lin * NP + (NP - 1)) * R + row) * H;
            float* q0 = J.q_gu + ((size_t)(lin * NP + 0) * R + row) * KBH;
            float* q1 = J.q_gu + ((size_t)(lin * NP + (NP - 1)) * R + row) * KBH;
            float* qs = J.qsb_gu + ((size_t)lin * R + row) * KBH;
            const int b1 = g * 8 + 8 < KBH ? g * 8 + 8 : KBH;
            for (int b = g * 8; b < b1; ++b) prep_block16(src, L.suh, b, NP, sp0, sp1, q0[b], q1[b], qs[b]);
        });
    }
    P.barrier(tid);
    if (tid == 0) { uint64_t t = now_ns(); J.t_phase[0] += t - t0; t0 = t; }
    // phase 1: gate/up GEMVs, items (expert, lin, band, ksplit); NP*m rows per item (hi rows, then lo rows)
    {
        if (J.stall && tid == P.n - 1 && P.n > 1)
            while (J.stall->load(std::memory_order_relaxed)) sleep_ns(200000);
        const int NB = I / 128, KS = J.ks_gu, per_e = 2 * NB * KS;
        const int n_items = J.n_exp * per_e;
        const size_t ylin = (size_t)NP * J.RKS * I;
        for_items(P, 1, tid, n_items, [&](int it) {
            const int e = it / per_e, rem = it % per_e, lin = rem / (NB * KS), band = (rem / KS) % NB, ks = rem % KS;
            const Lin& L = lin ? J.ex[e]->w3 : J.ex[e]->w1;
            const int r0 = J.row0[e], m = J.row0[e + 1] - r0;
            const int kb0 = KBH * ks / KS, kb1 = KBH * (ks + 1) / KS;
            const int32_t* sp[2 * CE_MAX_T]; const float* q[2 * CE_MAX_T]; float* y[2 * CE_MAX_T];
            int k = 0;
            for (int p = 0; p < NP; ++p)
                for (int i = 0; i < m && i < CE_MAX_T; ++i, ++k) {
                    sp[k] = J.sp_gu + ((size_t)(lin * NP + p) * R + r0 + i) * H;
                    q[k] = J.q_gu + ((size_t)(lin * NP + p) * R + r0 + i) * KBH;
                    y[k] = J.y_gu + lin * ylin + ((size_t)(p * KS + ks) * R + r0 + i) * I;
                }
            gemv_item(L, band * 8, kb0, kb1, k, sp, q, y);
        });
    }
    P.barrier(tid);
    if (tid == 0) { uint64_t t = now_ns(); J.t_phase[1] += t - t0; t0 = t; }
    // phase 2: gate/up output transform + SwiGLU (GPU order) + down input prep, items (row, block of I)
    {
        const int n_items = R * KBI, KS = J.ks_gu;
        const size_t ylin = (size_t)NP * J.RKS * I;
        for_items(P, 2, tid, n_items, [&](int it) {
            const int row = it / KBI, b = it % KBI;
            const Expert& E = *J.ex[J.row_e[row]];
            float off[2];
            for (int lin = 0; lin < 2; ++lin) {
                float s = 0; const float* p = J.qsb_gu + ((size_t)lin * R + row) * KBH;
                for (int k = 0; k < KBH; ++k) s += p[k];
                off[lin] = offc * s;
            }
            alignas(64) float g[128], u[128];
            const size_t ps = (size_t)R * I;
            out_block(J.y_gu + 0 * ylin + (size_t)row * I, ps, NP * KS, off[0], E.w1.svh, b, g);
            out_block(J.y_gu + 1 * ylin + (size_t)row * I, ps, NP * KS, off[1], E.w3.svh, b, u);
            int32_t* d0 = J.sp_d + ((size_t)0 * R + row) * I + b * 128;
            int32_t* d1 = J.sp_d + ((size_t)(NP - 1) * R + row) * I + b * 128;
            swiglu_down_prep(g, u, lim, E.w2.suh, b, NP, d0, d1, &J.q_d[((size_t)0 * R + row) * KBI + b],
                             &J.q_d[((size_t)(NP - 1) * R + row) * KBI + b], &J.xsb_d[(size_t)row * KBI + b]);
        });
    }
    P.barrier(tid);
    if (tid == 0) { uint64_t t = now_ns(); J.t_phase[2] += t - t0; t0 = t; }
    // phase 3: down GEMVs, items (expert, band, ksplit)
    {
        const int NB = H / 128, KS = J.ks_d, per_e = NB * KS, n_items = J.n_exp * per_e;
        for_items(P, 3, tid, n_items, [&](int it) {
            const int e = it / per_e, band = (it % per_e) / KS, ks = it % KS;
            const int r0 = J.row0[e], m = J.row0[e + 1] - r0;
            const int kb0 = KBI * ks / KS, kb1 = KBI * (ks + 1) / KS;
            const int32_t* sp[2 * CE_MAX_T]; const float* q[2 * CE_MAX_T]; float* y[2 * CE_MAX_T];
            int k = 0;
            for (int p = 0; p < NP; ++p)
                for (int i = 0; i < m && i < CE_MAX_T; ++i, ++k) {
                    sp[k] = J.sp_d + ((size_t)p * R + r0 + i) * I;
                    q[k] = J.q_d + ((size_t)p * R + r0 + i) * KBI;
                    y[k] = J.y_d + ((size_t)(p * KS + ks) * R + r0 + i) * H;
                }
            gemv_item(J.ex[e]->w2, band * 8, kb0, kb1, k, sp, q, y);
        });
    }
    P.barrier(tid);
    if (tid == 0) { uint64_t t = now_ns(); J.t_phase[3] += t - t0; t0 = t; }
    // phase 4: zero the touched rows, then down output transform x routing weight accumulated per token; items = H blocks
    {
        const int n_items = KBH, KS = J.ks_d;
        for_items(P, 4, tid, n_items, [&](int it) {
            const int b = it;
            for (int t = 0; t < J.T; ++t)
                if ((J.touched[t >> 6] >> (t & 63)) & 1ull) {
                    float* dst = J.out + (size_t)t * H + b * 128;
                    for (int i = 0; i < 8; ++i) _mm512_storeu_ps(dst + 16 * i, _mm512_setzero_ps());
                }
            for (int row = 0; row < R; ++row) {
                const Expert& E = *J.ex[J.row_e[row]];
                float s = 0; for (int k = 0; k < KBI; ++k) s += J.xsb_d[(size_t)row * KBI + k];
                alignas(64) float y[128];
                out_block(J.y_d + (size_t)row * H, (size_t)R * H, NP * KS, offc * s, E.w2.svh, b, y);
                float* dst = J.out + (size_t)J.tok[row] * H + b * 128;
                const __m512 wv = _mm512_set1_ps(J.w[row]);
                for (int i = 0; i < 8; ++i) _mm512_storeu_ps(dst + 16 * i, _mm512_fmadd_ps(_mm512_load_ps(y + 16 * i), wv, _mm512_loadu_ps(dst + 16 * i)));
            }
        });
    }
    P.barrier(tid);
    if (tid == 0) { uint64_t t = now_ns(); J.t_phase[4] += t - t0; }
}

// ---- sched 2 -----------------------------------------------------------------------------------------------------------------
// U units split contiguously over P threads. Unit = one k-tile of a group (whole = 0) or a whole group (whole = 1).
struct USplit {
    int U = 0, P = 1, KT = 1, whole = 0, ngrp = 0, MP = 1, unit = 8;   // KT = units per group; unit = k-tiles per unit
    int wb = 0;                      // 2026-11-28: 1 = cost-weighted boundaries bnd[] (weigh()), 0 = equal unit counts
    int bnd[MAXT + 1];
    int start(int t) const { return wb ? bnd[t] : (int)((int64_t)U * t / P); }
    int owner(int u) const {
        if (wb) {   // largest t with bnd[t] <= u (threads with empty ranges are skipped)
            int lo = 0, hi = P - 1;
            while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (bnd[mid] <= u) lo = mid; else hi = mid - 1; }
            return lo;
        }
        int t = (int)((int64_t)u * P / U);
        if (t >= P) t = P - 1;
        while (t + 1 < P && start(t + 1) <= u) ++t;
        while (t > 0 && start(t) > u) --t;
        return t;
    }
    int nparts(int grp) const { return whole ? 1 : owner(grp * KT + KT - 1) - owner(grp * KT) + 1; }
    int slot(int grp, int t) const { return whole ? 0 : t - owner(grp * KT); }
    // thread t's pieces in order: f(grp, kt0, kt1)
    template <typename F>
    void pieces(int t, F&& f) const {
        if (t >= P) return;
        const int u1 = start(t + 1);
        for (int u = start(t); u < u1;) {
            if (whole) { f(u, 0, KT * unit); ++u; continue; }
            const int grp = u / KT, k0 = u % KT, k1 = std::min(KT, k0 + (u1 - u));
            f(grp, k0 * unit, k1 * unit);
            u += k1 - k0;
        }
    }
    // the split for ngrp groups of KT k-tiles over at most P threads such that R * MP <= rks (partial slabs)
    void plan(int ngrp_, int KT_, int P_, int R, int rks) {
        ngrp = ngrp_; KT = KT_; whole = 0; wb = 0;
        const int Ut = ngrp * KT;
        auto mp_of = [&](int p) { const int upt = std::max(1, Ut / p); return std::min(p, (KT + upt - 1) / upt + 1); };
        int p = std::max(1, std::min(P_, Ut));
        while (p > 1 && (R * mp_of(p) > rks || mp_of(p) > 64)) --p;   // partial slabs; <= 64 partials per group
        // whole-group mode (one partial, no k split) when it is no slower: ceil(ngrp / P) groups vs ceil(Ut / p) k-tiles
        const int Pw = std::max(1, std::min(P_, ngrp));
        const int64_t t_k = (Ut + p - 1) / p, t_w = (int64_t)((ngrp + Pw - 1) / Pw) * KT;
        if (t_w <= t_k) { whole = 1; U = ngrp; P = Pw; MP = 1; return; }
        U = Ut; P = p; MP = mp_of(p);
    }
    // 2026-11-28 (cfg.reserved[2] = a100 > 0): keep each thread's units contiguous, but place the boundaries so every thread
    // gets the same summed unit COST instead of the same unit count. Unit cost = a100 + 100 * NP * m_e, m_e = rows of the unit's
    // expert, NP = activation passes: a multi-row expert costs more per weight byte than a one-row expert, and with equal-byte
    // splits the threads holding the busy experts set the phase time (serving profile: ph1 skew 430-580 us of 600-790 us).
    // Whole-group mode: any boundaries are valid (one partial per group). k-split mode: kept only if no thread range is empty and
    // the partial count per group fits (MP <= 64, R * MP <= rks); otherwise the equal split stays. Same math per (group, k range)
    // piece, so whole-group results are bit-identical to the equal split; k-split partial sums may group differently.
    void weigh(const int* row0, int ng1, int NPp, int64_t a100, int R, int rks) {
        wb = 0;
        if (P <= 1 || U <= 1 || a100 <= 0) return;
        const int n = whole ? 1 : KT;   // units per group
        auto cg = [&](int g) -> int64_t { const int e = g / (2 * ng1); return a100 + 100LL * NPp * (row0[e + 1] - row0[e]); };
        int64_t total = 0;
        for (int g = 0; g < ngrp; ++g) total += cg(g) * n;
        if (total <= 0) return;
        // bnd[t] = first unit whose cost midpoint reaches t/P of the total: (2 * prefix(u) + c_u) * P >= 2 * total * t.
        // Walk the groups once (all units of a group cost the same), O(ngrp + P).
        int nb[MAXT + 1];
        nb[0] = 0;
        int g = 0; int64_t A = 0;   // A = 2 x cost before group g
        for (int t = 1; t < P; ++t) {
            const int64_t tgt = 2 * total * t;
            int64_t c = 0;
            while (g < ngrp) {
                c = cg(g);
                if ((A + 2 * c * (n - 1) + c) * P < tgt) { A += 2 * c * n; ++g; continue; }
                break;
            }
            if (g >= ngrp) { nb[t] = U; continue; }
            const int64_t num = tgt - (int64_t)P * (A + c), den = 2 * c * P;
            const int64_t j = num <= 0 ? 0 : (num + den - 1) / den;
            nb[t] = g * n + (int)std::min<int64_t>(j, n - 1);
        }
        nb[P] = U;
        for (int t = 1; t <= P; ++t) if (nb[t] < nb[t - 1]) nb[t] = nb[t - 1];
        if (!whole) {
            for (int i = 0; i < P; ++i) if (nb[i] >= nb[i + 1]) return;
            auto own = [&](int u) { int lo = 0, hi = P - 1; while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (nb[mid] <= u) lo = mid; else hi = mid - 1; } return lo; };
            int mp = 1;
            for (int q = 0; q < ngrp; ++q) mp = std::max(mp, own(q * KT + KT - 1) - own(q * KT) + 1);
            if (mp > 64 || (int64_t)R * mp > rks) return;
            MP = mp;
        }
        for (int i = 0; i <= P; ++i) bnd[i] = nb[i];
        wb = 1;
    }
};

// 2026-11-28 (cfg.reserved[3] > 0): the result rows cross PCIe to the GPU's combine kernel, which waits on them at high
// concurrency: fp16 halves the bytes (the routed output is rounded to bf16 after the combine anyway). Clamped to +-65504 so an
// outlier can never become inf. The combine kernel reads the format from hdr.res_sel bit 1.
static inline void store_row128(float* out, int half, size_t off, const float* src) {
    if (!half) {
        float* dst = out + off;
        for (int i = 0; i < 8; ++i) _mm512_storeu_ps(dst + 16 * i, _mm512_load_ps(src + 16 * i));
        return;
    }
    uint16_t* dst = (uint16_t*)out + off;
    const __m512 hi = _mm512_set1_ps(65504.f), lo = _mm512_set1_ps(-65504.f);
    for (int i = 0; i < 8; ++i) {
        const __m512 v = _mm512_min_ps(_mm512_max_ps(_mm512_load_ps(src + 16 * i), lo), hi);
        _mm256_storeu_si256((__m256i*)(dst + 16 * i), _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
}

struct JobV2 {
    const Expert* const* ex; int n_exp;
    const int* row0; const int* row_e; const int* tok; const float* w; const uint16_t* x;
    float* out; int T; float limit; int NP; int H, I, R;
    int32_t* sp_gu; float* q_gu; float* qsb_gu; float* y_gu;
    int32_t* sp_d; float* q_d; float* xsb_d; float* y_d;
    int g1, ng1; USplit s1;
    int g3, ng3; USplit s3;          // g3 == 0: merged down + output (items = H bands)
    int P;
    int pf_lines;
    const std::atomic<int>* stall;
    std::atomic<int> fin{0};
    uint64_t t_ph[4];                // leader's view: end of phase 0, 1, 2, 3(+4)
    uint64_t* arr1;                  // profiling: per-thread end of phase 1 (nullptr = off)
    int ntt;                         // touched tokens, compact
    int half = 0;                    // 2026-11-28: 1 = result rows as fp16 (cfg.reserved[3]; hdr.res_sel bit 1)
    int tt[CE_MAX_T];
    int tslot[CE_MAX_T];
};

// phase-1 stream of thread t: its pieces of the (expert, lin, band group) x k-tile sequence, in compute order
struct PfPhase1 : PfStream {
    const JobV2& J; int t; int u, u1;
    PfPhase1(const JobV2& J_, int t_) : J(J_), t(t_) {
        budget = J_.pf_lines;
        u = t < J.s1.P ? J.s1.start(t) : 0;
        u1 = t < J.s1.P ? J.s1.start(t + 1) : 0;
    }
    bool next_spec(SegSpec& sp) override {
        if (u >= u1) return false;
        int grp, kt0, kt1;
        if (J.s1.whole) { grp = u; kt0 = 0; kt1 = J.s1.KT; u += 1; }
        else { grp = u / J.s1.KT; kt0 = u % J.s1.KT; kt1 = std::min(J.s1.KT, kt0 + (u1 - u)); u += kt1 - kt0; }
        kt0 *= J.s1.unit; kt1 *= J.s1.unit;
        const int e = grp / (2 * J.ng1), lin = (grp / J.ng1) & 1, gi = grp % J.ng1;
        sp = SegSpec{lin ? &J.ex[e]->w3 : &J.ex[e]->w1, gi * J.g1, std::min(J.I / 128, gi * J.g1 + J.g1), kt0, kt1};
        return true;
    }
};

// phase-3 stream of thread t: merged (g3 = 0): its H bands x every expert (full K); grouped: its pieces of the s3 sequence
struct PfPhase3 : PfStream {
    const JobV2& J; int t;
    int b, b1, e = 0;    // merged
    int u = 0, u1 = 0;   // grouped
    PfPhase3(const JobV2& J_, int t_) : J(J_), t(t_) {
        budget = J_.pf_lines;
        const int NB = J.H / 128;
        b = (int)((int64_t)NB * t / J.P); b1 = (int)((int64_t)NB * (t + 1) / J.P);
        if (J.g3) { u = t < J.s3.P ? J.s3.start(t) : 0; u1 = t < J.s3.P ? J.s3.start(t + 1) : 0; }
    }
    void refill(int n) { budget = n; }
    bool next_spec(SegSpec& sp) override {
        if (J.g3 == 0) {
            if (b >= b1 || J.n_exp == 0) return false;
            sp = SegSpec{&J.ex[e]->w2, b, b + 1, 0, J.I / 16};
            if (++e >= J.n_exp) { e = 0; ++b; }
            return true;
        }
        if (u >= u1) return false;
        int grp, kt0, kt1;
        if (J.s3.whole) { grp = u; kt0 = 0; kt1 = J.s3.KT; u += 1; }
        else { grp = u / J.s3.KT; kt0 = u % J.s3.KT; kt1 = std::min(J.s3.KT, kt0 + (u1 - u)); u += kt1 - kt0; }
        kt0 *= J.s3.unit; kt1 *= J.s3.unit;
        const int ee = grp / J.ng3, gi = grp % J.ng3;
        sp = SegSpec{&J.ex[ee]->w2, gi * J.g3, std::min(J.H / 128, gi * J.g3 + J.g3), kt0, kt1};
        return true;
    }
};

// merged phase 3+4 for one H band b: down GEMV over all of I for every expert, output transform, weighted per-token sum
void merged_band(JobV2& J, int b, int b_next, bool pf_on) {
    const int H = J.H, I = J.I, R = J.R, KBI = I / 128, KT3 = I / 16, NP = J.NP;
    const float offc = C0 - 510.f * K_INV;
    alignas(64) float acc[CE_MAX_T][128];
    alignas(64) float ybuf[2 * CE_MAX_T][128];
    for (int c = 0; c < J.ntt; ++c)
        for (int i = 0; i < 8; ++i) _mm512_store_ps(acc[c] + 16 * i, _mm512_setzero_ps());
    for (int e = 0; e < J.n_exp; ++e) {
        const int r0 = J.row0[e], m = J.row0[e + 1] - r0;
        const int32_t* sp[2 * CE_MAX_T]; const float* q[2 * CE_MAX_T]; float* y[2 * CE_MAX_T];
        int k = 0;
        for (int p = 0; p < NP; ++p)
            for (int i = 0; i < m && i < CE_MAX_T; ++i, ++k) {
                sp[k] = J.sp_d + ((size_t)p * R + r0 + i) * I;
                q[k] = J.q_d + ((size_t)p * R + r0 + i) * KBI;
                y[k] = ybuf[k];
            }
        const Expert& E = *J.ex[e];
        NextPiece nx;
        if (e + 1 < J.n_exp) nx = NextPiece{&J.ex[e + 1]->w2, b, b + 1, 0, KT3};
        else if (b_next >= 0) nx = NextPiece{&J.ex[0]->w2, b_next, b_next + 1, 0, KT3};
        gemv_group(E.w2, b, b + 1, 0, KT3, k, sp, q, y, b * 128, nx, pf_on);
        for (int i = 0; i < m; ++i) {
            const int row = r0 + i;
            float s = 0; for (int kk = 0; kk < KBI; ++kk) s += J.xsb_d[(size_t)row * KBI + kk];
            const float* parts[2] = {ybuf[i], ybuf[NP > 1 ? m + i : i]};
            alignas(64) float yv[128];
            out_block_ptrs(parts, NP, offc * s, E.w2.svh, b, yv);
            float* a = acc[J.tslot[J.tok[row]]];
            const __m512 wv = _mm512_set1_ps(J.w[row]);
            for (int j = 0; j < 8; ++j) _mm512_store_ps(a + 16 * j, _mm512_fmadd_ps(_mm512_load_ps(yv + 16 * j), wv, _mm512_load_ps(a + 16 * j)));
        }
    }
    for (int c = 0; c < J.ntt; ++c) {
        store_row128(J.out, J.half, (size_t)J.tt[c] * H + b * 128, acc[c]);
    }
}

void job_fn_v2(Pool& P, int tid, void* vctx) {
    JobV2& J = *(JobV2*)vctx;
    const int H = J.H, I = J.I, R = J.R, KBH = H / 128, KBI = I / 128, NP = J.NP, Pn = J.P;
    const float offc = C0 - 510.f * K_INV;
    const float lim = J.limit > 0.f ? J.limit : INFINITY;
    const int NBI = I / 128;
    // phase 0: gate/up input prep, items (lin, row, 8-block group)
    {
        const int G = (KBH + 7) / 8, n_items = 2 * R * G;
        static_items(n_items, tid, Pn, [&](int it) {
            const int lin = it / (R * G), row = (it / G) % R, g = it % G;
            const Expert& E = *J.ex[J.row_e[row]];
            const Lin& L = lin ? E.w3 : E.w1;
            const uint16_t* src = J.x + (size_t)J.tok[row] * H;
            int32_t* sp0 = J.sp_gu + ((size_t)(lin * NP + 0) * R + row) * H;
            int32_t* sp1 = J.sp_gu + ((size_t)(lin * NP + (NP - 1)) * R + row) * H;
            float* q0 = J.q_gu + ((size_t)(lin * NP + 0) * R + row) * KBH;
            float* q1 = J.q_gu + ((size_t)(lin * NP + (NP - 1)) * R + row) * KBH;
            float* qs = J.qsb_gu + ((size_t)lin * R + row) * KBH;
            const int b1 = g * 8 + 8 < KBH ? g * 8 + 8 : KBH;
            for (int b = g * 8; b < b1; ++b) prep_block16(src, L.suh, b, NP, sp0, sp1, q0[b], q1[b], qs[b]);
        });
    }
    PfPhase1 pf1(J, tid);
    P.tbar(tid, J.pf_lines > 0 ? &pf1 : nullptr);
    if (tid == 0) J.t_ph[0] = now_ns();
    // phase 1: gate/up GEMVs over this thread's k-tile range of the (expert, lin, band group) sequence
    {
        if (J.stall && tid == Pn - 1 && Pn > 1)
            while (J.stall->load(std::memory_order_relaxed)) sleep_ns(200000);
        const size_t ylin = (size_t)NP * J.s1.MP * R * I;
        const bool pf_on = J.pf_lines >= 0;   // pf_lines < 0: no software prefetch at all (A/B)
        int pg[64], pk0[64], pk1[64], npc = 0, idx = 0;
        J.s1.pieces(tid, [&](int grp, int kt0, int kt1) { if (npc < 64) { pg[npc] = grp; pk0[npc] = kt0; pk1[npc] = kt1; ++npc; } });
        auto lin_of = [&](int grp) -> const Lin* { const int e = grp / (2 * J.ng1), lin = (grp / J.ng1) & 1; return lin ? &J.ex[e]->w3 : &J.ex[e]->w1; };
        J.s1.pieces(tid, [&](int grp, int kt0, int kt1) {
            const int e = grp / (2 * J.ng1), lin = (grp / J.ng1) & 1, gi = grp % J.ng1;
            const Lin& L = lin ? J.ex[e]->w3 : J.ex[e]->w1;
            NextPiece nx;
            if (idx + 1 < npc) {
                const int g2 = pg[idx + 1], gi2 = g2 % J.ng1;
                nx = NextPiece{lin_of(g2), gi2 * J.g1, std::min(NBI, gi2 * J.g1 + J.g1), pk0[idx + 1], pk1[idx + 1]};
            }
            ++idx;
            const int r0 = J.row0[e], m = J.row0[e + 1] - r0;
            const int slot = J.s1.slot(grp, tid);
            const int32_t* sp[2 * CE_MAX_T]; const float* q[2 * CE_MAX_T]; float* y[2 * CE_MAX_T];
            int k = 0;
            for (int p = 0; p < NP; ++p)
                for (int ii = 0; ii < m && ii < CE_MAX_T; ++ii, ++k) {
                    sp[k] = J.sp_gu + ((size_t)(lin * NP + p) * R + r0 + ii) * H;
                    q[k] = J.q_gu + ((size_t)(lin * NP + p) * R + r0 + ii) * KBH;
                    y[k] = J.y_gu + lin * ylin + (((size_t)p * J.s1.MP + slot) * R + r0 + ii) * I;
                }
            gemv_group(L, gi * J.g1, std::min(NBI, gi * J.g1 + J.g1), kt0, kt1, k, sp, q, y, 0, nx, pf_on);
        });
    }
    if (J.arr1) J.arr1[tid] = now_ns();
    PfPhase3 pf3(J, tid);
    P.tbar(tid, J.pf_lines > 0 ? &pf3 : nullptr);
    if (tid == 0) J.t_ph[1] = now_ns();
    // phase 2: gate/up output transform (sum of the partials of each band group) + SwiGLU + down input prep, items (row, I block)
    {
        const size_t ylin = (size_t)NP * J.s1.MP * R * I;
        static_items(R * KBI, tid, Pn, [&](int it) {
            const int row = it / KBI, b = it % KBI;
            const int e = J.row_e[row];
            const Expert& E = *J.ex[e];
            float off[2];
            for (int lin = 0; lin < 2; ++lin) {
                float s = 0; const float* p = J.qsb_gu + ((size_t)lin * R + row) * KBH;
                for (int k = 0; k < KBH; ++k) s += p[k];
                off[lin] = offc * s;
            }
            alignas(64) float gu[2][128];
            for (int lin = 0; lin < 2; ++lin) {
                const int grp = (e * 2 + lin) * J.ng1 + b / J.g1;
                const int np = J.s1.nparts(grp);
                const float* parts[2 * 64];
                int n = 0;
                for (int p = 0; p < NP; ++p)
                    for (int s = 0; s < np && n < 128; ++s)
                        parts[n++] = J.y_gu + lin * ylin + (((size_t)p * J.s1.MP + s) * R + row) * I + b * 128;
                out_block_ptrs(parts, n, off[lin], lin ? E.w3.svh : E.w1.svh, b, gu[lin]);
            }
            int32_t* d0 = J.sp_d + ((size_t)0 * R + row) * I + b * 128;
            int32_t* d1 = J.sp_d + ((size_t)(NP - 1) * R + row) * I + b * 128;
            swiglu_down_prep(gu[0], gu[1], lim, E.w2.suh, b, NP, d0, d1, &J.q_d[((size_t)0 * R + row) * KBI + b],
                             &J.q_d[((size_t)(NP - 1) * R + row) * KBI + b], &J.xsb_d[(size_t)row * KBI + b]);
        });
    }
    pf3.refill(J.pf_lines);
    P.tbar(tid, J.pf_lines > 0 ? &pf3 : nullptr);
    if (tid == 0) J.t_ph[2] = now_ns();
    // phase 3 (+4)
    const bool pf3_on = J.pf_lines >= 0;
    if (J.g3 == 0) {
        const int bb1 = (int)((int64_t)KBH * (tid + 1) / Pn);
        static_items(KBH, tid, Pn, [&](int b) { merged_band(J, b, b + 1 < bb1 ? b + 1 : -1, pf3_on); });
    } else {
        const int KT3 = I / 16;
        int pg[64], pk0[64], pk1[64], npc = 0, idx = 0;
        J.s3.pieces(tid, [&](int grp, int kt0, int kt1) { if (npc < 64) { pg[npc] = grp; pk0[npc] = kt0; pk1[npc] = kt1; ++npc; } });
        J.s3.pieces(tid, [&](int grp, int kt0, int kt1) {
            const int e = grp / J.ng3, gi = grp % J.ng3;
            NextPiece nx;
            if (idx + 1 < npc) {
                const int g2 = pg[idx + 1], gi2 = g2 % J.ng3;
                nx = NextPiece{&J.ex[g2 / J.ng3]->w2, gi2 * J.g3, std::min(KBH, gi2 * J.g3 + J.g3), pk0[idx + 1], pk1[idx + 1]};
            }
            ++idx;
            const int r0 = J.row0[e], m = J.row0[e + 1] - r0;
            const int slot = J.s3.slot(grp, tid);
            const int32_t* sp[2 * CE_MAX_T]; const float* q[2 * CE_MAX_T]; float* y[2 * CE_MAX_T];
            int k = 0;
            for (int p = 0; p < NP; ++p)
                for (int ii = 0; ii < m && ii < CE_MAX_T; ++ii, ++k) {
                    sp[k] = J.sp_d + ((size_t)p * R + r0 + ii) * I;
                    q[k] = J.q_d + ((size_t)p * R + r0 + ii) * KBI;
                    y[k] = J.y_d + (((size_t)p * J.s3.MP + slot) * R + r0 + ii) * H;
                }
            gemv_group(J.ex[e]->w2, gi * J.g3, std::min(KBH, gi * J.g3 + J.g3), kt0, kt1, k, sp, q, y, 0, nx, pf3_on);
            (void)KT3;
        });
        P.tbar(tid, nullptr);
        // phase 4: per H block, sum of the partials x routing weight accumulated per token, written once
        static_items(KBH, tid, Pn, [&](int b) {
            alignas(64) float acc[CE_MAX_T][128];
            for (int c = 0; c < J.ntt; ++c)
                for (int i = 0; i < 8; ++i) _mm512_store_ps(acc[c] + 16 * i, _mm512_setzero_ps());
            for (int row = 0; row < R; ++row) {
                const int e = J.row_e[row];
                const Expert& E = *J.ex[e];
                float s = 0; for (int k = 0; k < KBI; ++k) s += J.xsb_d[(size_t)row * KBI + k];
                const int grp = e * J.ng3 + b / J.g3, np = J.s3.nparts(grp);
                const float* parts[2 * 64];
                int n = 0;
                for (int p = 0; p < NP; ++p)
                    for (int sl = 0; sl < np && n < 128; ++sl) parts[n++] = J.y_d + (((size_t)p * J.s3.MP + sl) * R + row) * H + b * 128;
                alignas(64) float yv[128];
                out_block_ptrs(parts, n, offc * s, E.w2.svh, b, yv);
                float* a = acc[J.tslot[J.tok[row]]];
                const __m512 wv = _mm512_set1_ps(J.w[row]);
                for (int j = 0; j < 8; ++j) _mm512_store_ps(a + 16 * j, _mm512_fmadd_ps(_mm512_load_ps(yv + 16 * j), wv, _mm512_load_ps(a + 16 * j)));
            }
            for (int c = 0; c < J.ntt; ++c) {
                store_row128(J.out, J.half, (size_t)J.tt[c] * H + b * 128, acc[c]);
            }
        });
    }
    // job end: only the caller waits; a worker never touches J after its increment
    if (tid != 0) {
        J.fin.fetch_add(1, std::memory_order_acq_rel);
        return;
    }
    Pool::spin_until([&] { return J.fin.load(std::memory_order_acquire) == Pn - 1; }, nullptr);
    J.t_ph[3] = now_ns();
}

void* aligned_zero(size_t bytes) {
    void* p = nullptr;
    if (posix_memalign(&p, 64, (bytes + 63) & ~size_t(63))) return nullptr;
    memset(p, 0, bytes);
    return p;
}

// pool + scratch
struct Engine {
    Pool pool;
    int H = 0, I = 0, NP = 1, max_rows = 0, rks = 0, g3 = 0;
    int32_t *sp_gu = nullptr, *sp_d = nullptr;
    float *q_gu = nullptr, *qsb_gu = nullptr, *y_gu = nullptr, *q_d = nullptr, *xsb_d = nullptr, *y_d = nullptr;
    // rks_: rows of each partial-slab set (sched 1: max_rows; sched 2: 2 x max_rows -> finer k splits for small jobs)
    bool alloc(int H_, int I_, int NP_, int R_, int rks_, bool need_yd) {
        H = H_; I = I_; NP = NP_; max_rows = R_; rks = rks_;
        const size_t R = R_, RK = rks_;
        sp_gu = (int32_t*)aligned_zero(sizeof(int32_t) * 2 * NP * R * H);
        q_gu = (float*)aligned_zero(sizeof(float) * 2 * NP * R * (H / 128));
        qsb_gu = (float*)aligned_zero(sizeof(float) * 2 * R * (H / 128));
        y_gu = (float*)aligned_zero(sizeof(float) * 2 * NP * RK * I);
        sp_d = (int32_t*)aligned_zero(sizeof(int32_t) * NP * R * I);
        q_d = (float*)aligned_zero(sizeof(float) * NP * R * (I / 128));
        xsb_d = (float*)aligned_zero(sizeof(float) * R * (I / 128));
        y_d = need_yd ? (float*)aligned_zero(sizeof(float) * NP * RK * H) : nullptr;
        return sp_gu && q_gu && qsb_gu && y_gu && sp_d && q_d && xsb_d && (y_d || !need_yd);
    }
    void release() {
        free(sp_gu); free(q_gu); free(qsb_gu); free(y_gu); free(sp_d); free(q_d); free(xsb_d); free(y_d);
        sp_gu = sp_d = nullptr; q_gu = qsb_gu = y_gu = q_d = xsb_d = y_d = nullptr;
    }
};

// ---- runtime ---------------------------------------------------------------------------------------------------------------
struct Slot {
    std::atomic<int> valid{0};
    int n_exp = 0;
    std::vector<Expert> ex;
    std::vector<uint8_t> host;
};

enum { OWN_FREE = 0, OWN_POOL = 1, OWN_WD = 2 };

enum StatIdx {
    S_JOBS = 0, S_RESCUES, S_ROWS, S_EXPERTS, S_BUSY_NS, S_MAX_NS, S_ERRORS, S_DEGRADED, S_DISCARDED, S_PH0, S_PH1, S_PH2, S_PH3,
    S_PH4, S_LAST_STATUS, S_CLAIM_LOST, S_WD_UNCLAIMED, S_WD_STUCK, S_SKEW_NS, S_HIST0, S_NSTATS = S_HIST0 + 8
};
// S_HIST0..+7: job wall-time histogram, bins < 50, 100, 200, 400, 800, 1600, 3200, >= 3200 us

// ---- profiling (EXL3_CPU_EXPERTS_PROF) ----------------------------------------------------------------------------------
// Written by the leader only (relaxed atomics, so the watchdog can read them for its log line), never by the GPU path.
constexpr int PB = 10;   // experts-per-job buckets 0..8, 9 = 9+
enum ProfIdx {
    PF_JOBS = 0, PF_IDLE_NS, PF_IDLE_N, PF_LAG_NS, PF_LAG_N, PF_LAG_MIN, PF_SKEW_NS, PF_SKEW_N, PF_REUSE1, PF_REUSE4, PF_REXP,
    PF_NP1, PF_SEQGAP, PF_EXPS,
    PF_B0,   // per bucket: cnt, wall (seen -> done), pre (seen -> pool start), ph0, ph1, ph2, ph34, post (end -> done), rows
    PF_NPROF = PF_B0 + PB * 9
};
enum { PBF_CNT = 0, PBF_WALL, PBF_PRE, PBF_PH0, PBF_PH1, PBF_PH2, PBF_PH34, PBF_POST, PBF_ROWS };

struct ProfRec {   // raw per-job record (cert_set_prof_file); 112 bytes
    uint32_t slot, seq, n_exp, R, T, NP, reuse1, reuse4;
    uint64_t t_pub_gpu;   // %globaltimer at publish
    uint64_t t_seen_rt;   // CLOCK_REALTIME when the leader saw the flag
    uint64_t t_seen, t_start, t_ph0, t_ph1, t_ph2, t_end, t_done;   // CLOCK_MONOTONIC
    uint64_t pad;
};
static_assert(sizeof(ProfRec) == 112, "ProfRec size");

struct Runtime {
    CeCfg cfg{};
    uint8_t* mbox = nullptr;
    bool own_mbox = false;
    CeLayout lay{};
    uint32_t* ready = nullptr;
    uint32_t* done = nullptr;
    CeHdr* hdr = nullptr;
    int32_t* m_tok = nullptr;
    float* m_w = nullptr;
    uint16_t* m_x = nullptr;
    float* res[2] = {nullptr, nullptr};
    Slot slots[CE_MAX_SLOTS];
    std::atomic<int> max_slot{0};    // 1 + highest registered slot
    Engine main, rescue;
    std::mutex rescue_mu;
    std::vector<int> cpus;
    std::thread leader_th, wd_th;
    std::atomic<int> quit{0}, quit_wd{0};
    alignas(64) std::atomic<int> owner{OWN_FREE};
    std::atomic<int> cur_slot{-1};
    std::atomic<uint64_t> claim_ns{0};
    std::atomic<int> in_job{0};
    std::atomic<uint64_t> hb_ns{0};
    std::atomic<int> degraded{0};
    std::atomic<int> dbg_freeze{0};
    std::atomic<int> dbg_stall{0};
    std::atomic<uint64_t> stats[S_NSTATS];
    uint32_t short_tsc = 2500, long_tsc = 125000;
    // profiling
    std::atomic<uint64_t> prof[PF_NPROF];
    std::vector<uint64_t> arr1;          // per-thread phase-1 end (leader reads after B2... after the job)
    uint64_t hist_bits[CE_MAX_SLOTS][4][8];   // per slot: expert bitsets of the last 4 jobs
    uint32_t hist_pos[CE_MAX_SLOTS];
    uint32_t last_seq[CE_MAX_SLOTS];
    std::vector<ProfRec> ring;
    std::atomic<uint64_t> ring_head{0};
    uint64_t ring_tail = 0;
    FILE* prof_fp = nullptr;
    std::mutex prof_mu;
    uint64_t t_last_done = 0;

    // ---- prefill job type (cpuexp_pf.h, integrate-pf): one job at a time, pseudo slot CE_PF_SLOT in the claim protocol -------
    // (integrate3: PrefillPlan / PFS_* = integrate-pf's PfPlan / PF_*, renamed: integrate2 has a PfPlan and PF_* of its own)
    struct PrefillPlan {
        int n = 0, R = 0;
        float limit = 0.f;
        uint32_t seq = 0;
        const CePfExpert* ex[CE_PF_MAX_JOBS];
        int32_t row0[CE_PF_MAX_JOBS + 1];
    };
    std::atomic<int> pf_on{0};       // 1 once cert_pf_attach() set everything below up
    uint8_t* pf_mbox = nullptr;
    CePfLayout pf_lay{};
    uint32_t* pf_ready = nullptr;
    uint32_t* pf_done = nullptr;
    CePfHdr* pf_hdr = nullptr;
    float* pf_w = nullptr;
    uint16_t* pf_x = nullptr;
    uint16_t* pf_res = nullptr;
    int pf_max_R = 0, pf_max_m = 0;
    uint64_t pf_wd_run_ns = 3000000000ull;
    void* pf_ctx = nullptr;          // GEMM-path kernel state for the main pool
    void* pf_ctx_rescue = nullptr;   // ... for the watchdog (1 thread, allocated at the first prefill rescue)
    PrefillPlan* pf_plan = nullptr;       // leader's plan buffer
    std::atomic<int> pf_busy{0};     // a prefill job is claimed and its done flag not yet released
    alignas(64) int32_t pf_abort = 0;   // watchdog -> a pool still inside a taken-over job: stop at the next work item
    int32_t pf_dbg_stall = 0;           // test hook (cert_debug 3): the last pool thread holds a gate/up item
    std::atomic<uint64_t> pf_stats[16];
    enum { PFS_JOBS = 0, PFS_RESCUES, PFS_ROWS, PFS_EXPERTS, PFS_BUSY_NS, PFS_MAX_NS, PFS_ERRORS, PFS_DISCARDED, PFS_PH_PREP, PFS_PH_GU,
           PFS_PH_DOWN, PFS_PH_WAIT, PFS_LAST_STATUS, PFS_LAST_NS, PFS_LAST_SEQ, PFS_NSTATS };

    bool pf_flag() const { return pf_on.load(std::memory_order_acquire) && __atomic_load_n(pf_ready, __ATOMIC_ACQUIRE); }
    void pf_release_done() { pf_busy.store(0, std::memory_order_release); __atomic_store_n(pf_done, 1u, __ATOMIC_RELEASE); }

    // Copy + validate the job table the plugin wrote into the prefill mailbox (CE_ST_* code).
    int pf_read_plan(PrefillPlan& p) {
        const CePfHdr* h = pf_hdr;
        const uint32_t s = h->slot, n = h->n_jobs, R = h->R;
        p.seq = h->seq; p.limit = h->limit; p.n = 0;
        p.R = (int)(R > (uint32_t)pf_max_R ? (uint32_t)pf_max_R : R);   // rows zeroed on a rejected job
        if (n > CE_PF_MAX_JOBS || R > (uint32_t)pf_max_R) return CE_ST_BAD_HDR;
        if (s >= CE_MAX_SLOTS || !slots[s].valid.load(std::memory_order_acquire)) return CE_ST_UNREGISTERED;
        const Slot& S = slots[s];
        int r = 0;
        for (uint32_t j = 0; j < n; ++j) {
            const CePfJobEnt je = h->jobs[j];
            if (je.e < 0 || je.e >= S.n_exp || !S.host[je.e]) return CE_ST_BAD_EXPERT;
            if (je.row0 != r || je.m < 1 || je.m > pf_max_m || r + je.m > (int)R) return CE_ST_BAD_ROWS;
            p.ex[j] = reinterpret_cast<const CePfExpert*>(&S.ex[je.e]);
            p.row0[j] = r;
            r += je.m;
        }
        if (r != (int)R) return CE_ST_BAD_ROWS;
        p.row0[n] = r;
        p.n = (int)n; p.R = r;
        return CE_ST_OK;
    }

    // Run a plan: on the main pool (rescue == false) or single-threaded on the calling thread. Returns wall ns; *st updated.
    uint64_t pf_execute(const PrefillPlan& p, int* st, bool rescue) {
        const uint64_t t0 = now_ns();
        if (*st != CE_ST_OK || p.n == 0) {
            if (*st != CE_ST_OK) memset(pf_res, 0, (size_t)2 * p.R * cfg.H);   // the GPU adds zeros for a rejected job
            return now_ns() - t0;
        }
        void* ctx = rescue ? pf_ctx_rescue : pf_ctx;
        CePfJob J{};
        J.ex = p.ex; J.row0 = p.row0; J.x = pf_x; J.w = pf_w; J.out = pf_res;
        J.abort = rescue ? nullptr : &pf_abort;
        J.stall = (!rescue && __atomic_load_n(&pf_dbg_stall, __ATOMIC_RELAXED) && main.pool.n > 1) ? &pf_dbg_stall : nullptr;
        J.stall_tid = main.pool.n - 1;
        J.limit = p.limit; J.n_exp = p.n; J.R = p.R;
        if (!ctx || cepf_begin(ctx, &J) != 0) {
            *st = CE_ST_BAD_ROWS;
            memset(pf_res, 0, (size_t)2 * p.R * cfg.H);
            return now_ns() - t0;
        }
        if (rescue) {
            cepf_work(ctx, 0);
        } else {
            main.pool.run([](Pool& P, int tid, void* c) { cepf_work(c, tid); P.barrier(tid); }, ctx);
        }
        uint64_t ph[4];
        cepf_phase_ns(ctx, ph, 1);
        for (int i = 0; i < 4; ++i) pf_stats[PFS_PH_PREP + i].fetch_add(ph[i], std::memory_order_relaxed);
        return now_ns() - t0;
    }

    void pf_note(int st, const PrefillPlan& p, uint64_t dt) {
        pf_stats[PFS_LAST_STATUS].store((uint64_t)st, std::memory_order_relaxed);
        pf_stats[PFS_LAST_NS].store(dt, std::memory_order_relaxed);
        pf_stats[PFS_LAST_SEQ].store(p.seq, std::memory_order_relaxed);
        if (st != CE_ST_OK) {
            const uint64_t k = pf_stats[PFS_ERRORS].fetch_add(1, std::memory_order_relaxed);
            if (k < 8) fprintf(stderr, "[cpuexp r%d] prefill job rejected (status %d): slot %u n_jobs %u R %u seq %u\n", cfg.rank, st,
                               pf_hdr->slot, pf_hdr->n_jobs, pf_hdr->R, pf_hdr->seq);
        }
        pf_stats[PFS_ROWS].fetch_add((uint64_t)p.R, std::memory_order_relaxed);
        pf_stats[PFS_EXPERTS].fetch_add((uint64_t)p.n, std::memory_order_relaxed);
        pf_stats[PFS_BUSY_NS].fetch_add(dt, std::memory_order_relaxed);
        uint64_t c = pf_stats[PFS_MAX_NS].load(std::memory_order_relaxed);
        while (dt > c && !pf_stats[PFS_MAX_NS].compare_exchange_weak(c, dt, std::memory_order_relaxed)) {}
    }

    // leader: claim + serve the pending prefill job on the main pool (same protocol as a decode slot)
    void serve_pf() {
        cur_slot.store(CE_PF_SLOT, std::memory_order_relaxed);
        claim_ns.store(now_ns(), std::memory_order_relaxed);
        int exp = OWN_FREE;
        if (!owner.compare_exchange_strong(exp, OWN_POOL, std::memory_order_acq_rel)) { st_add(S_CLAIM_LOST, 1); _mm_pause(); return; }
        if (!__atomic_load_n(pf_ready, __ATOMIC_ACQUIRE)) { owner.store(OWN_FREE, std::memory_order_release); return; }
        in_job.store(1, std::memory_order_relaxed);
        pf_busy.store(1, std::memory_order_release);
        __atomic_store_n(pf_ready, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&pf_abort, 0, __ATOMIC_RELEASE);   // the pool is ours again: a previous take-over is over
        int st = pf_read_plan(*pf_plan);
        const uint64_t dt = pf_execute(*pf_plan, &st, false);
        exp = OWN_POOL;
        if (owner.compare_exchange_strong(exp, OWN_FREE, std::memory_order_acq_rel)) {
            pf_hdr->status = (uint32_t)st; pf_hdr->rescued = 0; pf_hdr->done_seq = pf_plan->seq;
            pf_release_done();
            pf_stats[PFS_JOBS].fetch_add(1, std::memory_order_relaxed);
            pf_note(st, *pf_plan, dt);
        } else {
            pf_stats[PFS_DISCARDED].fetch_add(1, std::memory_order_relaxed);   // the watchdog served it while we were stuck
        }
    }

    // watchdog: compute the pending / stuck prefill job single-threaded (into the same result rows: the pool computes the same
    // values; a pool that resumes stops at its next work item and never writes again, pf_abort), then release the GPU wait
    void pf_rescue(const char* why) {
        __atomic_store_n(&pf_abort, 1, __ATOMIC_RELEASE);
        pf_busy.store(1, std::memory_order_release);
        __atomic_store_n(pf_ready, 0u, __ATOMIC_RELAXED);
        PrefillPlan* p = new PrefillPlan();
        int st = pf_read_plan(*p);
        if (!pf_ctx_rescue) pf_ctx_rescue = cepf_create(cfg.H, cfg.I, pf_max_R, CE_PF_MAX_JOBS, pf_max_m, 1);
        if (!pf_ctx_rescue && st == CE_ST_OK) st = CE_ST_SHUTDOWN;
        const uint64_t dt = pf_execute(*p, &st, true);
        pf_hdr->status = (uint32_t)st; pf_hdr->rescued = 1; pf_hdr->done_seq = p->seq;
        pf_release_done();
        const uint64_t n = pf_stats[PFS_RESCUES].fetch_add(1, std::memory_order_relaxed);
        pf_note(st, *p, dt);
        if (n < 16 || (n & 1023) == 0)
            fprintf(stderr, "[cpuexp r%d] watchdog prefill rescue #%lu (%s): slot %u, %d experts, %d rows, %.1f ms single-threaded\n",
                    cfg.rank, (unsigned long)(n + 1), why, pf_hdr->slot, p->n, p->R, dt / 1e6);
        delete p;
    }

    void st_add(int i, uint64_t v) { stats[i].fetch_add(v, std::memory_order_relaxed); }
    void st_max(int i, uint64_t v) {
        uint64_t c = stats[i].load(std::memory_order_relaxed);
        while (v > c && !stats[i].compare_exchange_weak(c, v, std::memory_order_relaxed)) {}
    }
    void pf_add(int i, uint64_t v) { prof[i].store(prof[i].load(std::memory_order_relaxed) + v, std::memory_order_relaxed); }

    int scan_ready(int cursor) const {
        const int ms = max_slot.load(std::memory_order_acquire);
        if (cursor >= 0 && cursor < ms && __atomic_load_n(&ready[cursor], __ATOMIC_ACQUIRE)) return cursor;
        for (int s = 0; s < ms; ++s)
            if (__atomic_load_n(&ready[s], __ATOMIC_ACQUIRE)) return s;
        return -1;
    }
    void release_done(int s) { __atomic_store_n(&done[(size_t)s * CE_DONE_STRIDE], 1u, __ATOMIC_RELEASE); }

    // Copy + validate the job published in the mailbox; returns a CE_ST_* code. On success fills the job arrays.
    struct Plan {
        int n_exp = 0, R = 0, T = 0, max_m = 0;
        float limit = 0.f;
        uint64_t touched[2] = {0, 0};   // bit t = token t has cold routes (CE_MAX_T <= 128)
        uint32_t seq = 0;
        uint64_t t_pub = 0;
        const Expert* ex[CE_MAX_JOBS];
        int eid[CE_MAX_JOBS];
        int row0[CE_MAX_JOBS + 1];
        int row_e[CE_MAX_ROWS];
        int tok[CE_MAX_ROWS];
        float w[CE_MAX_ROWS];
    };
    int read_plan(int s, Plan& p) {
        const int n_jobs = (int)hdr->n_jobs, R = (int)hdr->R, T = (int)hdr->T;
        p.limit = hdr->limit;
        p.seq = hdr->seq;
        p.t_pub = (uint64_t)hdr->t_pub_lo | ((uint64_t)hdr->t_pub_hi << 32);
        p.n_exp = 0; p.R = 0; p.touched[0] = p.touched[1] = 0; p.T = T; p.max_m = 0;
        if (T < 1 || T > cfg.max_T || T > CE_MAX_T) { p.T = T < 1 ? 0 : (T > CE_MAX_T ? CE_MAX_T : T); return CE_ST_BAD_HDR; }
        if (n_jobs < 0 || n_jobs > CE_MAX_JOBS || R < 0 || R > cfg.max_rows || R > CE_MAX_ROWS) return CE_ST_BAD_HDR;
        if (!slots[s].valid.load(std::memory_order_acquire)) return CE_ST_UNREGISTERED;
        if ((int)hdr->slot != s) return CE_ST_BAD_HDR;
        const Slot& S = slots[s];
        int r = 0;
        for (int j = 0; j < n_jobs; ++j) {
            const CeJobEnt je = hdr->jobs[j];
            if (je.e < 0 || je.e >= S.n_exp || !S.host[je.e]) return CE_ST_BAD_EXPERT;
            if (je.row0 != r || je.m < 1 || je.m > T || r + je.m > R) return CE_ST_BAD_ROWS;
            p.ex[j] = &S.ex[je.e];
            p.eid[j] = je.e;
            p.row0[j] = r;
            if (je.m > p.max_m) p.max_m = je.m;
            for (int i = 0; i < je.m; ++i) p.row_e[r + i] = j;
            r += je.m;
        }
        if (r != R) return CE_ST_BAD_ROWS;
        p.row0[n_jobs] = r;
        for (int i = 0; i < R; ++i) {
            const int t = m_tok[i];
            if (t < 0 || t >= T) return CE_ST_BAD_ROWS;
            p.tok[i] = t;
            p.w[i] = m_w[i];
            p.touched[t >> 6] |= 1ull << (t & 63);
        }
        p.n_exp = n_jobs; p.R = R;
        return CE_ST_OK;
    }

    void auto_ks(int threads, int n_exp, int R, int& ks_gu, int& ks_d) const {
        const int NBI = cfg.I / 128, NBH = cfg.H / 128;
        ks_gu = cfg.ks_gu > 0 ? cfg.ks_gu : (int)std::ceil(1.5 * threads / (2.0 * NBI * (n_exp > 0 ? n_exp : 1)));
        ks_d = cfg.ks_d > 0 ? cfg.ks_d : (int)std::ceil(1.5 * threads / ((double)NBH * (n_exp > 0 ? n_exp : 1)));
        const int kbh = cfg.H / 128, kbi = cfg.I / 128;
        ks_gu = ks_gu < 1 ? 1 : (ks_gu > 4 ? 4 : ks_gu);
        ks_d = ks_d < 1 ? 1 : (ks_d > 4 ? 4 : ks_d);
        if (ks_gu > kbh) ks_gu = kbh;
        if (ks_d > kbi) ks_d = kbi;
        while (ks_gu > 1 && ks_gu * R > cfg.max_rows) --ks_gu;   // partial slabs hold max_rows rows per pass
        while (ks_d > 1 && ks_d * R > cfg.max_rows) --ks_d;
    }

    int job_np(const Engine& E, const Plan& p) const {
        if (E.NP < 2) return 1;
        if (cfg.prec == 3) return p.max_m <= cfg.hilo_max_m ? 2 : 1;
        return 2;
    }

    struct ExecInfo { uint64_t t_start = 0, t_ph[4] = {0, 0, 0, 0}, t_end = 0; int NP = 1; };

    // Run a validated plan on an engine, writing res[sel]. Returns wall ns.
    uint64_t execute(Engine& E, const Plan& p, int sel, const std::atomic<int>* stall, ExecInfo* info = nullptr) {
        uint64_t t0 = now_ns();
        if (info) info->t_start = t0;
        if (p.R == 0) {   // nothing valid to compute: zero what the GPU may read
            for (int t = 0; t < p.T; ++t) memset(res[sel] + (size_t)t * cfg.H, 0, sizeof(float) * cfg.H);
            const uint64_t t1 = now_ns();
            if (info) { for (int i = 0; i < 4; ++i) info->t_ph[i] = t1; info->t_end = t1; }
            return t1 - t0;
        }
        const int NP = job_np(E, p);
        if (info) info->NP = NP;
        if (cfg.sched >= 2) {
            JobV2 J;
            J.ex = p.ex; J.n_exp = p.n_exp; J.row0 = p.row0; J.row_e = p.row_e; J.tok = p.tok; J.w = p.w; J.x = m_x;
            J.out = res[sel]; J.T = p.T; J.limit = p.limit; J.NP = NP; J.H = cfg.H; J.I = cfg.I; J.R = p.R;
            J.half = cfg.reserved[3] > 0 ? 1 : 0;   // fp16 result rows (res_sel bit 1)
            J.sp_gu = E.sp_gu; J.q_gu = E.q_gu; J.qsb_gu = E.qsb_gu; J.y_gu = E.y_gu;
            J.sp_d = E.sp_d; J.q_d = E.q_d; J.xsb_d = E.xsb_d; J.y_d = E.y_d;
            const int Pn = E.pool.n, NBI = cfg.I / 128, NBH = cfg.H / 128;
            J.P = Pn;
            J.g1 = std::max(1, std::min(NBI, cfg.g1));
            J.ng1 = (NBI + J.g1 - 1) / J.g1;
            J.s1.plan(p.n_exp * 2 * J.ng1, cfg.H / 128, Pn, p.R, E.rks);  // units = k-blocks; MP * R <= rks (NP <= allocated passes)
            if (cfg.reserved[2] > 0) J.s1.weigh(p.row0, J.ng1, NP, cfg.reserved[2], p.R, E.rks);   // cost-weighted split
            J.g3 = (cfg.g3 > 0 && E.y_d) ? std::min(NBH, cfg.g3) : 0;
            J.ng3 = J.g3 ? (NBH + J.g3 - 1) / J.g3 : 0;
            if (J.g3) J.s3.plan(p.n_exp * J.ng3, cfg.I / 128, Pn, p.R, E.rks);
            J.pf_lines = cfg.pf_lines;
            J.stall = stall;
            J.arr1 = (cfg.prof_every > 0 && &E == &main && (int)arr1.size() >= Pn) ? arr1.data() : nullptr;
            J.ntt = 0;
            for (int t = 0; t < p.T; ++t) {
                J.tslot[t] = -1;
                if ((p.touched[t >> 6] >> (t & 63)) & 1ull) { J.tslot[t] = J.ntt; J.tt[J.ntt++] = t; }
            }
            E.pool.run(job_fn_v2, &J);
            const uint64_t t1 = now_ns();
            st_add(S_PH0, J.t_ph[0] - t0); st_add(S_PH1, J.t_ph[1] - J.t_ph[0]); st_add(S_PH2, J.t_ph[2] - J.t_ph[1]);
            st_add(S_PH3, J.t_ph[3] - J.t_ph[2]);
            if (info) { for (int i = 0; i < 4; ++i) info->t_ph[i] = J.t_ph[i]; info->t_end = t1; }
            if (J.arr1) {
                uint64_t mn = UINT64_MAX, mx = 0;
                for (int i = 0; i < Pn; ++i) { mn = std::min(mn, arr1[i]); mx = std::max(mx, arr1[i]); }
                if (mx >= mn) { pf_add(PF_SKEW_NS, mx - mn); pf_add(PF_SKEW_N, 1); }
            }
            return t1 - t0;
        }
        Job J{};
        J.ex = p.ex; J.n_exp = p.n_exp; J.row0 = p.row0; J.row_e = p.row_e; J.tok = p.tok; J.w = p.w;
        J.x = m_x; J.out = res[sel]; J.touched[0] = p.touched[0]; J.touched[1] = p.touched[1]; J.T = p.T; J.limit = p.limit;
        auto_ks(E.pool.n, p.n_exp, p.R, J.ks_gu, J.ks_d);
        J.NP = NP; J.H = cfg.H; J.I = cfg.I; J.R = p.R; J.RKS = cfg.max_rows;
        J.sp_gu = E.sp_gu; J.q_gu = E.q_gu; J.qsb_gu = E.qsb_gu; J.y_gu = E.y_gu;
        J.sp_d = E.sp_d; J.q_d = E.q_d; J.xsb_d = E.xsb_d; J.y_d = E.y_d;
        J.stall = stall;
        E.pool.run(job_fn, &J);
        const uint64_t dt = now_ns() - t0;
        for (int i = 0; i < 5; ++i) st_add(S_PH0 + i, J.t_phase[i]);
        if (info) {
            uint64_t t = t0;
            for (int i = 0; i < 3; ++i) { t += J.t_phase[i]; info->t_ph[i] = t; }
            info->t_ph[3] = t + J.t_phase[3] + J.t_phase[4];
            info->t_end = t0 + dt;
        }
        return dt;
    }

    void note_status(int st) {
        stats[S_LAST_STATUS].store((uint64_t)st, std::memory_order_relaxed);
        if (st != CE_ST_OK) {
            const uint64_t n = stats[S_ERRORS].fetch_add(1, std::memory_order_relaxed);
            if (n < 8) fprintf(stderr, "[cpuexp r%d] job rejected (status %d): hdr slot %u n_jobs %u R %u T %u\n", cfg.rank, st,
                               hdr->slot, hdr->n_jobs, hdr->R, hdr->T);
        }
    }
    void hist(uint64_t ns) {
        const uint64_t us = ns / 1000;
        int b = us < 50 ? 0 : us < 100 ? 1 : us < 200 ? 2 : us < 400 ? 3 : us < 800 ? 4 : us < 1600 ? 5 : us < 3200 ? 6 : 7;
        st_add(S_HIST0 + b, 1);
    }

    // profiling: one job served by the pool
    void prof_job(int s, const Plan& p, const ExecInfo& xi, uint64_t t_seen, uint64_t t_seen_rt, uint64_t t_done) {
        const int b = p.n_exp < PB - 1 ? p.n_exp : PB - 1;
        const int o = PF_B0 + b * 9;
        pf_add(PF_JOBS, 1);
        pf_add(PF_EXPS, (uint64_t)p.n_exp);
        pf_add(o + PBF_CNT, 1);
        pf_add(o + PBF_WALL, t_done - t_seen);
        pf_add(o + PBF_PRE, xi.t_start - t_seen);
        pf_add(o + PBF_PH0, xi.t_ph[0] - xi.t_start);
        pf_add(o + PBF_PH1, xi.t_ph[1] - xi.t_ph[0]);
        pf_add(o + PBF_PH2, xi.t_ph[2] - xi.t_ph[1]);
        pf_add(o + PBF_PH34, xi.t_ph[3] - xi.t_ph[2]);
        pf_add(o + PBF_POST, t_done - xi.t_ph[3]);
        pf_add(o + PBF_ROWS, (uint64_t)p.R);
        if (xi.NP == 1) pf_add(PF_NP1, 1);
        if (t_last_done && t_seen > t_last_done && t_seen - t_last_done < 50000000ull) { pf_add(PF_IDLE_NS, t_seen - t_last_done); pf_add(PF_IDLE_N, 1); }
        if (p.t_pub) {
            const int64_t lag = (int64_t)t_seen_rt - (int64_t)p.t_pub;
            if (lag > -100000000ll && lag < 100000000ll) {
                pf_add(PF_LAG_NS, (uint64_t)(lag + 1000000000ll));   // biased (keeps the sum unsigned); the log subtracts it
                pf_add(PF_LAG_N, 1);
                const uint64_t biased = (uint64_t)(lag + 1000000000ll), mn = prof[PF_LAG_MIN].load(std::memory_order_relaxed);
                if (mn == 0 || biased < mn) prof[PF_LAG_MIN].store(biased, std::memory_order_relaxed);
            }
        }
        // same-layer expert reuse: vs the previous job of this slot, and vs the last 4
        if (s >= 0 && s < CE_MAX_SLOTS) {
            uint64_t cur[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int j = 0; j < p.n_exp; ++j) { const int e = p.eid[j]; if (e >= 0 && e < 512) cur[e >> 6] |= 1ull << (e & 63); }
            const uint32_t hp = hist_pos[s];
            uint32_t r1 = 0, r4 = 0;
            for (int w = 0; w < 8; ++w) {
                const uint64_t last = hist_bits[s][(hp + 3) & 3][w];
                const uint64_t any = hist_bits[s][0][w] | hist_bits[s][1][w] | hist_bits[s][2][w] | hist_bits[s][3][w];
                r1 += (uint32_t)__builtin_popcountll(cur[w] & last);
                r4 += (uint32_t)__builtin_popcountll(cur[w] & any);
            }
            for (int w = 0; w < 8; ++w) hist_bits[s][hp & 3][w] = cur[w];
            hist_pos[s] = hp + 1;
            if (hp >= 4) { pf_add(PF_REUSE1, r1); pf_add(PF_REUSE4, r4); pf_add(PF_REXP, (uint64_t)p.n_exp); }
            if (last_seq[s] && p.seq != last_seq[s] + 1) pf_add(PF_SEQGAP, 1);
            last_seq[s] = p.seq;
            if (!ring.empty()) {
                const uint64_t h = ring_head.load(std::memory_order_relaxed);
                ProfRec& r = ring[h % ring.size()];
                r.slot = (uint32_t)s; r.seq = p.seq; r.n_exp = (uint32_t)p.n_exp; r.R = (uint32_t)p.R; r.T = (uint32_t)p.T;
                r.NP = (uint32_t)xi.NP; r.reuse1 = r1; r.reuse4 = r4; r.t_pub_gpu = p.t_pub; r.t_seen_rt = t_seen_rt;
                r.t_seen = t_seen; r.t_start = xi.t_start; r.t_ph0 = xi.t_ph[0]; r.t_ph1 = xi.t_ph[1]; r.t_ph2 = xi.t_ph[2];
                r.t_end = xi.t_ph[3]; r.t_done = t_done; r.pad = 0;
                ring_head.store(h + 1, std::memory_order_release);
            }
        }
    }

    // ---- leader: polls the flags, runs jobs on the main pool --------------------------------------------------------------
    void leader_main() {
        if (!cpus.empty()) pin_to(cpus[0]);
        int cursor = 0;
        uint64_t last_job = now_ns(), last_log = now_ns(), log_jobs = 0, log_busy = 0;
        Plan* plan = new Plan();
        const bool prof_on = cfg.prof_every > 0;
        while (!quit.load(std::memory_order_relaxed)) {
            if (dbg_freeze.load(std::memory_order_relaxed)) { sleep_ns(100000); continue; }   // simulated dead leader (no heartbeat)
            const uint64_t now = now_ns();
            hb_ns.store(now, std::memory_order_relaxed);
            if (cfg.log_s > 0 && now - last_log > (uint64_t)cfg.log_s * 1000000000ull) {
                const uint64_t j = stats[S_JOBS].load(), b = stats[S_BUSY_NS].load();
                if (j > log_jobs)
                    fprintf(stderr, "[cpuexp r%d] %lu jobs (+%lu, mean %.1f us), rows %lu, rescues %lu, errors %lu, degraded %lu\n", cfg.rank,
                            (unsigned long)j, (unsigned long)(j - log_jobs), (b - log_busy) / 1000.0 / (double)(j - log_jobs),
                            (unsigned long)stats[S_ROWS].load(), (unsigned long)stats[S_RESCUES].load(),
                            (unsigned long)stats[S_ERRORS].load(), (unsigned long)stats[S_DEGRADED].load());
                log_jobs = j; log_busy = b; last_log = now;
            }
            int s = scan_ready(cursor);
            if (s < 0 && pf_flag()) {   // integrate-pf: the prefill job (decode slots first; both never pend at once per rank)
                serve_pf();
                t_last_done = 0;   // integrate3 (PROF): a prefill job between two decode jobs is not decode idle time
                last_job = now_ns();
                hb_ns.store(last_job, std::memory_order_relaxed);
                in_job.store(0, std::memory_order_release);
                continue;
            }
            if (s < 0) {
                const bool active = now - last_job < (uint64_t)cfg.spin_ns;
                if (g_has_mwaitx) {
                    monitorx_arm(&ready[cursor < CE_MAX_SLOTS ? cursor : 0]);
                    if (scan_ready(cursor) >= 0) continue;
                    mwaitx_only(active ? short_tsc : long_tsc);
                } else if (active) {
                    for (int i = 0; i < 32; ++i) _mm_pause();
                } else {
                    sleep_ns(20000);
                }
                continue;
            }
            const uint64_t t_seen = now_ns();
            const uint64_t t_seen_rt = prof_on ? realtime_ns() : 0;
            // claim: the watchdog may own it (rescue in progress) -> back off
            cur_slot.store(s, std::memory_order_relaxed);
            claim_ns.store(t_seen, std::memory_order_relaxed);
            int exp = OWN_FREE;
            if (!owner.compare_exchange_strong(exp, OWN_POOL, std::memory_order_acq_rel)) { st_add(S_CLAIM_LOST, 1); _mm_pause(); continue; }
            if (!__atomic_load_n(&ready[s], __ATOMIC_ACQUIRE)) {   // served meanwhile (by the watchdog)
                owner.store(OWN_FREE, std::memory_order_release);
                continue;
            }
            in_job.store(1, std::memory_order_relaxed);
            __atomic_store_n(&ready[s], 0u, __ATOMIC_RELAXED);
            const int st = read_plan(s, *plan);
            note_status(st);
            if (st != CE_ST_OK) plan->R = 0;
            ExecInfo xi;
            const uint64_t dt = execute(main, *plan, 0, &dbg_stall, &xi);
            exp = OWN_POOL;
            if (owner.compare_exchange_strong(exp, OWN_FREE, std::memory_order_acq_rel)) {
                hdr->res_sel = (cfg.sched >= 2 && cfg.reserved[3] > 0) ? 2u : 0u; hdr->status = (uint32_t)st;   // bit 1 = fp16 rows
                release_done(s);
                const uint64_t t_done = now_ns();
                st_add(S_JOBS, 1); st_add(S_ROWS, plan->R); st_add(S_EXPERTS, plan->n_exp); st_add(S_BUSY_NS, dt); st_max(S_MAX_NS, dt);
                hist(dt);
                if (prof_on) prof_job(s, *plan, xi, t_seen, t_seen_rt, t_done);
                t_last_done = t_done;
            } else {
                st_add(S_DISCARDED, 1);   // the watchdog rescued this job while we were stuck: drop our late result
            }
            last_job = now_ns();
            hb_ns.store(last_job, std::memory_order_relaxed);   // before in_job drops: a long job is not a dead leader
            in_job.store(0, std::memory_order_release);
            int nx = s + 1;
            cursor = nx < max_slot.load(std::memory_order_relaxed) ? nx : 0;
        }
        delete plan;
    }

    // ---- watchdog: releases GPU waits nobody serves, computing the job itself (single thread, res1) ------------------------
    bool ensure_rescue_engine() {
        if (rescue.sp_gu) return true;
        rescue.pool.n = 1;
        rescue.pool.setup_groups(nullptr);
        rescue.pool.tree = cfg.barrier >= 2 ? 1 : 0;
        // integrate3 fix (integrate2 bug): sched 1's phase 3 writes the down partials into y_d, so the rescue engine needs it
        // exactly like the main engine (cert_create: v2 ? g3 > 0 : true); integrate2 passed `sched >= 2 && g3 > 0` -> y_d = NULL
        // under sched 1 and the first watchdog rescue segfaulted (integrate2's CPU test exercises the watchdog under sched 2 only)
        return rescue.alloc(cfg.H, cfg.I, cfg.prec >= 2 ? 2 : 1, cfg.max_rows, cfg.sched >= 2 ? 2 * cfg.max_rows : cfg.max_rows,
                            cfg.sched >= 2 ? cfg.g3 > 0 : true);
    }
    void rescue_job(int s, const char* why) {
        if (s == CE_PF_SLOT) { pf_rescue(why); return; }
        Plan* plan = new Plan();
        __atomic_store_n(&ready[s], 0u, __ATOMIC_RELAXED);
        int st = read_plan(s, *plan);
        note_status(st);
        if (st != CE_ST_OK) plan->R = 0;
        if (!ensure_rescue_engine()) { st = CE_ST_SHUTDOWN; plan->R = 0; }
        const uint64_t dt = execute(rescue, *plan, 1, nullptr);
        hdr->res_sel = (cfg.sched >= 2 && cfg.reserved[3] > 0) ? 3u : 1u; hdr->status = (uint32_t)st;   // bit 1 = fp16 rows
        release_done(s);
        const uint64_t n = stats[S_RESCUES].fetch_add(1, std::memory_order_relaxed);
        if (n < 16 || (n & 1023) == 0)
            fprintf(stderr, "[cpuexp r%d] watchdog rescue #%lu (%s): slot %d, %d experts, %d rows, %.1f ms single-threaded\n", cfg.rank,
                    (unsigned long)(n + 1), why, s, plan->n_exp, plan->R, dt / 1e6);
        delete plan;
    }

    // profiling summary line (watchdog thread): deltas since the previous line
    uint64_t prof_prev[PF_NPROF] = {};
    void prof_log() {
        uint64_t c[PF_NPROF];
        for (int i = 0; i < PF_NPROF; ++i) c[i] = prof[i].load(std::memory_order_relaxed);
        const uint64_t nj = c[PF_JOBS] - prof_prev[PF_JOBS];
        if (nj == 0) return;
        auto d = [&](int i) { return (double)(c[i] - prof_prev[i]); };
        double wall = 0, pre = 0, p0 = 0, p1 = 0, p2 = 0, p34 = 0, post = 0, rows = 0;
        char buck[512]; int bo = 0;
        for (int b = 0; b < PB; ++b) {
            const int o = PF_B0 + b * 9;
            const double n = d(o + PBF_CNT);
            wall += d(o + PBF_WALL); pre += d(o + PBF_PRE); p0 += d(o + PBF_PH0); p1 += d(o + PBF_PH1); p2 += d(o + PBF_PH2);
            p34 += d(o + PBF_PH34); post += d(o + PBF_POST); rows += d(o + PBF_ROWS);
            if (n > 0 && bo < (int)sizeof(buck) - 64)
                bo += snprintf(buck + bo, sizeof(buck) - bo, " %d%s:%.0f@%.0f/%.0f", b, b == PB - 1 ? "+" : "", n, d(o + PBF_WALL) / n / 1e3,
                               d(o + PBF_PH1) / n / 1e3 + d(o + PBF_PH34) / n / 1e3);
        }
        buck[bo] = 0;
        const double n = (double)nj;
        const double lagn = d(PF_LAG_N), lag = lagn > 0 ? (d(PF_LAG_NS) - lagn * 1e9) / lagn / 1e3 : 0;
        const double lagmin = c[PF_LAG_MIN] ? ((double)c[PF_LAG_MIN] - 1e9) / 1e3 : 0;
        const double rexp = d(PF_REXP);
        fprintf(stderr, "[cpuexp r%d prof] %.0f jobs, %.2f exp/job, %.1f rows/job | us/job: seen->done %.1f = pre %.1f + ph0 %.1f + ph1 %.1f + "
                        "ph2 %.1f + ph34 %.1f + post %.1f | idle between jobs %.0f us | pub->seen lag mean %.1f min %.1f us (clock offset "
                        "included) | ph1 skew %.1f us | reuse prev %.0f%% last4 %.0f%% | int8-only %.0f%% | seq gaps %.0f | n_exp:jobs@wall/gemv%s\n",
                cfg.rank, n, d(PF_EXPS) / n, rows / n, wall / n / 1e3, pre / n / 1e3,
                p0 / n / 1e3, p1 / n / 1e3, p2 / n / 1e3, p34 / n / 1e3, post / n / 1e3,
                d(PF_IDLE_N) > 0 ? d(PF_IDLE_NS) / d(PF_IDLE_N) / 1e3 : 0.0, lag, lagmin,
                d(PF_SKEW_N) > 0 ? d(PF_SKEW_NS) / d(PF_SKEW_N) / 1e3 : 0.0,
                rexp > 0 ? 100.0 * d(PF_REUSE1) / rexp : 0.0, rexp > 0 ? 100.0 * d(PF_REUSE4) / rexp : 0.0, 100.0 * d(PF_NP1) / n,
                d(PF_SEQGAP), buck);
        for (int i = 0; i < PF_NPROF; ++i) prof_prev[i] = c[i];
        prof[PF_LAG_MIN].store(0, std::memory_order_relaxed);   // per-window minimum
    }
    void prof_flush() {
        std::lock_guard<std::mutex> lk(prof_mu);
        if (!prof_fp || ring.empty()) return;
        const uint64_t h = ring_head.load(std::memory_order_acquire);
        if (h - ring_tail > ring.size()) ring_tail = h - ring.size();   // overrun: drop the oldest
        while (ring_tail < h) {
            const uint64_t n = std::min<uint64_t>(h - ring_tail, ring.size() - ring_tail % ring.size());
            fwrite(&ring[ring_tail % ring.size()], sizeof(ProfRec), n, prof_fp);
            ring_tail += n;
        }
        fflush(prof_fp);
    }

    void wd_main() {
        int seen_slot = -1;
        uint64_t seen_ns = 0;
        uint64_t next_log = (uint64_t)std::max(0, cfg.prof_every), last_flush = now_ns();
        while (!quit_wd.load(std::memory_order_relaxed)) {
            const bool deg = degraded.load(std::memory_order_relaxed);
            sleep_ns(deg || seen_slot >= 0 ? 20000 : cfg.wd_poll_ns);
            const uint64_t now = now_ns();
            if (cfg.prof_every > 0) {
                const uint64_t j = prof[PF_JOBS].load(std::memory_order_relaxed);
                if (j >= next_log) { prof_log(); next_log = j + (uint64_t)cfg.prof_every; }
                if (prof_fp && now - last_flush > 200000000ull) { prof_flush(); last_flush = now; }
            }
            const int own = owner.load(std::memory_order_acquire);
            if (own == OWN_POOL) {
                seen_slot = -1;
                const uint64_t run_lim = cur_slot.load(std::memory_order_relaxed) == CE_PF_SLOT ? pf_wd_run_ns : (uint64_t)cfg.wd_run_ns;
                if (older_than(now, claim_ns.load(std::memory_order_relaxed), run_lim)) {
                    int exp = OWN_POOL;
                    if (owner.compare_exchange_strong(exp, OWN_WD, std::memory_order_acq_rel)) {
                        st_add(S_WD_STUCK, 1);
                        if (!degraded.exchange(1)) st_add(S_DEGRADED, 1);
                        std::lock_guard<std::mutex> lk(rescue_mu);
                        rescue_job(cur_slot.load(), "pool stuck inside a job");
                        owner.store(OWN_FREE, std::memory_order_release);
                    }
                }
                continue;
            }
            if (own != OWN_FREE) continue;
            // leader heartbeat: a leader that stopped polling (dead / frozen) puts us in degraded mode
            if (older_than(now, hb_ns.load(std::memory_order_relaxed), (uint64_t)cfg.wd_claim_ns)) {
                if (!degraded.exchange(1)) st_add(S_DEGRADED, 1);
            } else if (deg && !in_job.load(std::memory_order_acquire)) {
                degraded.store(0);
                fprintf(stderr, "[cpuexp r%d] pool serving again (watchdog leaves degraded mode)\n", cfg.rank);
            }
            int s = scan_ready(-1);
            if (s < 0 && pf_flag()) s = CE_PF_SLOT;
            if (s < 0) { seen_slot = -1; continue; }
            if (s != seen_slot) { seen_slot = s; seen_ns = now; }
            if (!degraded.load(std::memory_order_relaxed) && !older_than(now, seen_ns, (uint64_t)cfg.wd_claim_ns)) continue;
            int exp = OWN_FREE;
            if (!owner.compare_exchange_strong(exp, OWN_WD, std::memory_order_acq_rel)) continue;
            if (s == CE_PF_SLOT ? pf_flag() : __atomic_load_n(&ready[s], __ATOMIC_ACQUIRE) != 0) {
                st_add(S_WD_UNCLAIMED, 1);
                std::lock_guard<std::mutex> lk(rescue_mu);
                rescue_job(s, degraded.load() ? "degraded mode" : "job unclaimed");
            }
            owner.store(OWN_FREE, std::memory_order_release);
            seen_slot = -1;
        }
        if (cfg.prof_every > 0) prof_log();
        prof_flush();
        // drain: answer every outstanding flag so no GPU wait can outlive the runtime (results undefined after shutdown)
        const int ms = max_slot.load();
        for (int s = 0; s < ms; ++s)
            if (__atomic_load_n(&ready[s], __ATOMIC_ACQUIRE)) {
                __atomic_store_n(&ready[s], 0u, __ATOMIC_RELAXED);
                hdr->status = CE_ST_SHUTDOWN; hdr->res_sel = 1;
                release_done(s);
            }
        if (pf_flag()) {
            __atomic_store_n(pf_ready, 0u, __ATOMIC_RELAXED);
            pf_hdr->status = CE_ST_SHUTDOWN;
            pf_release_done();
        }
    }
};

}  // namespace

extern "C" {

// 1 = tables + constants verified against the reference bit layout (no threads, no memory)
int cert_selftest() {
    init_consts();
    if (!build_tables()) return 0;
    // multishift extraction vs reference state decode on a pseudo-random tile
    alignas(64) uint16_t tile[48];
    uint32_t x = 12345u;
    for (int i = 0; i < 48; ++i) { x = x * 1664525u + 1013904223u; tile[i] = (uint16_t)(x >> 16); }
    const __m512i p0 = _mm512_loadu_si512(tile), p1 = _mm512_maskz_loadu_epi32(0x00FF, tile + 32);
    const __mmask64 keep = 0x3333333333333333ull;
    for (int ah = 0; ah < 8; ++ah) {
        const __m512i S = _mm512_permutex2var_epi32(p0, _mm512_load_si512(MS_IDX[ah]), p1);
        for (int ps = 0; ps < 2; ++ps) {
            alignas(64) uint32_t st[16];
            _mm512_store_si512(st, _mm512_maskz_multishift_epi64_epi8(keep, _mm512_load_si512(MS_CTL[ah * 2 + ps]), S));
            const int a = ah >> 1, h = ah & 1;
            for (int i = 0; i < 8; ++i)
                for (int d = 0; d < 2; ++d) {
                    const int t = 4 * i + a, p = 8 * t + 4 * h + 2 * ps + d;
                    if (st[2 * i + d] != ref_state(tile, p)) return 0;
                }
        }
    }
    return 1;
}
float cert_c0() { init_consts(); return C0; }
int cert_has_mwaitx() { return cpu_has_mwaitx() ? 1 : 0; }
size_t cert_mbox_bytes(int H, int max_T) { return ce_layout(H, max_T).total; }
size_t cert_mbox_offset(int H, int max_T, int which) {
    CeLayout L = ce_layout(H, max_T);
    const size_t o[] = {L.ready, L.done, L.hdr, L.tok, L.w, L.x, L.res0, L.res1, L.total};
    return (which >= 0 && which < 9) ? o[which] : 0;
}
int cert_nstats() { return S_NSTATS; }
int cert_nprof() { return PF_NPROF; }
int cert_cfg_size() { return (int)sizeof(CeCfg); }
int cert_desc_size() { return (int)sizeof(CeExpertDesc); }
int cert_hdr_size() { return (int)sizeof(CeHdr); }
int cert_profrec_size() { return (int)sizeof(ProfRec); }
int cert_version() { return 2; }

// mbox: the pinned mapped mailbox (NULL = allocate a private one, CPU-only tests); cpus[ncpus]: pool threads, thread 0 = leader
void* cert_create(void* mbox, size_t mbox_bytes, const CeCfg* cfg, const int* cpus, int ncpus) {
    if (!cfg || ncpus < 1 || ncpus > MAXT || cfg->H % 1024 || cfg->I % 128 || cfg->max_T < 1 || cfg->max_T > CE_MAX_T ||
        cfg->max_rows < 1 || cfg->max_rows > CE_MAX_ROWS || cfg->prec < 1 || cfg->prec > 3) {
        fprintf(stderr, "cpuexp: bad config\n");
        return nullptr;
    }
    if (!cert_selftest()) { fprintf(stderr, "cpuexp: table self-test FAILED\n"); return nullptr; }
    calibrate_tsc();
    Runtime* rt = new Runtime();
    rt->cfg = *cfg;
    if (rt->cfg.sched < 1) rt->cfg.sched = 1;
    if (rt->cfg.g1 < 1) rt->cfg.g1 = 1;
    if (rt->cfg.g3 < 0) rt->cfg.g3 = 0;
    if (rt->cfg.kch_kb < 1) rt->cfg.kch_kb = 24;
    if (rt->cfg.hilo_max_m < 0) rt->cfg.hilo_max_m = 0;
    if (rt->cfg.barrier < 1) rt->cfg.barrier = 2;
    rt->lay = ce_layout(cfg->H, cfg->max_T);
    if (mbox) {
        if (mbox_bytes < rt->lay.total) { fprintf(stderr, "cpuexp: mailbox too small\n"); delete rt; return nullptr; }
        rt->mbox = (uint8_t*)mbox;
    } else {
        void* p = nullptr;
        if (posix_memalign(&p, 4096, rt->lay.total)) { delete rt; return nullptr; }
        memset(p, 0, rt->lay.total);
        rt->mbox = (uint8_t*)p; rt->own_mbox = true;
    }
    rt->ready = (uint32_t*)(rt->mbox + rt->lay.ready);
    rt->done = (uint32_t*)(rt->mbox + rt->lay.done);
    rt->hdr = (CeHdr*)(rt->mbox + rt->lay.hdr);
    rt->m_tok = (int32_t*)(rt->mbox + rt->lay.tok);
    rt->m_w = (float*)(rt->mbox + rt->lay.w);
    rt->m_x = (uint16_t*)(rt->mbox + rt->lay.x);
    rt->res[0] = (float*)(rt->mbox + rt->lay.res0);
    rt->res[1] = (float*)(rt->mbox + rt->lay.res1);
    for (int i = 0; i < S_NSTATS; ++i) rt->stats[i].store(0);
    for (int i = 0; i < PF_NPROF; ++i) rt->prof[i].store(0);
    memset(rt->hist_bits, 0, sizeof(rt->hist_bits));
    memset(rt->hist_pos, 0, sizeof(rt->hist_pos));
    memset(rt->last_seq, 0, sizeof(rt->last_seq));
    g_has_mwaitx = cfg->mwaitx && cpu_has_mwaitx();
    g_mwait_hint = (unsigned)cfg->mwait_hint & 0xFFu;
    if (cfg->pfd >= 0) g_pfd = cfg->pfd;
    g_kch_kb = rt->cfg.kch_kb;
    g_pf_hint = rt->cfg.reserved[1] > 0 ? (int)std::min<int64_t>(rt->cfg.reserved[1] - 1, 2) : 1;  // 1 = T1, 2 = T0, 3 = NTA; 0 = default T0
    g_pfd2 = cfg->pfd > 0 ? cfg->pfd : 8;
    rt->short_tsc = (uint32_t)std::max(100.0, cfg->lead_short_ns * g_tsc_per_ns);
    rt->long_tsc = (uint32_t)std::min(4.0e9, std::max(1000.0, cfg->lead_long_ns * g_tsc_per_ns));
    rt->cpus.assign(cpus, cpus + ncpus);
    if (rt->cfg.prof_every > 0) rt->arr1.assign(ncpus, 0);
    Engine& E = rt->main;
    E.pool.n = ncpus;
    E.pool.wc.spin_ns = (uint64_t)cfg->spin_ns;
    E.pool.wc.mwait_tsc = rt->short_tsc;
    E.pool.last_active.v.store(now_ns());
    E.pool.setup_groups(cpus);
    E.pool.tree = rt->cfg.barrier >= 2 ? 1 : 0;
    const bool v2 = rt->cfg.sched >= 2;
    if (!E.alloc(cfg->H, cfg->I, cfg->prec >= 2 ? 2 : 1, cfg->max_rows, v2 ? 2 * cfg->max_rows : cfg->max_rows, v2 ? rt->cfg.g3 > 0 : true)) {
        fprintf(stderr, "cpuexp: scratch alloc failed\n"); delete rt; return nullptr;
    }
    const int gen0 = E.pool.gen.v.load();
    for (int i = 1; i < ncpus; ++i) {
        const int cpu = cpus[i];
        E.pool.th.emplace_back([rt, i, cpu, gen0] { pin_to(cpu); rt->main.pool.worker(i, gen0); });
    }
    rt->hb_ns.store(now_ns());
    rt->leader_th = std::thread([rt] { rt->leader_main(); });
    rt->wd_th = std::thread([rt] { rt->wd_main(); });
    const char* pn[] = {"?", "int8", "hi/lo int8", "auto"};
    fprintf(stderr, "[cpuexp r%d] runtime up (integrate3): %d threads (cpus %d..%d, %d CCD groups), prec %s, sched %d (g1 %d, g3 %d, "
                    "kch %d KiB, pf %d lines, %s barrier), H %d I %d, max T %d rows %d, mwaitx %d, watchdog claim %.0f ms run %.0f ms, "
                    "prof %d\n", cfg->rank, ncpus, cpus[0], cpus[ncpus - 1], E.pool.ngroups, pn[cfg->prec], rt->cfg.sched, rt->cfg.g1,
            rt->cfg.g3, rt->cfg.kch_kb, rt->cfg.pf_lines, E.pool.tree ? "tree" : "counter", cfg->H, cfg->I, cfg->max_T, cfg->max_rows,
            g_has_mwaitx ? 1 : 0, cfg->wd_claim_ns / 1e6, cfg->wd_run_ns / 1e6, rt->cfg.prof_every);
    return rt;
}

void* cert_mbox(void* vrt) { return ((Runtime*)vrt)->mbox; }

// table[n_exp]: per local expert; trellis pointers NULL for experts that are not host-resident. Copied; may be called while
// the runtime is serving other slots (publishes with release semantics).
int cert_register_slot(void* vrt, int slot, int n_exp, const CeExpertDesc* table, int layout) {
    Runtime* rt = (Runtime*)vrt;
    if (slot < 0 || slot >= CE_MAX_SLOTS || n_exp < 1 || n_exp > CE_MAX_JOBS || rt->slots[slot].valid.load()) return -1;
    Slot& S = rt->slots[slot];
    S.n_exp = n_exp;
    S.ex.assign(n_exp, Expert{});
    S.host.assign(n_exp, 0);
    int nh = 0;
    for (int e = 0; e < n_exp; ++e) {
        const CeExpertDesc& d = table[e];
        if (!d.g_tr || !d.u_tr || !d.d_tr || !d.g_suh || !d.g_svh || !d.u_suh || !d.u_svh || !d.d_suh || !d.d_svh) continue;
        S.ex[e].w1 = Lin{d.g_tr, d.g_suh, d.g_svh, rt->cfg.H, rt->cfg.I, layout, 0};
        S.ex[e].w3 = Lin{d.u_tr, d.u_suh, d.u_svh, rt->cfg.H, rt->cfg.I, layout, 0};
        S.ex[e].w2 = Lin{d.d_tr, d.d_suh, d.d_svh, rt->cfg.I, rt->cfg.H, layout, 0};
        S.host[e] = 1; ++nh;
    }
    S.valid.store(1, std::memory_order_release);
    int cur = rt->max_slot.load();
    while (slot + 1 > cur && !rt->max_slot.compare_exchange_weak(cur, slot + 1)) {}
    return nh;
}

void cert_stats(void* vrt, uint64_t* out, int n) {
    Runtime* rt = (Runtime*)vrt;
    for (int i = 0; i < n && i < S_NSTATS; ++i) out[i] = rt->stats[i].load(std::memory_order_relaxed);
}
void cert_prof(void* vrt, uint64_t* out, int n) {
    Runtime* rt = (Runtime*)vrt;
    for (int i = 0; i < n && i < PF_NPROF; ++i) out[i] = rt->prof[i].load(std::memory_order_relaxed);
}
// raw per-job records (ProfRec, binary) appended to `path` by the watchdog thread every ~200 ms; needs prof_every > 0.
// ring = records kept in memory between flushes. 0 = ok.
int cert_set_prof_file(void* vrt, const char* path, int ring) {
    Runtime* rt = (Runtime*)vrt;
    std::lock_guard<std::mutex> lk(rt->prof_mu);
    if (rt->cfg.prof_every <= 0 || !path || !*path) return -1;
    if (rt->prof_fp) return -2;
    FILE* f = fopen(path, "ab");
    if (!f) return -3;
    rt->ring.assign((size_t)std::max(1024, ring), ProfRec{});
    rt->ring_tail = rt->ring_head.load();
    rt->prof_fp = f;
    return 0;
}

// test hooks: 0 = clear, 1 = freeze the leader (no claims, no heartbeat), 2 = stall the last pool thread inside the next jobs,
// 3 = (prefill) the last pool thread holds a gate/up item of the next prefill jobs
void cert_debug(void* vrt, int op) {
    Runtime* rt = (Runtime*)vrt;
    if (op == 0) { rt->dbg_freeze.store(0); rt->dbg_stall.store(0); __atomic_store_n(&rt->pf_dbg_stall, 0, __ATOMIC_RELEASE); }
    else if (op == 1) rt->dbg_freeze.store(1);
    else if (op == 2) rt->dbg_stall.store(1);
    else if (op == 3) __atomic_store_n(&rt->pf_dbg_stall, 1, __ATOMIC_RELEASE);
}
int cert_degraded(void* vrt) { return ((Runtime*)vrt)->degraded.load(); }

// stop the threads (stuck threads are detached) and answer outstanding flags; the mailbox stays valid (owned by the caller)
void cert_destroy(void* vrt) {
    Runtime* rt = (Runtime*)vrt;
    rt->quit.store(1);
    rt->dbg_freeze.store(0); rt->dbg_stall.store(0); __atomic_store_n(&rt->pf_dbg_stall, 0, __ATOMIC_RELEASE);
    bool stuck = false;
    for (int i = 0; i < 2000 && rt->in_job.load(); ++i) sleep_ns(1000000);
    if (rt->in_job.load()) stuck = true;
    if (!stuck) {
        if (rt->leader_th.joinable()) rt->leader_th.join();
        rt->main.pool.stop();
    } else {
        rt->leader_th.detach();
        for (auto& t : rt->main.pool.th) t.detach();
    }
    rt->quit_wd.store(1);
    if (rt->wd_th.joinable()) rt->wd_th.join();
    if (stuck) return;   // leak: stuck threads may still touch the runtime
    if (rt->prof_fp) { fclose(rt->prof_fp); rt->prof_fp = nullptr; }
    rt->main.release();
    rt->rescue.release();
    cepf_destroy(rt->pf_ctx); cepf_destroy(rt->pf_ctx_rescue); delete rt->pf_plan;
    if (rt->own_mbox) free(rt->mbox);
    delete rt;
}

// ---- prefill job type (integrate-pf) ------------------------------------------------------------------------------------------
size_t cert_pf_mbox_bytes(int H, int max_R) { return ce_pf_layout(H, max_R).total; }
size_t cert_pf_offset(int H, int max_R, int which) {
    const CePfLayout L = ce_pf_layout(H, max_R);
    const size_t o[] = {L.ready, L.done, L.hdr, L.w, L.x, L.res, L.total};
    return (which >= 0 && which < 7) ? o[which] : 0;
}
int cert_pf_hdr_size() { return (int)sizeof(CePfHdr); }
int cert_pf_nstats() { return Runtime::PFS_NSTATS; }
int cert_pf_selftest() { return cepf_selftest(); }
float cert_pf_c0() { return cepf_c0(); }
void cert_pf_set_prefetch(int hint, int dist) { cepf_set_prefetch(hint, dist); }

// Attach the prefill mailbox (pinned + mapped by the caller, or NULL = a private one for CPU-only tests) and allocate the kernel
// state for the main pool: max_R routes per job, max_m rows per expert, wd_run_ns = watchdog limit for a running prefill job.
// Once. 0 = ok.
int cert_pf_attach(void* vrt, void* mbox, size_t bytes, int max_R, int max_m, int64_t wd_run_ns) {
    Runtime* rt = (Runtime*)vrt;
    if (!rt || rt->pf_on.load() || max_R < 1 || max_m < 1) return -1;
    const CePfLayout L = ce_pf_layout(rt->cfg.H, max_R);
    uint8_t* mb = (uint8_t*)mbox;
    if (mb) {
        if (bytes < L.total) { fprintf(stderr, "cpuexp: prefill mailbox too small\n"); return -2; }
    } else {
        void* p = nullptr;
        if (posix_memalign(&p, 4096, L.total)) return -3;
        memset(p, 0, L.total);
        mb = (uint8_t*)p;   // CPU-only tests; never freed (the runtime may outlive the caller's view)
    }
    rt->pf_ctx = cepf_create(rt->cfg.H, rt->cfg.I, max_R, CE_PF_MAX_JOBS, max_m, rt->main.pool.n);
    if (!rt->pf_ctx) return -4;
    rt->pf_plan = new Runtime::PrefillPlan();
    rt->pf_mbox = mb; rt->pf_lay = L; rt->pf_max_R = max_R; rt->pf_max_m = max_m;
    if (wd_run_ns > 0) rt->pf_wd_run_ns = (uint64_t)wd_run_ns;
    rt->pf_ready = (uint32_t*)(mb + L.ready);
    rt->pf_done = (uint32_t*)(mb + L.done);
    rt->pf_hdr = (CePfHdr*)(mb + L.hdr);
    rt->pf_w = (float*)(mb + L.w);
    rt->pf_x = (uint16_t*)(mb + L.x);
    rt->pf_res = (uint16_t*)(mb + L.res);
    for (int i = 0; i < 16; ++i) rt->pf_stats[i].store(0);
    rt->pf_on.store(1, std::memory_order_release);
    fprintf(stderr, "[cpuexp r%d] prefill job type attached: mailbox %.1f MiB (%s), <= %d routes / %d rows per expert, GEMM-path "
                    "kernel on the %d-thread pool, watchdog run limit %.0f ms\n", rt->cfg.rank, L.total / 1048576.0,
            mbox ? "pinned + mapped" : "private", max_R, max_m, rt->main.pool.n, rt->pf_wd_run_ns / 1e6);
    return 0;
}
void* cert_pf_mbox(void* vrt) { return ((Runtime*)vrt)->pf_mbox; }
void cert_pf_stats(void* vrt, uint64_t* out, int n) {
    Runtime* rt = (Runtime*)vrt;
    for (int i = 0; i < n && i < Runtime::PFS_NSTATS; ++i) out[i] = rt->pf_stats[i].load(std::memory_order_relaxed);
}
// 1 = a prefill job is published and not yet finished (the plugin must not overwrite the header then)
int cert_pf_busy(void* vrt) {
    Runtime* rt = (Runtime*)vrt;
    if (!rt->pf_on.load(std::memory_order_acquire)) return 0;
    return (__atomic_load_n(rt->pf_ready, __ATOMIC_ACQUIRE) || rt->pf_busy.load(std::memory_order_acquire)) ? 1 : 0;
}

}  // extern "C"
