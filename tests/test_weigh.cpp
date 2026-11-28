// Build: awk '/^struct USplit \{/,/^};/' cpuexp_rt.cpp > usplit.inc && c++ -std=c++20 -O2 -o test_weigh test_weigh.cpp && ./test_weigh
#include <vector>
// offline check of USplit::weigh(): extract struct from cpuexp_rt.cpp and compare with a brute-force O(U) reference
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <random>
constexpr int MAXT = 256;
#define USPLIT_ONLY
#include "usplit.inc"
int main() {
    std::mt19937 rng(7);
    long bad = 0, n = 0, mpfail = 0, wbs = 0;
    for (int it = 0; it < 200000; ++it) {
        int ne = 1 + rng() % 24, ng1 = 9, NP = 1 + rng() % 2, P_ = 1 + rng() % 21;
        int row0[64]; row0[0] = 0;
        for (int e = 0; e < ne; ++e) row0[e + 1] = row0[e] + 1 + ((rng() % 4 == 0) ? rng() % 12 : 0);
        int R = row0[ne];
        USplit s; s.plan(ne * 2 * ng1, 40, P_, R, 2 * 768);
        int64_t a100 = 25 + rng() % 400;
        USplit w = s; w.weigh(row0, ng1, NP, a100, R, 2 * 768);
        ++n; if (!w.wb) { if (!s.whole) ++mpfail; continue; } ++wbs;
        // reference: owner of each unit by midpoint
        const int nu = w.whole ? 1 : w.KT;
        auto cost = [&](int u) { int g = w.whole ? u : u / w.KT; int e = g / (2 * ng1); return a100 + 100LL * NP * (row0[e + 1] - row0[e]); };
        int64_t tot = 0; for (int u = 0; u < w.U; ++u) tot += cost(u);
        int64_t acc = 0;
        for (int u = 0; u < w.U; ++u) {
            int64_t c = cost(u); int o = (int)(((acc * 2 + c) * w.P) / (2 * tot)); if (o > w.P - 1) o = w.P - 1;
            if (w.owner(u) != o) { ++bad; if (bad < 5) printf("mismatch it %d u %d owner %d ref %d whole %d P %d\n", it, u, w.owner(u), o, w.whole, w.P); break; }
            acc += c;
        }
        // coverage: every unit visited exactly once via pieces()
        std::vector<int> seen(w.U, 0);
        for (int t = 0; t < w.P; ++t) w.pieces(t, [&](int g, int k0, int k1) { if (w.whole) { seen[g]++; return; } for (int k = k0 / w.unit; k < k1 / w.unit; ++k) seen[g * w.KT + k]++; });
        for (int u = 0; u < w.U; ++u) if (seen[u] != 1) { ++bad; if (bad < 5) printf("coverage it %d u %d seen %d\n", it, u, seen[u]); break; }
        // partial slots within MP
        if (!w.whole) for (int g = 0; g < w.ngrp; ++g) { if (w.nparts(g) > w.MP) { ++bad; if (bad < 5) printf("MP overflow\n"); break; }
            for (int t = 0; t < w.P; ++t) { int u0 = w.start(t), u1 = w.start(t+1); if (u0 < u1 && u0 / w.KT <= g && (u1-1) / w.KT >= g) { int sl = w.slot(g, t); if (sl < 0 || sl >= w.nparts(g)) { ++bad; if (bad < 5) printf("slot bad\n"); } } } }
    }
    printf("cases %ld weighted %ld kept-equal(k-split) %ld bad %ld\n", n, wbs, mpfail, bad);
    return bad != 0;
}
