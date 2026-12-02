// Runs the dpw_mine kernel source from dark-pouw.metal on the CPU: one OS thread per GPU thread,
// real barriers, simdgroup matrix ops computed per lane. Checks C' and per-tile stats against mine_plane_cpu.
#include "dark-pouw.h"
#include "ggml.h"

#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace emu {

struct barrier {
    int n = 0, count = 0;
    uint64_t gen = 0;
    std::mutex m;
    std::condition_variable cv;
    void wait() {
        std::unique_lock<std::mutex> lk(m);
        const uint64_t g = gen;
        if (++count == n) {
            count = 0;
            gen++;
            cv.notify_all();
        } else {
            cv.wait(lk, [&] { return gen != g; });
        }
    }
};

thread_local int tl_lane = 0;
thread_local int tl_sg = 0;
barrier * g_tg = nullptr;
barrier g_sg[32];

typedef uint64_t ulong;
typedef uint32_t uint;
typedef uint8_t  uchar;
typedef uint16_t ushort;
typedef float    half;

namespace mem_flags { enum { mem_none = 0, mem_threadgroup = 1, mem_device = 2 }; }
inline void threadgroup_barrier(int) { g_tg->wait(); }
inline void simdgroup_barrier(int) { g_sg[tl_sg].wait(); }

struct uint2 { uint x, y; };
struct uchar4 {
    uchar v[4];
    uchar operator[](int i) const { return v[i]; }
};

template <typename T, int RR, int CC> struct simdgroup_matrix { T e[RR * CC]; };
typedef simdgroup_matrix<float, 8, 8> simdgroup_float8x8;
typedef simdgroup_matrix<float, 8, 8> simdgroup_half8x8;

template <typename T, int RR, int CC> simdgroup_matrix<T, RR, CC> make_filled_simdgroup_matrix(T v) {
    simdgroup_matrix<T, RR, CC> m;
    for (auto & x : m.e) x = v;
    return m;
}
template <typename M, typename T> void simdgroup_load(M & m, const T * p, int ld) {
    for (int r = 0; r < 8; ++r) for (int c = 0; c < 8; ++c) m.e[r * 8 + c] = p[r * ld + c];
}
template <typename M, typename T> void simdgroup_store(const M & m, T * p, int ld) {
    if (tl_lane == 0) {
        for (int r = 0; r < 8; ++r) for (int c = 0; c < 8; ++c) p[r * ld + c] = m.e[r * 8 + c];
    }
}
template <typename D, typename A, typename B, typename C> void simdgroup_multiply_accumulate(D & d, const A & a, const B & b, const C & c) {
    D out;
    for (int r = 0; r < 8; ++r) for (int col = 0; col < 8; ++col) {
        float s = c.e[r * 8 + col];
        for (int k = 0; k < 8; ++k) s += a.e[r * 8 + k] * b.e[k * 8 + col];
        out.e[r * 8 + col] = s;
    }
    d = out;
}

#define kernel
#define constant const
#define device
#define threadgroup
#define thread
#define DPW_TG static
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"
#include "dark-pouw.metal"
#pragma clang diagnostic pop
#undef kernel
#undef constant
#undef device
#undef threadgroup
#undef thread

} // namespace emu

using namespace dpw;

static int run(int nt_threads, int64_t m, int64_t k, int64_t n, int64_t n_out, bool runsum, bool with_q) {
    (void) nt_threads;
    uint64_t s = 777;
    auto rnd = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
    std::vector<float> wf((size_t) n * k);
    for (auto & v : wf) v = (float) ((int) (rnd() % 3) - 1) * (0.5f + (float) (rnd() % 100) / 100.0f);
    std::vector<uint8_t> blocks((size_t) n * (k / R) * PTQ1_BLOCK_BYTES);
    ggml_quantize_chunk(GGML_TYPE_PTQ1_0, wf.data(), blocks.data(), 0, n, k, nullptr);
    tern_weight w;
    w.n = n; w.k = k; w.blocks = blocks.data();
    if (with_q) tern_weight_set_scales(w, 127);

    const int t = 2;
    const uint32_t p = PRIMES[t];
    job jb;
    jb.m = m; jb.k = k; jb.n = n; jb.n_planes = 3; jb.w = &w;
    jb.a.assign(3, std::vector<uint8_t>((size_t) m * k));
    for (int q = 0; q < 3; ++q) for (auto & v : jb.a[q]) v = (uint8_t) (rnd() % PRIMES[q]);
    jb.commit();
    header h;
    h.sigma.fill(3);
    h.eta = 9;
    h.root = jb.tree.root();
    const uint64_t target = UINT64_MAX / 16;
    const transcript tm = runsum ? transcript::running_sum : transcript::product_tile;

    plane_prep pp = prepare_plane(jb, h, t);
    std::vector<uint8_t> c_ref;
    mine_stats st_ref;
    std::vector<mine_stats> tiles_ref;
    mine_plane_cpu(jb, h, t, pp, target, tm, true, n_out, c_ref, st_ref, &tiles_ref);

    emu::dpw_args args{};
    args.M = (int) m; args.K = (int) k; args.N = (int) n; args.n_out = (int) n_out;
    args.p = p; args.t = t;
    args.flags = DPW_F_HASH | (runsum ? DPW_F_RUNSUM : 0) | (with_q ? DPW_F_Q : 0);
    args.target = target;
    uint64_t mid[25];
    h.ticket_midstate(mid);
    const int64_t mtl = row_tiles(m), ntl = n / R;
    std::vector<uint8_t> c_out((size_t) n_out * n, 0);
    std::vector<emu::dpw_best> bout((size_t) mtl * ntl);
    const int NT = DPW_NT;
    emu::barrier tgb;
    tgb.n = NT;
    emu::g_tg = &tgb;
    for (int q = 0; q < NT / 32; ++q) emu::g_sg[q].n = 32;
    for (int64_t ti = 0; ti < mtl; ++ti) {
        for (int64_t tj = 0; tj < ntl; ++tj) {
            std::vector<std::thread> th;
            for (int tid = 0; tid < NT; ++tid) {
                th.emplace_back([&, tid] {
                    emu::tl_lane = tid % 32;
                    emu::tl_sg = tid / 32;
                    emu::dpw_mine(args, pp.a1.data(), pp.pl.data(), w.blocks, w.q.empty() ? nullptr : (const char *) w.q.data(), pp.nz.fr.data(), mid,
                                  c_out.data(), bout.data(), emu::uint2{(uint32_t) tj, (uint32_t) ti}, (uint32_t) tid, (uint32_t) (tid / 32), (uint32_t) (tid % 32));
                });
            }
            for (auto & x : th) x.join();
        }
    }
    int fails = 0;
    fails += memcmp(c_out.data(), c_ref.data(), c_out.size()) != 0;
    for (int64_t ti = 0; ti < mtl; ++ti) for (int64_t tj = 0; tj < ntl; ++tj) {
        const auto & g = bout[ti * ntl + tj];
        const auto & c = tiles_ref[ti * ntl + tj];
        const bool ok = g.best == c.best && g.winners == c.winners && g.subtiles == c.subtiles && g.l == c.bl && g.s == (uint32_t) (c.su * 8 + c.sv);
        fails += !ok;
    }
    printf("  [%s] NT=%d M=%lld K=%lld N=%lld n_out=%lld %s%s: C' %s, tiles checked %lld\n", fails ? "FAIL" : "ok", NT, (long long) m, (long long) k, (long long) n,
           (long long) n_out, runsum ? "running-sum" : "product-tile", with_q ? " +q" : "", memcmp(c_out.data(), c_ref.data(), c_out.size()) ? "MISMATCH" : "match",
           (long long) (mtl * ntl));
    return fails;
}

int main() {
    int fails = 0;
    fails += run(DPW_NT, 16, 256, 256, 5, false, true);
    fails += run(DPW_NT, 48, 256, 128, 35, false, true);
    fails += run(DPW_NT, 128, 256, 256, 100, false, false);
    fails += run(DPW_NT, 256, 384, 128, 256, true, true);
    fails += run(DPW_NT, 128, 256, 128, 128, false, true);
    printf("%s\n", fails ? "FAILED" : "ALL OK");
    return fails ? 1 : 0;
}
