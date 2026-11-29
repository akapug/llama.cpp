// Compact-MLWE round trip through the full miner: Z = dec(mine(enc(X)) W) must equal X W_int exactly,
// at the LWE dimension min_secure_d_lwe picks for the plane count, plus the dimension table and its refusals.
#include "dark-pouw.h"
#include "ggml.h"

#include <cstdio>
#include <random>

using namespace dpw;

static int failures = 0;

static void check(bool ok, const char * what) {
    printf("[%s] %s\n", ok ? "ok" : "FAIL", what);
    failures += !ok;
}

static void d_lwe_table() {
    const int want[10] = {0, 2048, 2048, 2048, 2048, 2048, 2560, 3072, 3584, 4096};
    bool exact = true;
    for (int np = 1; np <= 9; ++np) {
        exact &= min_secure_d_lwe(np) == want[np] && cmlwe_d_lwe_refusal(want[np], np).empty();
    }
    check(exact, "min_secure_d_lwe: planes <= 5 -> 2048, 6 -> 2560, 7 -> 3072, 8 -> 3584, 9 -> 4096, each accepted");

    bool below = true;
    for (int np = 1; np <= 9; ++np) {
        below &= !cmlwe_d_lwe_refusal(want[np] - 16, np).empty();
    }
    check(below, "every plane count refuses d one step (16) below its table entry");
    check(!cmlwe_d_lwe_refusal(2048, 7).empty() && !cmlwe_d_lwe_refusal(2048, 6).empty() && !cmlwe_d_lwe_refusal(2560, 7).empty(),
          "(2048, 7), (2048, 6) and (2560, 7) refused");
    check(cmlwe_d_lwe_refusal(4096, 7).empty() && cmlwe_d_lwe_refusal(3072 + 16, 7).empty(), "larger d accepted at 7 planes");
    check(!cmlwe_d_lwe_refusal(3072 + 8, 7).empty(), "d not a multiple of 16 refused");
    check(!cmlwe_d_lwe_refusal(8192, 10).empty() && !cmlwe_d_lwe_refusal(8192, 0).empty(), "plane counts outside 1..9 refused");
    printf("  refusal text for (2048, 7): %s\n", cmlwe_d_lwe_refusal(2048, 7).c_str());

    // the plane counts the shapes in use actually select
    const cipher_params c512 = choose_params(512, 127), c4096 = choose_params(4096, 127), c5120 = choose_params(5120, 127);
    const cipher_params c1 = choose_params(1024, 1);
    printf("  K=512 L=127 -> %d planes, K=4096 L=127 -> %d, K=5120 L=127 -> %d, K=1024 L=1 -> %d\n", c512.n_planes, c4096.n_planes,
           c5120.n_planes, c1.n_planes);
    check(c512.n_planes == 6 && c4096.n_planes == 7 && c5120.n_planes == 7, "L=127: K=512 needs 6 planes, K=4096 and K=5120 need 7");

    // keygen refuses (2048, 7): the key stays empty and encryption refuses it too
    cmlwe_key key;
    digest seed{};
    seed[0] = 9;
    const bool made = cmlwe_keygen(key, 64, 2048, c4096, seed);
    check(!made && key.d == 0 && key.k == 0 && key.st[0].empty(), "cmlwe_keygen(d = 2048, 7 planes) refused, key left empty");
    key.cp = c4096;
    key.d = 2048;
    key.k = 64;
    for (auto & s : key.st) s.assign((size_t) 64 * 2048, 0);
    std::vector<int32_t> x(64, 1);
    digest sa{}, se[3] = {}, sm{};
    cmlwe_ct ct;
    check(!cmlwe_encrypt(key, x.data(), 1, sa, se, sm, ct) && key.rows_used == 0, "cmlwe_encrypt refuses a hand-built (2048, 7) key");
}

static void round_trip(int64_t K, int expect_planes) {
    const int64_t T = 5, N = 256;
    std::mt19937_64 rng(5 + K);
    std::vector<float> wf((size_t) N * K);
    for (auto & v : wf) v = (float) ((int) (rng() % 3) - 1) * (0.3f + (float) (rng() % 100) / 100.0f);
    std::vector<uint8_t> blocks((size_t) N * (K / R) * PTQ1_BLOCK_BYTES);
    ggml_quantize_chunk(GGML_TYPE_PTQ1_0, wf.data(), blocks.data(), 0, N, K, nullptr);
    tern_weight w;
    w.n = N; w.k = K; w.blocks = blocks.data();
    tern_weight_set_scales(w, 127);
    const cipher_params cp = choose_params(K, 127);
    const int d = min_secure_d_lwe(cp.n_planes);
    printf("K=%lld L=127 -> %d planes, Q=%llu delta=%llu, d_lwe=%d\n", (long long) K, cp.n_planes, (unsigned long long) cp.q,
           (unsigned long long) cp.delta, d);
    check(cp.n_planes == expect_planes, "plane count as expected");

    cmlwe_key key;
    digest seed{};
    seed[0] = 1;
    check(cmlwe_keygen(key, K, d, cp, seed) && key.d == d, "cmlwe_keygen at min_secure_d_lwe(n_planes)");
    std::vector<int32_t> x((size_t) T * K);
    for (auto & v : x) v = (int32_t) (rng() % 255) - 127;
    digest sa{}, se[3] = {}, sm{};
    sa[1] = 2; se[0][0] = 3; se[1][0] = 4; se[2][0] = 5; sm[0] = 6;
    cmlwe_ct ct;
    const bool enc = cmlwe_encrypt(key, x.data(), T, sa, se, sm, ct);
    check(enc, "cmlwe_encrypt");
    if (!enc) return;

    job jb;
    jb.m = R; jb.k = K; jb.n = N; jb.n_planes = cp.n_planes; jb.w = &w;
    jb.a.assign(cp.n_planes, std::vector<uint8_t>((size_t) R * K, 0));
    for (int t = 0; t < cp.n_planes; ++t) std::copy(ct.b[t].begin(), ct.b[t].end(), jb.a[t].begin());
    jb.commit();
    header h;
    h.root = jb.tree.root();
    std::vector<std::vector<uint8_t>> y(cp.n_planes);
    for (int t = 0; t < cp.n_planes; ++t) y[t] = solve_plane_cpu(jb, h, t, UINT64_MAX >> 8, transcript::product_tile, true, T).c;
    std::vector<int64_t> z;
    cmlwe_dec_timing tm;
    cmlwe_decrypt(key, ct, w, y, z, tm);

    std::vector<int8_t> wi;
    tern_weight_decode_all(w, wi);
    int64_t bad = 0;
    for (int64_t t = 0; t < T; ++t) for (int64_t c = 0; c < N; ++c) {
        int64_t s = 0;
        for (int64_t q = 0; q < K; ++q) s += (int64_t) x[t * K + q] * wi[c * K + q];
        bad += s != z[t * N + c];
    }
    printf("  %lld mismatches of %lld\n", (long long) bad, (long long) (T * N));
    check(bad == 0, "decrypt(mine(enc(X))) == X W_int");
    digest ctx{};
    std::vector<int64_t> xa(x.begin(), x.end());
    const bool settle = settle_integer_gemm(xa.data(), T, K, w, z.data(), 127, ctx);
    z[7] += 1;
    const bool settle_bad = settle_integer_gemm(xa.data(), T, K, w, z.data(), 127, ctx);
    check(settle, "Freivalds p61 x M61 settles the true product");
    check(!settle_bad, "Freivalds rejects a 1-entry forgery");
}

int main() {
    d_lwe_table();
    round_trip(512, 6);   // d_lwe = 2560
    round_trip(4096, 7);  // d_lwe = 3072
    printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
