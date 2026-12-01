// Compact-MLWE round trip through the full miner: Z = dec(mine(enc(X)) W) must equal X W_int exactly,
// at the LWE dimension min_secure_d_lwe picks for the plane count, plus the dimension table and its refusals.
#include "dark-pouw.h"
#include "ggml.h"

#include <cstdio>
#include <cmath>
#include <random>

using namespace dpw;

static int failures = 0;

static void check(bool ok, const char * what) {
    printf("[%s] %s\n", ok ? "ok" : "FAIL", what);
    failures += !ok;
}

static void d_lwe_table() {
    const int want[10] = {0, 2560, 2560, 2560, 2560, 2560, 2560, 3072, 3584, 4096};
    bool exact = true;
    for (int np = 1; np <= 9; ++np) {
        exact &= min_secure_d_lwe(np) == want[np] && cmlwe_d_lwe_refusal(want[np], np).empty();
    }
    check(exact, "min_secure_d_lwe: planes <= 6 -> 2560 (classical & quantum >= 128b), 7 -> 3072, 8 -> 3584, 9 -> 4096");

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

// Joint rounding window: entries phase = Delta m + e with |e| < Delta / 4 round to m exactly. Above +Delta / 4 the
// masked low-part opening fails with a probability that grows to 1 at 3 Delta / 4 (about half the entries at
// Delta / 2 - 1), so Delta > 4 e_max K L, which keeps |e W| < Delta / 4 for every input, is load-bearing.
static void joint_round_window() {
    const uint64_t q = 251ull * 241 * 239 * 233 * 229 * 227 * 223; // 7 planes
    const uint32_t db = 22;
    const uint64_t m_bias = 1000000;
    const joint_round jr(q, db, m_bias);
    const int64_t delta = (int64_t) jr.delta();
    digest seed{};
    seed[3] = 0x77;
    std::mt19937_64 rng(11);
    auto run = [&](int64_t e_abs, int n_entries) {
        int wrong = 0;
        for (int blk = 0; blk * 64 < n_entries; ++blk) {
            field_stream stq, stp;
            joint_round_streams(seed, (uint64_t) blk, stq, stp);
            for (int i = blk * 64; i < std::min(n_entries, blk * 64 + 64); ++i) {
                const int64_t m = (int64_t) (rng() % (2 * m_bias)) - (int64_t) m_bias;
                const int64_t e = (i & 1) ? e_abs : -e_abs;
                const __int128 phase = (__int128) delta * m + e + (__int128) jr.offset();
                const uint64_t ph = (uint64_t) (((phase % (__int128) q) + q) % q);
                const uint64_t u1 = rng() % q, u2 = rng() % q;
                const uint64_t u0 = (uint64_t) (((__int128) ph - u1 - u2 + 2 * (__int128) q) % q);
                const uint64_t u[3] = {u0, u1, u2};
                const auto o = jr.round_entry((size_t) i, u, stq, stp);
                const unsigned __int128 sum = ((unsigned __int128) o[0] + o[1] + o[2]) % P61_PRIME;
                const int64_t got = sum > P61_PRIME / 2 ? (int64_t) sum - (int64_t) P61_PRIME : (int64_t) sum;
                wrong += got != m;
            }
        }
        return wrong;
    };
    const int ok_wrong = run(delta / 4 - 1, 4096);
    const int bad_wrong = run(delta / 2 - 1, 4096);
    printf("  |e| = Delta/4 - 1: %d wrong of 4096; |e| = Delta/2 - 1: %d wrong of 4096\n", ok_wrong, bad_wrong);
    check(ok_wrong == 0, "joint rounding exact for |e| < Delta / 4");
    check(bad_wrong > 512, "#tooth: joint rounding fails on many entries at |e| = Delta / 2 - 1, inside the single-party rounding window");
    check(!joint_round::refusal(q, 50, 1).empty() && !joint_round::refusal(q - 1, 22, 1).empty() && !joint_round::refusal(q, 22, q / 4).empty(),
          "joint_round refuses delta_bits > 40, even Q and an empty message window");
}

// Full 3-party path: enc -> mine (16-row job) -> custodian partials -> CRT shares -> joint rounding -> F_p61 shares of Z.
static void round_trip_3pc(int64_t K) {
    const int64_t T = 3, N = 256;
    std::mt19937_64 rng(77 + K);
    std::vector<float> wf((size_t) N * K);
    for (auto & v : wf) v = (float) ((int) (rng() % 3) - 1) * (0.3f + (float) (rng() % 100) / 100.0f);
    std::vector<uint8_t> blocks((size_t) N * (K / R) * PTQ1_BLOCK_BYTES);
    ggml_quantize_chunk(GGML_TYPE_PTQ1_0, wf.data(), blocks.data(), 0, N, K, nullptr);
    tern_weight w;
    w.n = N; w.k = K; w.blocks = blocks.data();
    tern_weight_set_scales(w, 127);
    const cipher_params cp = choose_params_3pc_weight(w);
    const cipher_params c1 = choose_params(K, 127);
    const int d = min_secure_d_lwe(cp.n_planes);
    printf("K=%lld 3-party combine (Bernstein): %d planes, delta=2^%d, m_bias=%llu (worst-case single: %d planes, delta=2^%d), d_lwe=%d\n",
           (long long) K, cp.n_planes, (int) std::log2((double) cp.delta), (unsigned long long) cp.m_bias, c1.n_planes, (int) std::log2((double) c1.delta), d);
    check(cp.n_planes <= (K <= 5120 ? 6 : 7), "Bernstein + Cauchy-Schwarz sizing saves >= 1 plane (6 at K<=5120, 7 at K=17408 L=127)");
    // Also verify L=1 pure ternary fits in 5 planes at d_lwe = 2560 (classical & quantum >= 128b) even at K=17408!
    const cipher_params cp_l1 = choose_params_3pc(K, 1);
    check(cp_l1.n_planes <= 5 && min_secure_d_lwe(cp_l1.n_planes) == 2560, "L=1 ternary fits in <= 5 planes at quantum-safe d_lwe=2560");
    cmlwe_key key;
    digest seed{};
    seed[0] = 21;
    check(cmlwe_keygen(key, K, d, cp, seed), "cmlwe_keygen for the 3-party parameters");
    cmlwe_hints hints;
    cmlwe_precompute_hints(key, w, hints);
    std::vector<int32_t> x((size_t) T * K);
    for (auto & v : x) v = (int32_t) (rng() % 255) - 127;
    digest sa{}, se[3] = {}, sm{};
    sa[1] = 8; se[0][0] = 9; se[1][0] = 10; se[2][0] = 11; sm[0] = 12;
    cmlwe_ct ct;
    if (!cmlwe_encrypt(key, x.data(), T, sa, se, sm, ct)) {
        check(false, "cmlwe_encrypt");
        return;
    }
    job jb;
    jb.m = SUB; jb.k = K; jb.n = N; jb.n_planes = cp.n_planes; jb.w = &w;
    jb.a.assign(cp.n_planes, std::vector<uint8_t>((size_t) SUB * K, 0));
    for (int t = 0; t < cp.n_planes; ++t) std::copy(ct.b[t].begin(), ct.b[t].end(), jb.a[t].begin());
    jb.commit();
    header h;
    h.root = jb.tree.root();
    std::vector<std::vector<uint8_t>> y(cp.n_planes);
    for (int t = 0; t < cp.n_planes; ++t) y[t] = solve_plane_cpu(jb, h, t, UINT64_MAX >> 8, transcript::product_tile, true, T).c;
    // Public ciphertext settlement BEFORE decryption (zero cleartext x/z).
    check(settle_ct_lift(ct.b, y, cp.n_planes, T, w, h.root), "public ciphertext settlement v2 accepts honest miner output before decrypt");
    {
        auto y_bad = y;
        y_bad[0][0] = (uint8_t) ((y_bad[0][0] + 1) % PRIMES[0]);
        check(!settle_ct_lift(ct.b, y_bad, cp.n_planes, T, w, h.root), "#tooth: public ciphertext settlement rejects +1 tampered miner output");
    }
    digest ms{};
    ms[5] = 0x33;
    cmlwe_shares sh, sh_hint;
    std::vector<int64_t> z, z_hint;
    cmlwe_dec_timing tm, tm_hint;
    check(cmlwe_decrypt_3pc(key, ct, w, y, ms, sh, z, tm), "3-party combine (no hints) in the message window");
    check(cmlwe_decrypt_3pc(key, ct, w, y, ms, sh_hint, z_hint, tm_hint, nullptr, &hints), "3-party combine (mod-Q hints U_p = S_p W) in window");
    check(z == z_hint && sh.z == sh_hint.z, "hint-based mod-Q decrypt matches plane-wise decrypt bit-for-bit");
    printf("  custodian decrypt ms: plane-wise %.2f vs hints %.2f (%.1fx faster)\n", tm.custodian_ms, tm_hint.custodian_ms,
           tm_hint.custodian_ms > 0 ? tm.custodian_ms / tm_hint.custodian_ms : 0.0);
    // #tooth: corrupted hint shifts result out of window or breaks settlement
    {
        cmlwe_hints bad_h = hints;
        bad_h.u[1][0] += 1;
        cmlwe_shares shb;
        std::vector<int64_t> zb;
        cmlwe_dec_timing tmb;
        const bool ok_b = cmlwe_decrypt_3pc(key, ct, w, y, ms, shb, zb, tmb, nullptr, &bad_h);
        check(!ok_b || zb != z, "#tooth: corrupted custodian hint changes output or leaves window");
    }
    std::vector<int8_t> wi;
    tern_weight_decode_all(w, wi);
    int64_t bad = 0, share_eq = 0;
    for (int64_t t = 0; t < T; ++t) for (int64_t c = 0; c < N; ++c) {
        int64_t s = 0;
        for (int64_t q = 0; q < K; ++q) s += (int64_t) x[t * K + q] * wi[c * K + q];
        const size_t i = (size_t) (t * N + c);
        bad += s != z[i];
        for (int p = 0; p < 3; ++p) share_eq += (int64_t) sh.z[p][i] == (s >= 0 ? s : (int64_t) P61_PRIME + s);
    }
    printf("  %lld mismatches of %lld; %lld single shares equal to Z (expect ~0)\n", (long long) bad, (long long) (T * N), (long long) share_eq);
    check(bad == 0, "3-party combine: sum of custodian shares == X W_int");
    check(share_eq == 0, "no single custodian share equals Z");
    // a custodian that corrupts one residue of its partial input changes Z, and the client's Freivalds check rejects it
    ct.g[1][0][5] = (uint8_t) ((ct.g[1][0][5] + 1) % PRIMES[0]);
    const bool in_window = cmlwe_decrypt_3pc(key, ct, w, y, ms, sh, z, tm);
    digest ctx{};
    std::vector<int64_t> xa(x.begin(), x.end());
    const bool settles = in_window && settle_integer_gemm(xa.data(), T, K, w, z.data(), 127, ctx);
    printf("  corrupted partial: in window %d, settles %d\n", (int) in_window, (int) settles);
    check(!settles, "#tooth: a corrupted custodian partial is rejected (window check or Freivalds settlement)");
}

int main() {
    d_lwe_table();
    round_trip(512, 6);   // d_lwe = 2560
    round_trip(4096, 7);  // d_lwe = 3072
    joint_round_window();
    round_trip_3pc(512);
    round_trip_3pc(5120);
    round_trip_3pc(17408);
    printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
