// Compact-MLWE round trip through the full miner: Z = dec(mine(enc(X)) W) must equal X W_int exactly,
// at the LWE dimension min_secure_d_lwe picks for the plane count, plus dimension tables, deterministic
// message-bound enforcement, single-prime P61 overflow witness rejection, GPU-native hints, and sealed nonlin routing.
#include "dark-pouw.h"
#include "dark-nonlin-client.h"
#ifdef DPW_HAVE_GPU
#include "dark-pouw-gpu.h"
#endif
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

using namespace dpw;

static int failures = 0;

static void check(bool ok, const char * what) {
    printf("[%s] %s\n", ok ? "ok" : "FAIL", what);
    failures += !ok;
}

static void clamp_rows_admissible(const cipher_params & cp, std::vector<int32_t> & x, int64_t T, int64_t K) {
    if (cp.x_l2_max <= 0.0) return;
    for (int64_t t = 0; t < T; ++t) {
        int32_t * row = &x[(size_t) t * (size_t) K];
        if (cmlwe_row_admissible(cp, row, K)) continue;
        double l2sq = 0.0;
        for (int64_t c = 0; c < K; ++c) l2sq += (double) row[c] * (double) row[c];
        const double sc = (cp.x_l2_max * 0.98) / std::max(std::sqrt(l2sq), 1.0);
        for (int64_t c = 0; c < K; ++c) row[c] = std::clamp((int32_t) std::trunc((double) row[c] * sc), -127, 127);
    }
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

    const cipher_params c512 = choose_params(512, 127), c4096 = choose_params(4096, 127), c5120 = choose_params(5120, 127);
    const cipher_params c1 = choose_params(1024, 1);
    printf("  K=512 L=127 -> %d planes, K=4096 L=127 -> %d, K=5120 L=127 -> %d, K=1024 L=1 -> %d\n", c512.n_planes, c4096.n_planes,
           c5120.n_planes, c1.n_planes);
    check(c512.n_planes == 6 && c4096.n_planes == 7 && c5120.n_planes == 7, "L=127: K=512 needs 6 planes, K=4096 and K=5120 need 7");

    cmlwe_key key;
    digest seed{};
    seed[0] = 9;
    const bool made = cmlwe_keygen(key, 64, 2048, c4096, seed);
    check(!made && key.d == 0 && key.k == 0 && key.st_packed[0].empty(), "cmlwe_keygen(d = 2048, 7 planes) refused, key left empty");
    key.cp = c4096;
    key.d = 2048;
    key.k = 64;
    for (auto & s : key.st_packed) s.assign((size_t) 64 * (2048 / 4), 0);
    std::vector<int32_t> x(64, 1);
    digest sa{}, se[3] = {};
    cmlwe_ct ct;
    check(!cmlwe_encrypt(key, x.data(), 1, sa, se, ct) && key.rows_used == 0, "cmlwe_encrypt refuses a hand-built (2048, 7) key");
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
    digest sa{}, se[3] = {};
    sa[1] = 2; se[0][0] = 3; se[1][0] = 4; se[2][0] = 5;
    cmlwe_ct ct;
    const bool enc = cmlwe_encrypt(key, x.data(), T, sa, se, ct);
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
    check(bad_wrong > 512, "joint rounding rejects out-of-window noise at |e| = Delta / 2 - 1");
    check(!joint_round::refusal(q, 50, 1).empty() && !joint_round::refusal(q - 1, 22, 1).empty() && !joint_round::refusal(q, 22, q / 4).empty(),
          "joint_round refuses delta_bits > 40, even Q and an empty message window");
}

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
    const cipher_params cp = choose_params_3pc(K, 127);
    const cipher_params cp_w = choose_params_3pc_weight(w);
    const cipher_params c1 = choose_params(K, 127);
    const int d = min_secure_d_lwe(cp.n_planes);
    printf("K=%lld 3-party combine: %d planes (weight-norm %d), delta=2^%d, m_bias=%llu, x_l2_max=%.1f (worst-case single: %d planes, delta=2^%d), d_lwe=%d\n",
           (long long) K, cp.n_planes, cp_w.n_planes, (int) std::log2((double) cp.delta), (unsigned long long) cp.m_bias, cp.x_l2_max,
           c1.n_planes, (int) std::log2((double) c1.delta), d);
    check(cp.n_planes <= 6 && cp_w.n_planes <= 6 && d == 2560, "noise Bernstein + deterministic Cauchy-Schwarz selects <= 6 planes at d_lwe=2560 even at K=17408 L=127");
    const double noise_tail = bernstein_tail_log2(0.75 * (double) K * 127.0 * 127.0, 3.0 * 127.0, (double) (cp.delta / 4) - 1.0);
    check(noise_tail <= -80.0 && noise_tail + 16.0 <= -64.0, "Bernstein noise tail <= 2^-80 per entry (<= 2^-64 union)");
    const cipher_params cp_l1 = choose_params_3pc(K, 1);
    const cipher_params cp_l12 = choose_params_3pc(K, 12);
    check(cp_l1.n_planes <= 5 && cp_l12.n_planes <= 5 && min_secure_d_lwe(cp_l1.n_planes) == 2560,
          "L=1 and L=12 fit in <= 5 planes at quantum-safe d_lwe=2560");
    cmlwe_key key;
    digest seed{};
    seed[0] = 21;
    check(cmlwe_keygen(key, K, d, cp, seed), "cmlwe_keygen for the 3-party parameters");
    cmlwe_hints hints, hints_i16;
    cmlwe_precompute_hints(key, w, hints, false);
    cmlwe_precompute_hints(key, w, hints_i16, true);
    {
        cmlwe_hints h_ov = hints;
        h_ov.u[0][3] = 50000;
        h_ov.pack_i16();
        check(h_ov.compact && !h_ov.overflow[0].empty() && h_ov.u16[0][3] == 0, "pack_i16 routes |u| > 32767 into exact sparse overflow");
    }
    std::vector<int32_t> x((size_t) T * K);
    for (auto & v : x) v = (int32_t) (rng() % 255) - 127;
    clamp_rows_admissible(cp, x, T, K);
    digest sa{}, se[3] = {};
    sa[1] = 8; se[0][0] = 9; se[1][0] = 10; se[2][0] = 11;

    cmlwe_key key_prep = key;
    cmlwe_enc_prep eprep;
    check(cmlwe_prepare_encrypt(key_prep, T, sa, eprep), "cmlwe_prepare_encrypt offline before X arrives");
    cmlwe_dec_prep dprep;
    cmlwe_prepare_decrypt(eprep.a.data(), T, d, cp.q, hints_i16, dprep);

    cmlwe_ct ct, ct_prep;
    if (!cmlwe_encrypt(key, x.data(), T, sa, se, ct) || !cmlwe_encrypt_prepared(eprep, x.data(), se, ct_prep)) {
        check(false, "cmlwe_encrypt / cmlwe_encrypt_prepared");
        return;
    }
    check(ct.b == ct_prep.b && ct.b_q == ct_prep.b_q, "cmlwe_encrypt_prepared matches cmlwe_encrypt bit-for-bit");
    job jb;
    jb.m = SUB; jb.k = K; jb.n = N; jb.n_planes = cp.n_planes; jb.w = &w;
    jb.a.assign(cp.n_planes, std::vector<uint8_t>((size_t) SUB * K, 0));
    for (int t = 0; t < cp.n_planes; ++t) std::copy(ct.b[t].begin(), ct.b[t].end(), jb.a[t].begin());
    jb.commit();
    header h;
    h.root = jb.tree.root();
    std::vector<std::vector<uint8_t>> y(cp.n_planes);
    for (int t = 0; t < cp.n_planes; ++t) y[t] = solve_plane_cpu(jb, h, t, UINT64_MAX >> 8, transcript::product_tile, true, T).c;
    std::vector<int32_t> z_wrap;
    lift_ciphertext_quotient(ct, cp.n_planes, w, y, z_wrap, hints.col_l1_max);
    settled_ct sct;
    const weight_meta wm{K, N, hints.col_l1_max, hints.w_digest};
    check(settle_ciphertext_gemm(ct, cp.n_planes, w, y, z_wrap.data(), h.root, sct, &wm) && sct.valid,
          "O(K N) ciphertext lift + v2 settlement issues valid settled_ct before decrypt");
    check(settle_ct_lift(ct.b, y, cp.n_planes, T, w, h.root), "settle_ct_lift wrapper accepts honest miner output");
    {
        auto y_bad = y;
        y_bad[0][0] = (uint8_t) ((y_bad[0][0] + 1) % PRIMES[0]);
        settled_ct sbad;
        check(!settle_ciphertext_gemm(ct, cp.n_planes, w, y_bad, z_wrap.data(), h.root, sbad, &wm),
              "ciphertext settlement rejects +1 tampered miner output");
        auto zw_bad = z_wrap;
        zw_bad[0] += 1;
        check(!settle_ciphertext_gemm(ct, cp.n_planes, w, y, zw_bad.data(), h.root, sbad, &wm),
              "ciphertext settlement rejects +1 tampered Z_wrap witness");
    }
    digest ms{};
    ms[5] = 0x33;
    cmlwe_shares sh, sh_hint, sh_i16, sh_prep;
    std::vector<int64_t> z, z_hint, z_i16, z_prep;
    cmlwe_dec_timing tm, tm_hint, tm_i16, tm_prep;
    check(cmlwe_decrypt_3pc(key, ct, w, y, ms, sh, &z, tm), "3-party combine (uncached 1-pass limb) in the message window");
    check(cmlwe_decrypt_3pc_settled(key, ct, w, sct, ms, sh_hint, &z_hint, tm_hint, &hints), "3-party settled combine (int32 U_p) in window");
    check(cmlwe_decrypt_3pc_settled(key, ct, w, sct, ms, sh_i16, &z_i16, tm_i16, &hints_i16), "3-party settled combine (compact int16+sparse U_p) in window");
    check(cmlwe_decrypt_3pc_settled(key, ct_prep, w, sct, ms, sh_prep, &z_prep, tm_prep, &hints_i16, &dprep),
          "3-party settled combine (offline precomputed -(A U_p)) in window");
    check(z == z_hint && z == z_i16 && z == z_prep && sh.z == sh_hint.z && sh.z == sh_i16.z && sh.z == sh_prep.z,
          "all 4 decrypt paths (uncached, int32 U_p, compact int16 U_p, precomputed -(A U_p)) match bit-for-bit");
    printf("  custodian decrypt ms: uncached %.2f | int32 U_p %.2f | int16 U_p %.2f | precomputed %.3f\n",
           tm.custodian_ms, tm_hint.custodian_ms, tm_i16.custodian_ms, tm_prep.custodian_ms);
    {
        settled_ct uninit;
        cmlwe_shares shu;
        std::vector<int64_t> zu;
        cmlwe_dec_timing tmu;
        check(!cmlwe_decrypt_3pc_settled(key, ct, w, uninit, ms, shu, &zu, tmu, &hints_i16),
              "cmlwe_decrypt_3pc_settled refuses an unsettled token");
        settled_ct bad_a = sct;
        bad_a.a_digest[0] ^= 1;
        check(!cmlwe_decrypt_3pc_settled(key, ct, w, bad_a, ms, shu, &zu, tmu, &hints_i16),
              "cmlwe_decrypt_3pc_settled refuses a foreign ciphertext digest");
        settled_ct bad_w = sct;
        bad_w.w_digest[0] ^= 1;
        check(!cmlwe_decrypt_3pc_settled(key, ct, w, bad_w, ms, shu, &zu, tmu, &hints_i16),
              "cmlwe_decrypt_3pc_settled refuses a foreign weight digest");
    }
    {
        cmlwe_hints bad_h = hints;
        bad_h.u[1][0] += 1;
        cmlwe_shares shb;
        std::vector<int64_t> zb;
        cmlwe_dec_timing tmb;
        const bool ok_b = cmlwe_decrypt_3pc(key, ct, w, y, ms, shb, &zb, tmb, nullptr, &bad_h);
        check(!ok_b || zb != z, "corrupted custodian hint changes output or leaves window");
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
    // Corrupt one entry of custodian 1's mod-Q partial input by Delta and verify settlement rejects it.
    ct.as_mod_q[1][5] = (ct.as_mod_q[1][5] + cp.delta) % cp.q;
    const bool in_window = cmlwe_decrypt_3pc(key, ct, w, y, ms, sh, &z, tm);
    digest ctx{};
    std::vector<int64_t> xa(x.begin(), x.end());
    const bool settles = in_window && settle_integer_gemm(xa.data(), T, K, w, z.data(), 127, ctx);
    printf("  corrupted partial: in window %d, settles %d\n", (int) in_window, (int) settles);
    check(!settles, "corrupted custodian partial is rejected (window check or Freivalds settlement)");
}

static void test_everyday_80() {
    const int want80[10] = {0, 512, 640, 960, 1216, 1472, 1792, 2048, 2368, 2624};
    bool ok_tbl = true, ok_ref = true;
    for (int np = 1; np <= 9; ++np) {
        ok_tbl &= min_secure_d_lwe(np, security_level::everyday_80) == want80[np] &&
                  cmlwe_d_lwe_refusal(want80[np], np, security_level::everyday_80).empty();
        ok_ref &= !cmlwe_d_lwe_refusal(want80[np] - 16, np, security_level::everyday_80).empty();
    }
    check(ok_tbl, "everyday_80 min_secure_d_lwe table: 4pl->1216, 5pl->1472, 6pl->1792, 7pl->2048, 8pl->2368, 9pl->2624");
    check(ok_ref, "everyday_80 refuses d one step below table for all 1..9 planes");
    check(!cmlwe_d_lwe_refusal(1024, 4, security_level::everyday_80).empty() &&
          !cmlwe_d_lwe_refusal(1280, 5, security_level::everyday_80).empty() &&
          !cmlwe_d_lwe_refusal(1536, 6, security_level::everyday_80).empty(),
          "everyday_80 refuses sub-80-bit (1024,4), (1280,5), (1536,6)");

    const cipher_params c4_5k = choose_params_3pc(5120, 1, 127, 3, security_level::everyday_80);
    const cipher_params c5_5k = choose_params_3pc(5120, 16, 127, 3, security_level::everyday_80);
    const cipher_params c5_17k = choose_params_3pc(17408, 1, 127, 3, security_level::everyday_80);
    const cipher_params c6 = choose_params_3pc(17408, 127, 127, 3, security_level::everyday_80);
    printf("everyday_80: K=5120 L=1 -> %dpl (d=%d), L=16 -> %dpl (d=%d); K=17408 L=1 -> %dpl (d=%d), L=127 -> %dpl (d=%d)\n",
           c4_5k.n_planes, min_secure_d_lwe(c4_5k.n_planes, security_level::everyday_80),
           c5_5k.n_planes, min_secure_d_lwe(c5_5k.n_planes, security_level::everyday_80),
           c5_17k.n_planes, min_secure_d_lwe(c5_17k.n_planes, security_level::everyday_80),
           c6.n_planes, min_secure_d_lwe(c6.n_planes, security_level::everyday_80));
    check(c4_5k.n_planes == 4 && c5_5k.n_planes == 5 && c5_17k.n_planes == 5 && c6.n_planes == 6,
          "everyday_80 selects 4pl (K=5120 L=1), 5pl (K=5120 L=16 & K=17408 L=1), 6pl (K=17408 L=127)");

    for (int L : {1, 16, 127}) {
        const int64_t K = 5120, T = 4, N = 256;
        std::mt19937_64 rng(900 + L);
        std::vector<float> wf((size_t) N * K);
        for (auto & v : wf) v = (float) ((int) (rng() % 3) - 1) * (0.3f + (float) (rng() % 100) / 100.0f);
        std::vector<uint8_t> blocks((size_t) N * (K / R) * PTQ1_BLOCK_BYTES);
        ggml_quantize_chunk(GGML_TYPE_PTQ1_0, wf.data(), blocks.data(), 0, N, K, nullptr);
        tern_weight w;
        w.n = N; w.k = K; w.blocks = blocks.data();
        if (L > 1) {
            tern_weight_set_scales(w, L);
        } else {
            w.q.assign((size_t) N * (K / R), 1);
            w.row_scale.assign((size_t) N, 1.0f);
        }
        const cipher_params cp = choose_params_3pc_weight(w, 127, 3, 65536, security_level::everyday_80);
        const int d = min_secure_d_lwe(cp.n_planes, security_level::everyday_80);
        cmlwe_key key;
        digest seed{}; seed[0] = (uint8_t) (50 + L);
        check(cmlwe_keygen(key, K, d, cp, seed, security_level::everyday_80), "everyday_80 cmlwe_keygen");
        cmlwe_hints hints;
        cmlwe_precompute_hints(key, w, hints, true);
        std::vector<int32_t> x((size_t) T * K);
        for (auto & v : x) v = (int32_t) (rng() % 255) - 127;
        clamp_rows_admissible(cp, x, T, K);
        digest sa{}, se[3] = {};
        sa[0] = (uint8_t) L; se[0][1] = 1; se[1][1] = 2; se[2][1] = 3;
        cmlwe_ct ct;
        check(cmlwe_encrypt(key, x.data(), T, sa, se, ct), "everyday_80 cmlwe_encrypt");
        job jb;
        jb.m = SUB; jb.k = K; jb.n = N; jb.n_planes = cp.n_planes; jb.w = &w;
        jb.a.assign(cp.n_planes, std::vector<uint8_t>((size_t) SUB * K, 0));
        for (int t = 0; t < cp.n_planes; ++t) std::copy(ct.b[t].begin(), ct.b[t].end(), jb.a[t].begin());
        jb.commit();
        header h; h.root = jb.tree.root();
        std::vector<plane_prep> pps;
        prepare_all_planes(jb, h, pps);
        std::vector<std::vector<uint8_t>> c_primes(cp.n_planes), y(cp.n_planes);
        for (int t = 0; t < cp.n_planes; ++t) {
            mine_stats st;
            mine_plane_cpu(jb, h, t, pps[t], UINT64_MAX >> 8, transcript::product_tile, false, T, c_primes[t], st);
        }
        denoise_planes_rows(jb, pps, c_primes, T, y);
        std::vector<int32_t> z_wrap;
        const weight_meta wm = compute_weight_meta(w);
        lift_ciphertext_quotient(ct, cp.n_planes, w, y, z_wrap, wm.col_l1_max);
        settled_ct sct;
        check(settle_ciphertext_gemm(ct, cp.n_planes, w, y, z_wrap.data(), h.root, sct, &wm, security_level::everyday_80) && sct.valid,
              "everyday_80 2-probe settlement accepts honest miner output");
        auto y_bad = y;
        y_bad[0][0] = (uint8_t) ((y_bad[0][0] + 1) % PRIMES[0]);
        settled_ct sbad;
        check(!settle_ciphertext_gemm(ct, cp.n_planes, w, y_bad, z_wrap.data(), h.root, sbad, &wm, security_level::everyday_80),
              "everyday_80 2-probe settlement rejects +1 tampered miner output");
        cmlwe_shares sh;
        std::vector<int64_t> z;
        cmlwe_dec_timing tm;
        digest dmask{}; dmask[0] = 0x55;
        check(cmlwe_decrypt_3pc_settled(key, ct, w, sct, dmask, sh, &z, tm, &hints), "everyday_80 3pc settled decrypt");
        std::vector<int8_t> wi;
        tern_weight_decode_all(w, wi);
        int64_t bad = 0;
        for (int64_t t = 0; t < T; ++t) for (int64_t c = 0; c < N; ++c) {
            int64_t s = 0;
            for (int64_t q = 0; q < K; ++q) s += (int64_t) x[t * K + q] * wi[c * K + q];
            bad += s != z[t * N + c];
        }
        printf("  everyday_80 L=%3d (%d planes, d=%d): %lld mismatches of %lld (custodian %.2f ms, round %.2f ms)\n",
               L, cp.n_planes, d, (long long) bad, (long long) (T * N), tm.custodian_ms, tm.combine_ms);
        check(bad == 0, "everyday_80 exact round-trip Z == X W_int");
    }
}

// Finding #2 regression: aligned activation x_k = 127 * sign(w_k) must be deterministically refused before encryption.
static void rejects_aligned_activation_exceeding_deterministic_bound() {
    const int64_t K = 17408;
    const cipher_params cp = choose_params_3pc(K, 127, 127, 3, security_level::standard_128);
    // At K=17408, L=127, Q_6: m_bias = 41,748,993 < l1_m = 280,773,632.
    cmlwe_key key;
    digest seed{}; seed[0] = 0xAB;
    check(cmlwe_keygen(key, K, min_secure_d_lwe(cp.n_planes), cp, seed), "keygen for aligned-activation test");
    std::vector<int32_t> x_aligned((size_t) K, 127);
    digest sa{}, se[3] = {};
    cmlwe_ct ct;
    const bool admitted = cmlwe_encrypt(key, x_aligned.data(), 1, sa, se, ct);
    check(!admitted && key.rows_used == 0, "aligned activation exceeding deterministic Cauchy-Schwarz bound is refused before encryption");
    clamp_rows_admissible(cp, x_aligned, 1, K);
    check(cmlwe_encrypt(key, x_aligned.data(), 1, sa, se, ct) && key.rows_used == 1,
          "activation scaled into deterministic Cauchy-Schwarz ball is accepted");
}

// Finding #4 regression: exact witness (Y_c = 42_918_314_169_254, Z_wrap = 13_065) at Everyday80, Q_6, K = 17408, L = 127.
static void rejects_single_prime_p61_overflow_witness_at_q6_k17408_l127() {
    const int64_t K = 17408, N = 1;
    const int n_planes = 6;
    const uint64_t Q6 = 251ULL * 241 * 239 * 233 * 229 * 227;
    const uint64_t Y_FORGE = 42918314169254ULL;
    const int32_t Z_WRAP_FORGE = 13065;
    check((unsigned __int128) Y_FORGE + (unsigned __int128) Q6 * (unsigned __int128) Z_WRAP_FORGE == (unsigned __int128) P61_PRIME,
          "Q_6 witness satisfies Y_c + Q_6 * Z_wrap == P61 exactly");

    // All-+1 PTQ1_0 weight with group scale L = 127 -> col_l1_max = 17408 * 127 = 2,210,816.
    std::vector<float> wf((size_t) K, 1.0f);
    std::vector<uint8_t> blocks((size_t) (K / R) * PTQ1_BLOCK_BYTES);
    ggml_quantize_chunk(GGML_TYPE_PTQ1_0, wf.data(), blocks.data(), 0, N, K, nullptr);
    tern_weight w;
    w.n = N; w.k = K; w.blocks = blocks.data();
    w.q.assign((size_t) (K / R), 127);
    w.row_scale.assign(1, 1.0f / 127.0f);
    const weight_meta wm = compute_weight_meta(w);
    check(wm.col_l1_max == (uint64_t) K * 127ULL, "Q_6 witness weight has exact col_l1_max = 2,210,816");

    cmlwe_ct ct;
    ct.t_tok = 1;
    ct.k = K;
    ct.b_q.assign((size_t) K, 0);
    ct.b.assign((size_t) n_planes, std::vector<uint8_t>((size_t) K, 0));

    std::vector<std::vector<uint8_t>> y_forge((size_t) n_planes, std::vector<uint8_t>(1, 0));
    for (int pl = 0; pl < n_planes; ++pl) {
        y_forge[(size_t) pl][0] = (uint8_t) (Y_FORGE % PRIMES[pl]);
    }
    digest root{}; root[0] = 0x42;
    settled_ct sbad;
    check(!settle_ciphertext_gemm(ct, n_planes, w, y_forge, &Z_WRAP_FORGE, root, sbad, &wm, security_level::everyday_80),
          "use_m61 fallback rejects exact single-prime P61 overflow witness at Q_6 K=17408 L=127");

    std::vector<std::vector<uint8_t>> y_zero((size_t) n_planes, std::vector<uint8_t>(1, 0));
    const int32_t z_zero = 0;
    settled_ct sok;
    check(settle_ciphertext_gemm(ct, n_planes, w, y_zero, &z_zero, root, sok, &wm, security_level::everyday_80) && sok.valid,
          "honest zero output settles cleanly at Q_6 K=17408 L=127");
}

// Verify GPU-native hint precompute matches CPU bit-for-bit and independent per-weight keys hold isolated budgets.
static void test_gpu_hints_and_sealed_nonlin() {
    const int64_t K = 512, N = 256, T = 4;
    std::mt19937_64 rng(2026);
    std::vector<float> wf((size_t) N * K);
    for (auto & v : wf) v = (float) ((int) (rng() % 3) - 1) * (0.3f + (float) (rng() % 100) / 100.0f);
    std::vector<uint8_t> blocks((size_t) N * (K / R) * PTQ1_BLOCK_BYTES);
    ggml_quantize_chunk(GGML_TYPE_PTQ1_0, wf.data(), blocks.data(), 0, N, K, nullptr);
    tern_weight w;
    w.n = N; w.k = K; w.blocks = blocks.data();
    tern_weight_set_scales(w, 16);

    const cipher_params cp = choose_params_3pc_weight(w, 127, 3, 65536, security_level::everyday_80);
    const int d = min_secure_d_lwe(cp.n_planes, security_level::everyday_80);
    cmlwe_key key_a, key_b;
    digest s1{}, s2{}; s1[0] = 1; s2[0] = 2;
    check(cmlwe_keygen(key_a, K, d, cp, s1, security_level::everyday_80) &&
          cmlwe_keygen(key_b, K, d, cp, s2, security_level::everyday_80),
          "independent per-weight keys generate cleanly");
    check(key_a.bytes() == 3ull * (size_t) K * (size_t) (d / 4), "compact 2-bit packed key is 4x smaller than int8 st (8x smaller than s+st)");

    cmlwe_hints hints_cpu_i32, hints_cpu_i16;
    cmlwe_precompute_hints(key_a, w, hints_cpu_i32, false, nullptr);
    cmlwe_precompute_hints(key_a, w, hints_cpu_i16, true, nullptr);
#ifdef DPW_HAVE_GPU
    std::string gerr;
    if (gpu_ctx * g = gpu_init(gerr)) {
        gpu_weight * gw = gpu_weight_upload(g, w);
        if (gw) {
            hint_gemm_fn gfn = [&](const int8_t * sc, int64_t dc, std::vector<int32_t> & out) -> bool {
                std::string e;
                return gpu_int8_gemm(g, gw, sc, dc, out, nullptr, e);
            };
            cmlwe_hints hints_gpu_i32, hints_gpu_i16;
            const double t0 = now_ms();
            cmlwe_precompute_hints(key_a, w, hints_gpu_i32, false, &gfn);
            const double t_gpu = now_ms() - t0;
            cmlwe_precompute_hints(key_a, w, hints_gpu_i16, true, &gfn);
            printf("  GPU hints (%s) computed in %.2f ms\n", gpu_desc(g).c_str(), t_gpu);
            check(hints_gpu_i32.u == hints_cpu_i32.u, "GPU hint precompute (int32) matches CPU bit-for-bit");
            check(hints_gpu_i16.u16 == hints_cpu_i16.u16 && hints_gpu_i16.overflow == hints_cpu_i16.overflow,
                  "GPU hint precompute (compact int16 + sparse overflow) matches CPU bit-for-bit");
            gpu_weight_free(gw);
        }
        gpu_free(g);
    }
#endif

    // Verify sealed DPW_NONLIN=1 share routing: cmlwe_decrypt_3pc_settled with z_client == nullptr leaves Z
    // unreconstructed, dnl_scale_int_shares scales each custodian share independently without client cleartext amax,
    // and dnl_encode_shares_frame emits custodian-isolated DNL2 frames whose sum equals the exact fixed-point product.
    std::vector<int32_t> x((size_t) T * K);
    for (auto & v : x) v = (int32_t) (rng() % 65) - 32;
    digest sa{}, se[3] = {}; sa[0] = 7; se[0][0] = 1; se[1][0] = 2; se[2][0] = 3;
    cmlwe_ct ct;
    check(cmlwe_encrypt(key_a, x.data(), T, sa, se, ct), "encrypt for sealed nonlin test");
    check(key_a.rows_used == (uint64_t) T && key_b.rows_used == 0, "per-weight keys maintain independent sample-cap counters");

    job jb;
    jb.m = SUB; jb.k = K; jb.n = N; jb.n_planes = cp.n_planes; jb.w = &w;
    jb.a.assign(cp.n_planes, std::vector<uint8_t>((size_t) SUB * K, 0));
    for (int t = 0; t < cp.n_planes; ++t) std::copy(ct.b[t].begin(), ct.b[t].end(), jb.a[t].begin());
    jb.commit();
    header h; h.root = jb.tree.root();
    std::vector<std::vector<uint8_t>> y(cp.n_planes);
    for (int t = 0; t < cp.n_planes; ++t) y[t] = solve_plane_cpu(jb, h, t, UINT64_MAX >> 8, transcript::product_tile, false, T).c;
    std::vector<int32_t> z_wrap;
    const weight_meta wm = compute_weight_meta(w);
    lift_ciphertext_quotient(ct, cp.n_planes, w, y, z_wrap, wm.col_l1_max);
    settled_ct sct;
    check(settle_ciphertext_gemm(ct, cp.n_planes, w, y, z_wrap.data(), h.root, sct, &wm, security_level::everyday_80),
          "settled token for sealed nonlin test");

    cmlwe_shares sh_sealed;
    cmlwe_dec_timing tm_s;
    digest dmask{}; dmask[0] = 0x99;
    check(cmlwe_decrypt_3pc_settled(key_a, ct, w, sct, dmask, sh_sealed, nullptr, tm_s, &hints_cpu_i16),
          "sealed 3pc decrypt (z_client == nullptr) succeeds without client plaintext reconstruction");

    std::vector<float> sx((size_t) T, 0.025f);
    const int e_pub = dnl_public_rms_exp(1e-6f, N, 64.0);
    std::array<std::vector<uint64_t>, 3> scaled_sh;
    dnl_scale_int_shares(sh_sealed.z, T, N, sx.data(), w.row_scale.data(), DNL_GATE_FRAC, 0, scaled_sh);

    std::vector<uint8_t> frames[3];
    for (int p = 0; p < 3; ++p) {
        frames[p] = dnl_encode_shares_frame(DNL_SILU, T, N, p, {&scaled_sh}, nullptr);
    }
    check(frames[0].size() == 5 + 8 + 8 + 8 * (size_t) (T * N) && memcmp(frames[0].data(), "DNL2", 4) == 0 && e_pub >= 6,
          "sealed DNL2 frames encode per-custodian shares without cleartext Z or amax");

    // Verify homomorphic share scaling matches exact fixed-point product while no single custodian frame leaks Z.
    std::vector<int8_t> wi;
    tern_weight_decode_all(w, wi);
    int64_t scaled_mism = 0, single_leaks = 0;
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t c = 0; c < N; ++c) {
            int64_t z_exact = 0;
            for (int64_t q = 0; q < K; ++q) z_exact += (int64_t) x[(size_t) t * K + q] * wi[(size_t) c * K + q];
            const int64_t mul = (int64_t) std::llround(std::ldexp((double) sx[(size_t) t] * (double) w.row_scale[(size_t) c], DNL_GATE_FRAC));
            const int64_t want = z_exact * mul;
            const size_t idx = (size_t) t * N + c;
            uint64_t s = 0;
            for (int p = 0; p < 3; ++p) {
                uint64_t v = 0;
                memcpy(&v, frames[p].data() + 21 + 8 * idx, 8);
                s = (s + v) % P61_PRIME;
                const int64_t sv = v > P61_PRIME / 2 ? (int64_t) v - (int64_t) P61_PRIME : (int64_t) v;
                if (sv == want) single_leaks++;
            }
            const int64_t got = s > P61_PRIME / 2 ? (int64_t) s - (int64_t) P61_PRIME : (int64_t) s;
            if (got != want) scaled_mism++;
        }
    }
    check(scaled_mism == 0 && single_leaks == 0,
          "sealed DNL2 share frames sum to exact fixed-point product with zero single-custodian leakage");
}

int main() {
    d_lwe_table();
    round_trip(512, 6);
    round_trip(4096, 7);
    joint_round_window();
    round_trip_3pc(512);
    round_trip_3pc(5120);
    round_trip_3pc(17408);
    test_everyday_80();
    rejects_aligned_activation_exceeding_deterministic_bound();
    rejects_single_prime_p61_overflow_witness_at_q6_k17408_l127();
    test_gpu_hints_and_sealed_nonlin();
    printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
