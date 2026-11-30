// Cross-check against vectors from the dark-pouw reference crate:
//   llama-dark-pouw-test M K N <prefix>   reads <prefix>.json and <prefix>.c<t>.bin
#include "dark-pouw.h"
#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

using namespace dpw;

struct xs {
    uint64_t s;
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
};

static std::string slurp(const std::string & fn) {
    std::ifstream f(fn, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static uint64_t json_u64(const std::string & js, size_t from, const char * key) {
    const size_t at = js.find(std::string("\"") + key + "\":", from);
    return strtoull(js.c_str() + at + strlen(key) + 3, nullptr, 10);
}

// Plain Gaussian elimination with % p: the reference for is_invertible (SIMD row updates).
static bool invertible_ref(std::vector<uint32_t> a, int r, uint32_t p) {
    for (int col = 0; col < r; ++col) {
        int piv = -1;
        for (int row = col; row < r && piv < 0; ++row) if (a[(size_t) row * r + col] % p) piv = row;
        if (piv < 0) return false;
        for (int k = 0; k < r; ++k) std::swap(a[(size_t) piv * r + k], a[(size_t) col * r + k]);
        uint32_t inv = 1;
        for (uint32_t e = p - 2, b = a[(size_t) col * r + col] % p; e; e >>= 1, b = b * b % p) if (e & 1) inv = inv * b % p;
        for (int row = col + 1; row < r; ++row) {
            const uint32_t f = (p - a[(size_t) row * r + col] % p) * inv % p;
            for (int k = 0; k < r; ++k) a[(size_t) row * r + k] = (a[(size_t) row * r + k] + f * a[(size_t) col * r + k]) % p;
        }
    }
    return true;
}

static int invertibility_vs_reference() {
    xs g{0x1234567ULL};
    int bad = 0, singular_seen = 0;
    for (int pi = 0; pi < 9; ++pi) {
        const uint32_t p = PRIMES[pi];
        for (int trial = 0; trial < 40; ++trial) {
            const int r = trial % 2 ? 128 : 3 + (int) (g.next() % 40);
            std::vector<uint8_t> m((size_t) r * r);
            for (auto & v : m) v = (uint8_t) (g.next() % p);
            if (trial % 4 >= 2) {
                // singular: one row a combination of two others
                const int i = (int) (g.next() % r), j = (i + 1) % r, k = (i + 2) % r;
                const uint32_t c = (uint32_t) (g.next() % p);
                for (int q = 0; q < r; ++q) m[(size_t) i * r + q] = (uint8_t) ((m[(size_t) j * r + q] + c * m[(size_t) k * r + q]) % p);
            }
            const bool want = invertible_ref(std::vector<uint32_t>(m.begin(), m.end()), r, p);
            singular_seen += !want;
            bad += is_invertible(m.data(), r, p) != want;
        }
    }
    printf("is_invertible vs reference: %d mismatches over 360 matrices (%d singular)\n", bad, singular_seen);
    return bad == 0 && singular_seen >= 180 ? 0 : 1;
}

int main(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "--invertibility") return invertibility_vs_reference();
    if (argc < 5) {
        fprintf(stderr, "usage: %s M K N prefix\n", argv[0]);
        return 2;
    }
    const int64_t m = atoll(argv[1]), k = atoll(argv[2]), n = atoll(argv[3]);
    const std::string pre = argv[4];
    const std::string js = slurp(pre + ".json");
    const int n_planes = 2;

    xs g{0x9E3779B97F4A7C15ULL};
    std::vector<int64_t> a_int((size_t) m * k);
    for (auto & v : a_int) v = (int64_t) (g.next() % (1ULL << 41)) - (1LL << 40);
    std::vector<int8_t> b_int((size_t) k * n);
    for (auto & v : b_int) v = (int8_t) ((int) (g.next() % 3) - 1);

    // W rows = output columns of B
    std::vector<float> wf((size_t) n * k);
    for (int64_t c = 0; c < n; ++c) for (int64_t r = 0; r < k; ++r) wf[(size_t) c * k + r] = b_int[(size_t) r * n + c];
    std::vector<uint8_t> blocks((size_t) n * (k / R) * PTQ1_BLOCK_BYTES);
    ggml_quantize_chunk(GGML_TYPE_PTQ1_0, wf.data(), blocks.data(), 0, n, k, nullptr);
    tern_weight w;
    w.n = n; w.k = k; w.blocks = blocks.data();

    int fails = 0;
    auto check = [&](bool ok, const char * what) { printf("  [%s] %s\n", ok ? "ok" : "FAIL", what); fails += !ok; };

    // decode round trip
    {
        int8_t t[R];
        bool ok = true;
        for (int64_t c = 0; c < n && ok; ++c) for (int64_t l = 0; l < k / R && ok; ++l) {
            w.decode_block(c, l, t);
            for (int e = 0; e < R; ++e) ok &= t[e] == b_int[(size_t) (l * R + e) * n + c];
        }
        check(ok, "PTQ1_0 decode == ternary source");
    }

    job jb;
    jb.m = m; jb.k = k; jb.n = n; jb.n_planes = n_planes; jb.w = &w;
    jb.a.resize(n_planes);
    for (int t = 0; t < n_planes; ++t) {
        jb.a[t].resize((size_t) m * k);
        for (size_t q = 0; q < a_int.size(); ++q) jb.a[t][q] = mod_p(a_int[q], PRIMES[t]);
    }
    jb.commit();
    header h;
    h.sigma.fill(7);
    h.eta = 42;
    h.root = jb.tree.root();
    const std::string root_hex = hex(h.root.data(), 32);
    printf("root %s\n", root_hex.c_str());
    check(js.find(root_hex) != std::string::npos, "Merkle root == crate");
    {
        // the cached-suffix build (weight leaves' lower levels reused) gives the same root and the same paths
        job jc = jb;
        merkle_suffix wt;
        wt.build(weight_leaves(w, n_planes), 3);
        jc.commit_cached(wt);
        bool same_paths = jc.tree.root() == jb.tree.root();
        const size_t n_leaves = jb.tree.levels[0].size();
        for (size_t q = 0; same_paths && q < n_leaves; q += 7) same_paths = jc.tree.path(q) == jb.tree.path(q);
        check(same_paths, "cached-suffix Merkle build: same root and paths as the full build");
    }

    const uint64_t target = UINT64_MAX / 64;
    {
        // denoise of every plane in one pass over W (stacked rows) == crate C of each plane
        std::vector<int8_t> wi8;
        tern_weight_decode_all(w, wi8);
        job jf = jb;
        jf.w_i8 = wi8.data();
        std::vector<plane_prep> pps;
        std::vector<std::vector<uint8_t>> cps;
        for (int t = 0; t < n_planes; ++t) {
            pps.push_back(prepare_plane(jf, h, t));
            std::vector<uint8_t> cp_;
            mine_stats st_;
            mine_plane_cpu(jf, h, t, pps.back(), target, transcript::product_tile, false, m, cp_, st_);
            cps.push_back(cp_);
        }
        std::vector<std::vector<uint8_t>> cf;
        denoise_planes_rows(jf, pps, cps, m, cf);
        bool same = true;
        for (int t = 0; t < n_planes; ++t) {
            const std::string cref = slurp(pre + ".c" + std::to_string(t) + ".bin");
            same &= cref.size() == cf[t].size() && memcmp(cref.data(), cf[t].data(), cref.size()) == 0;
        }
        check(same, "all-plane fused denoise == crate C of every plane");
    }
    merkle w_tree;
    const registered_weight w_reg = register_weight(w, n_planes, &w_tree);
    check(js.find("\"w_registered_root\":\"" + hex(w_reg.root.data(), 32) + "\"") != std::string::npos, "registered weight root == crate");
    size_t at = 0;
    for (int t = 0; t < n_planes; ++t) {
        at = js.find("{\"p\":", at + 1);
        printf("plane %d p=%u\n", t, PRIMES[t]);
        auto er0 = noise_block(h, t, ER, 0, PRIMES[t]);
        const size_t eh = js.find("\"er0_head\":\"", at) + 12;
        check(js.compare(eh, 32, hex(er0.data(), 16)) == 0, "ER block 0 == crate");

        plane_out po = solve_plane_cpu(jb, h, t, target, transcript::product_tile, true, m);
        const std::string cref = slurp(pre + ".c" + std::to_string(t) + ".bin");
        check(cref.size() == po.c.size() && memcmp(cref.data(), po.c.data(), cref.size()) == 0, "denoised C == crate C");
        bool exact = true;
        for (int64_t r = 0; r < m && exact; ++r) for (int64_t c = 0; c < n && exact; ++c) {
            int64_t s = 0;
            for (int64_t q = 0; q < k; ++q) s += (int64_t) jb.a[t][(size_t) r * k + q] * b_int[(size_t) q * n + c];
            exact &= po.c[(size_t) r * n + c] == mod_p(s, PRIMES[t]);
        }
        check(exact, "denoised C == A*B mod p");
        check(po.st.best == json_u64(js, at, "best"), "best ticket == crate");
        {
            const size_t ba = js.find("\"best_at\":[", at) + 11;
            unsigned bi = 0, bl = 0, bj = 0, su = 0, sv = 0;
            sscanf(js.c_str() + ba, "%u,%u,%u,%u,%u", &bi, &bl, &bj, &su, &sv);
            check(po.st.bi == bi && po.st.bl == bl && po.st.bj == bj && po.st.su == su && po.st.sv == sv, "best ticket coordinates == crate");
            check(po.st.subtiles == json_u64(js, at, "subtiles"), "sub-tile count == crate");
        }
        check(po.st.winners == json_u64(js, at, "winners"), "winner count == crate");
        printf("  best=%llu at (%u,%u,%u,%u,%u) winners=%llu subtiles=%llu  [prep %.1f mine %.1f denoise %.1f ms]\n",
               (unsigned long long) po.st.best, po.st.bi, po.st.bl, po.st.bj, po.st.su, po.st.sv,
               (unsigned long long) po.st.winners, (unsigned long long) po.st.subtiles, po.tm.prep_ms, po.tm.mine_ms, po.tm.denoise_ms);

        plane_out rs = solve_plane_cpu(jb, h, t, target, transcript::running_sum, true, m);
        check(rs.st.best == json_u64(js, at, "rs_best") && rs.st.winners == json_u64(js, at, "rs_winners"), "RunningSum best/winners == crate");

        mine_stats cz = solve_plane_cheater_cpu(m, k, n, h, t, target, nullptr);
        check(cz.best == json_u64(js, at, "cheat_best") && cz.winners == json_u64(js, at, "cheat_winners"), "stacked cheater == crate");

        // The target is the one fixed before mining; a plane without a winner has no valid proof at it.
        tile_proof pf = prove_tile(jb, h, t, po.st);
        const std::vector<digest> w_path = weight_opening(w_tree, k, n, pf);
        check(verify_tile(h, m, k, n, n_planes, pf, target) == (po.st.winners > 0), "best tile verifies at the committed target iff it wins");
        check(verify_tile_registered(h, m, k, n, n_planes, pf, UINT64_MAX, w_reg, w_path), "best tile opens against the registered weight");
        tile_proof bad = pf;
        bad.a_strip[3] = (uint8_t) ((bad.a_strip[3] + 1) % PRIMES[t]);
        check(!verify_tile(h, m, k, n, n_planes, bad, UINT64_MAX), "tampered proof rejected");
        printf("  proof %zu bytes\n", pf.bytes());
    }
    // #tooth: the stacked-H cheater's own job (A = 0, every weight scale 0, so B = 0). Its best tile verifies under its
    // own root, so verify_tile alone accepts it; verify_tile_registered rejects it for any opening it can build.
    {
        tern_weight wz = w;
        wz.q.assign((size_t) n * (k / R), 0);
        job jz;
        jz.m = m; jz.k = k; jz.n = n; jz.n_planes = n_planes; jz.w = &wz;
        jz.a.assign(n_planes, std::vector<uint8_t>((size_t) m * k, 0));
        jz.commit();
        header hz = h;
        hz.root = jz.tree.root();
        const uint64_t easy = UINT64_MAX / 4;
        mine_stats cz = solve_plane_cheater_cpu(m, k, n, hz, 0, easy, nullptr);
        tile_proof pz = prove_tile(jz, hz, 0, cz);
        merkle wz_tree;
        register_weight(wz, n_planes, &wz_tree);
        check(cz.winners > 0 && verify_tile(hz, m, k, n, n_planes, pz, easy), "cheater's zero-job proof passes the root-only verifier");
        check(!verify_tile_registered(hz, m, k, n, n_planes, pz, easy, w_reg, weight_opening(w_tree, k, n, pz)) &&
                  !verify_tile_registered(hz, m, k, n, n_planes, pz, easy, w_reg, weight_opening(wz_tree, k, n, pz)),
              "registered-weight verifier rejects the cheater's proof");
        check(w_reg.admissible(), "the test weight is admissible (every block of rank >= R - RANK_SLACK)");
        {
            uint8_t d3[9] = {1, 0, 0, 0, 1, 0, 0, 0, 251};
            check(rank_mod_p(d3, 3, 251) == 2, "rank_mod_p reduces entries: diag(1, 1, 251) has rank 2 mod 251");
        }
        merkle wz_tree2;
        const registered_weight zreg = register_weight(wz, n_planes, &wz_tree2);
        check(zreg.min_block_rank == 0 && !zreg.admissible() &&
                  !verify_tile_registered(hz, m, k, n, n_planes, pz, easy, zreg, weight_opening(wz_tree2, k, n, pz)),
              "a zero weight's own record is inadmissible: registering B = 0 does not help the cheater");
        registered_weight other = w_reg;
        other.n_planes = n_planes - 1;
        tile_proof ph = prove_tile(jb, h, 0, solve_plane_cpu(jb, h, 0, easy, transcript::product_tile, true, m).st);
        check(!verify_tile_registered(h, m, k, n, n_planes, ph, easy, other, weight_opening(w_tree, k, n, ph)), "record with another plane count rejected");
    }
    // joint rounding vectors: (u0, u1, u2) -> the three F_p61 shares, same dealer streams as the crate
    {
        const size_t jat = js.find("\"jr\":");
        const uint64_t q = json_u64(js, jat, "q"), mb = json_u64(js, jat, "m_bias");
        const uint32_t db = (uint32_t) json_u64(js, jat, "delta_bits");
        const size_t sat = js.find("\"mask_seed\":\"", jat) + 13;
        digest seed{};
        for (int i = 0; i < 32; ++i) seed[i] = (uint8_t) strtoul(js.substr(sat + 2 * i, 2).c_str(), nullptr, 16);
        const joint_round jr(q, db, mb);
        size_t e = js.find("\"entries\":[", jat) + 11;
        int n = 0, bad = 0;
        field_stream stq, stp;
        for (;; ++n) {
            e = js.find('[', e);
            if (e == std::string::npos) break;
            unsigned long long v[6];
            if (sscanf(js.c_str() + e, "[%llu,%llu,%llu,%llu,%llu,%llu]", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]) != 6) break;
            if (n % 64 == 0) joint_round_streams(seed, (uint64_t) (n / 64), stq, stp);
            const uint64_t u[3] = {v[0], v[1], v[2]};
            const auto o = jr.round_entry((size_t) n, u, stq, stp);
            bad += o[0] != v[3] || o[1] != v[4] || o[2] != v[5];
            e += 1;
        }
        printf("joint rounding: %d entries, %d mismatches\n", n, bad);
        check(n > 0 && bad == 0, "joint rounding shares == crate JointRoundParams::round_entry");
    }
    printf("%s (%d failures)\n", fails ? "FAILED" : "ALL OK", fails);
    return fails ? 1 : 0;
}
