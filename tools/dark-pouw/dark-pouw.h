// Dark-PoUW: low-rank tile-transcript proof of useful work over ternary (PTQ1_0) weights.
// CPU reference + NEON miner. Transcript, noise and commitment formats follow the dark-pouw reference crate.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace dpw {

using digest = std::array<uint8_t, 32>;

constexpr int R    = 128; // K-slab rank, equal to the PTQ1_0 group size
constexpr int SUB  = 16;  // hashed sub-tile edge
constexpr int RATE = 136;
constexpr int TAIL_LEN = 10 + SUB * SUB;
constexpr int PTQ1_BLOCK_BYTES = 28;

namespace ds {
constexpr uint8_t LEAF = 0x10, NODE = 0x11, NOISE = 0x12, TICKET = 0x13, FREIVALDS = 0x14, KEYGEN = 0x15, SEED = 0x17;
}

// 7 byte primes; plane t uses PRIMES[t]
constexpr uint32_t PRIMES[9] = {251, 241, 239, 233, 229, 227, 223, 211, 199};

void keccak_p12(uint64_t st[25]);

struct field_stream {
    uint64_t st[25];
    uint8_t  buf[RATE];
    int      pos = 0;

    uint8_t  next_byte();
    uint32_t next_mod(uint32_t p);
    uint64_t next_u64();
    uint64_t next_below(uint64_t q);
};

// TurboSHAKE256 (Keccak-p[1600,12], rate 136)
struct ts {
    uint64_t st[25] = {};
    uint8_t  buf[RATE] = {};
    int      pos = 0;
    uint8_t  domain;

    explicit ts(uint8_t domain) : domain(domain) {}
    ts & absorb(const void * data, size_t len);
    ts & absorb_u32(uint32_t x) { return absorb(&x, 4); }
    ts & absorb_u64(uint64_t x) { return absorb(&x, 8); }
    digest digest_out();
    field_stream reader();

  private:
    void xor_block();
    void finalize();
};

digest node_hash(const digest & l, const digest & r);

struct merkle {
    std::vector<std::vector<digest>> levels;
    void build(std::vector<digest> leaves);
    digest root() const { return levels.back()[0]; }
    std::vector<digest> path(size_t idx) const;
};
bool merkle_verify(const digest & root, digest leaf, size_t idx, const std::vector<digest> & path);

struct header {
    digest   sigma{};
    uint64_t eta = 0;
    digest   root{};
    void rate_prefix(uint8_t out[RATE]) const;
    void ticket_midstate(uint64_t st[25]) const; // state after absorbing the rate prefix
};

enum kind : uint8_t { EL = 0, ER = 1, FL = 2, FR = 3 };

bool is_invertible(const uint8_t * m, int r, uint32_t p);
std::vector<uint8_t> noise_block(const header & h, int t, kind k, int idx, uint32_t p, int r = R);

struct noise {
    std::vector<uint8_t> el; // M x r
    std::vector<uint8_t> er; // r x K
    std::vector<uint8_t> fl; // K x r
    std::vector<uint8_t> fr; // r x N
};
noise sample_noise(const header & h, int t, int64_t m, int64_t k, int64_t n, uint32_t p);

// ternary weight W, N rows of K in PTQ1_0 blocks; integer value w[n,k] = trit * q[n, k/128]
struct tern_weight {
    int64_t n = 0, k = 0;
    const uint8_t * blocks = nullptr; // n * (k/128) blocks of 28 bytes
    std::vector<int8_t> q;            // n * (k/128) integer group scales, empty means q = 1
    std::vector<float>  row_scale;    // n, float scale per integer unit: w_float = row_scale[n] * w_int

    int8_t qs(int64_t row, int64_t blk) const { return q.empty() ? 1 : q[row * (k / R) + blk]; }
    void decode_block(int64_t row, int64_t blk, int8_t out[R]) const; // trit * q
};

// trits of one PTQ1_0 block in element order, values in {-1, 0, 1}
void ptq1_0_decode_trits(const uint8_t * blk, int8_t out[R]);
float ptq1_0_scale(const uint8_t * blk);

// integerize group scales: q = round(L * d / max_row(d)), row_scale = max_row(d) / L
void tern_weight_set_scales(tern_weight & w, int L);

// smallest number of planes s.t. prod(primes) > 2 * (delta * K * x_max * L + e_max * K * L)
struct cipher_params {
    int      n_planes;
    uint64_t q;       // product of plane primes
    uint64_t delta;
};
cipher_params choose_params(int64_t k, int L, int x_max = 127, int e_max = 3);

struct mine_stats {
    uint64_t subtiles = 0;
    uint64_t best     = UINT64_MAX;
    uint64_t winners  = 0;
    uint16_t bi = 0, bl = 0, bj = 0;
    uint8_t  su = 0, sv = 0;
    void merge(const mine_stats & o);
};

enum class transcript { product_tile = 0, running_sum = 1 };

uint64_t single_ticket(const header & h, int t, int i, int l, int j, int su, int sv, const uint8_t sub[256]);

// Commitment over A planes (M x K bytes each) and the weight planes (w mod p_t)
std::vector<digest> weight_leaves(const tern_weight & w, int n_planes, int a_planes_for_index = -1);
std::vector<digest> act_leaves(const std::vector<std::vector<uint8_t>> & a, int64_t m, int64_t k);
digest strip_leaf_hash(uint8_t which, int t, int b0, int b1, int sub, const uint8_t * data, size_t len);
void extract_a_strip(const uint8_t * plane, int64_t cols, int bi, int bl, int su, uint8_t * out);
void extract_w_strip(const tern_weight & w, uint32_t p, int bl, int bj, int sv, uint8_t * out);

struct job {
    int64_t m = 0, k = 0, n = 0;
    int     n_planes = 0;
    std::vector<std::vector<uint8_t>> a; // per plane, M x K, values < p_t
    const tern_weight * w = nullptr;
    const int8_t * w_i8 = nullptr; // optional decoded W (N x K), shared by the CPU miner and denoise
    merkle tree;

    // w_leaves: cached weight_leaves(*w, n_planes); computed here if empty
    void commit(const std::vector<digest> * w_leaves = nullptr);
    size_t leaf_idx_a(int t, int bi, int bl, int su) const;
    size_t leaf_idx_b(int t, int bl, int bj, int sv) const;
};

struct plane_timing {
    double noise_ms = 0, prep_ms = 0, mine_ms = 0, denoise_ms = 0;
};

struct plane_out {
    std::vector<uint8_t> c; // n_out_rows x N, (A * W) mod p_t
    mine_stats st;
    plane_timing tm;
};

// Noised operands shared by the CPU and GPU miners
struct plane_prep {
    noise nz;
    std::vector<uint8_t> a1; // A' = A + E_L E_R mod p, M x K
    std::vector<uint8_t> pl; // P_{.,l} = A'_{.,l} F_{L,l} mod p, M x K
};
plane_prep prepare_plane(const job & jb, const header & h, int t);

// C = C' - (A F_L) F_R - E_L (E_R B') mod p on the first n_out rows
void denoise_plane(const job & jb, int t, const plane_prep & pp, const std::vector<uint8_t> & c_prime, int64_t n_out, std::vector<uint8_t> & c);

// fused K-loop mining on the noised operands: C' (first n_out rows) and transcript stats
void mine_plane_cpu(const job & jb, const header & h, int t, const plane_prep & pp, uint64_t target, transcript tm, bool do_hash, int64_t n_out,
                    std::vector<uint8_t> & c_prime, mine_stats & st, std::vector<mine_stats> * per_tile = nullptr);

plane_out solve_plane_cpu(const job & jb, const header & h, int t, uint64_t target, transcript tm, bool do_hash, int64_t n_out);

// Stacked-H cheater operands: H stack laid out like P (M x K, block (i, l) = E_{L,i} E_{R,l} F_{L,l})
void cheater_operands(int64_t m, int64_t k, int64_t n, const header & h, int t, std::vector<uint8_t> & hstack, noise & nz);
mine_stats mine_cheater_cpu(int64_t m, int64_t k, int64_t n, const header & h, int t, const std::vector<uint8_t> & hstack, const noise & nz, uint64_t target);

// A = B = 0 stacked-H cheater: M_{i,l,j} = H_{i,l} F_{R,j}, skips the weights and the denoise
mine_stats solve_plane_cheater_cpu(int64_t m, int64_t k, int64_t n, const header & h, int t, uint64_t target, double * ms);

// Winning sub-tile opening
struct tile_proof {
    uint16_t t, i, l, j;
    uint8_t  su, sv;
    uint8_t  m_sub[256];
    std::vector<uint8_t> a_strip, b_strip;
    std::vector<digest>  a_path, b_path;
    size_t bytes() const { return 12 + 256 + a_strip.size() + b_strip.size() + 32 * (a_path.size() + b_path.size()); }
};
tile_proof prove_tile(const job & jb, const header & h, int t, const mine_stats & st);
bool verify_tile(const header & h, int64_t m, int64_t k, int64_t n, int n_planes, const tile_proof & pf, uint64_t target);

// Generic mod-p products (centered int8 operands, exact int32 accumulation)
// C[m][n] = sum_k X[m][k] Y[k][n] mod p; X is rows x depth, Yt is cols x depth (transposed), both centered int8
void gemm_i8_tn(const int8_t * X, int64_t ldx, const int8_t * Yt, int64_t ldy, int64_t rows, int64_t cols, int64_t depth, int32_t * out, int64_t ldo);
void center_bytes(const uint8_t * in, int8_t * out, size_t n, uint32_t p);
uint8_t mod_p(int64_t v, uint32_t p);

// Thread pool
void parallel_for(int64_t n, const std::function<void(int64_t)> & fn);
int  n_threads();
void set_threads(int n);

double now_ms();
std::string hex(const uint8_t * d, size_t n);

// Compact Matrix-LWE over Q = prod of the plane primes, keys split over 3 custodians.
// B = sum_p (A S_p + Delta m_p + E_p) mod Q with sum_p m_p = X; A in Z_Q^{T x d} from (seed_a, batch).
// Custodian p keeps G_p = A S_p; its partial decryption is G_p W. Every step runs per prime plane.
constexpr uint64_t CMLWE_SAMPLE_CAP = 1ull << 16;

// Smallest LWE dimension d for a key over Q = PRIMES[0] * ... * PRIMES[n_planes - 1]: at least 128-bit
// classical core-SVP against one corrupt custodian (it strips its own S_p, E_p and faces two honest shares:
// sigma_s = sqrt(2/3), sigma_e = sqrt(1/2), P(s_i = 0) = 1/2), minimum over primal uSVP, dual and the
// probability-ordered dual hybrid of ePrint 2026/2117, with m <= CMLWE_SAMPLE_CAP samples per key.
// Estimate (hfhss spikes/compact_mlwe_lwe_estimate.py --planes), classical bits at d and at d - 512:
//   planes <= 5: 2048 (5: 139.7 / 94.2)   6: 2560 (149.5 / 110.4)   7: 3072 (157.0 / 122.7)
//   8: 3584 (162.9 / 132.1)   9: 4096 (167.9 / 140.2)
constexpr int CMLWE_D_LWE_BY_PLANES[10] = {0, 2048, 2048, 2048, 2048, 2048, 2560, 3072, 3584, 4096};
int min_secure_d_lwe(int n_planes);
// Empty when a key of dimension d over n_planes planes is allowed (d % 16 == 0 and
// d >= min_secure_d_lwe(n_planes); larger d is always allowed), else the reason it is refused.
std::string cmlwe_d_lwe_refusal(int d, int n_planes);

struct cmlwe_key {
    int      d = 0;
    int64_t  k = 0;
    cipher_params cp{};
    std::array<std::vector<int8_t>, 3> st; // S_p^T, K x d, entries in {-1, 0, 1}
    uint64_t rows_used = 0;
    uint64_t batches = 0;
};
// Refuses (returns false, key left empty with d = 0 so cmlwe_encrypt refuses it too) any (d, cp.n_planes) pair
// cmlwe_d_lwe_refusal rejects.
[[nodiscard]] bool cmlwe_keygen(cmlwe_key & key, int64_t k, int d, const cipher_params & cp, const digest & seed);

struct cmlwe_ct {
    int64_t t_tok = 0;
    digest  seed_a{};
    uint64_t batch = 0;
    std::vector<std::vector<uint8_t>> b;                 // per plane, T x K: what the miner sees
    std::array<std::vector<std::vector<uint8_t>>, 3> g;  // custodian p, per plane, T x K
};
// x: T x K integers with |x| <= 127. Returns false when the key's sample cap would be exceeded or the key's
// dimension is below min_secure_d_lwe for its plane count.
bool cmlwe_encrypt(cmlwe_key & key, const int32_t * x, int64_t t_tok, const digest & seed_a, const digest seed_e[3], const digest & seed_m, cmlwe_ct & ct);

struct cmlwe_dec_timing {
    double custodian_ms = 0, combine_ms = 0;
};
// y: per plane, T x N residues of B W (miner output). z: T x N exact X W_int.
void cmlwe_decrypt(const cmlwe_key & key, const cmlwe_ct & ct, const tern_weight & w, const std::vector<std::vector<uint8_t>> & y, std::vector<int64_t> & z, cmlwe_dec_timing & tm, const int8_t * w_i8 = nullptr);

// all of W as int8 (N x K), trit * q
void tern_weight_decode_all(const tern_weight & w, std::vector<int8_t> & out);

// Freivalds settlement of X = A W over the integers, modulo p61 and M61 (probes hashed from the claim)
bool settle_integer_gemm(const int64_t * a, int64_t m, int64_t k, const tern_weight & w, const int64_t * x, int64_t a_abs_max, const digest & ctx);

} // namespace dpw
