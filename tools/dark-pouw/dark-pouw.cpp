#include "dark-pouw.h"

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

namespace dpw {

// ---------------------------------------------------------------- Keccak / TurboSHAKE256

static const uint64_t RC12[12] = {
    0x000000008000808BULL, 0x800000000000008BULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800AULL, 0x800000008000000AULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL,
};
static const int RHO[24] = {1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44};
static const int PI[24]  = {10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1};

static inline uint64_t rotl(uint64_t x, int s) { return (x << s) | (x >> ((64 - s) & 63)); }

void keccak_p12(uint64_t st[25]) {
    for (int rnd = 0; rnd < 12; ++rnd) {
        uint64_t c[5];
        for (int x = 0; x < 5; ++x) {
            c[x] = st[x] ^ st[x + 5] ^ st[x + 10] ^ st[x + 15] ^ st[x + 20];
        }
        for (int x = 0; x < 5; ++x) {
            const uint64_t d = c[(x + 4) % 5] ^ rotl(c[(x + 1) % 5], 1);
            for (int y = 0; y < 25; y += 5) {
                st[x + y] ^= d;
            }
        }
        uint64_t cur = st[1];
        for (int t = 0; t < 24; ++t) {
            const int dst = PI[t];
            const uint64_t tmp = st[dst];
            st[dst] = rotl(cur, RHO[t]);
            cur = tmp;
        }
        for (int y = 0; y < 25; y += 5) {
            const uint64_t r0 = st[y], r1 = st[y + 1], r2 = st[y + 2], r3 = st[y + 3], r4 = st[y + 4];
            st[y + 0] = r0 ^ (~r1 & r2);
            st[y + 1] = r1 ^ (~r2 & r3);
            st[y + 2] = r2 ^ (~r3 & r4);
            st[y + 3] = r3 ^ (~r4 & r0);
            st[y + 4] = r4 ^ (~r0 & r1);
        }
        st[0] ^= RC12[rnd];
    }
}

static inline void xor_rate(uint64_t st[25], const uint8_t * b) {
    for (int i = 0; i < RATE / 8; ++i) {
        uint64_t v;
        memcpy(&v, b + 8 * i, 8);
        st[i] ^= v;
    }
}

void ts::xor_block() { xor_rate(st, buf); }

ts & ts::absorb(const void * data, size_t len) {
    const uint8_t * p = (const uint8_t *) data;
    while (len > 0) {
        const size_t take = std::min<size_t>(RATE - pos, len);
        memcpy(buf + pos, p, take);
        pos += (int) take;
        p += take;
        len -= take;
        if (pos == RATE) {
            xor_block();
            keccak_p12(st);
            pos = 0;
        }
    }
    return *this;
}

void ts::finalize() {
    memset(buf + pos, 0, RATE - pos);
    buf[pos] ^= domain;
    buf[RATE - 1] ^= 0x80;
    xor_block();
    keccak_p12(st);
}

digest ts::digest_out() {
    finalize();
    digest out;
    memcpy(out.data(), st, 32);
    return out;
}

field_stream ts::reader() {
    finalize();
    field_stream fs;
    memcpy(fs.st, st, sizeof(st));
    memcpy(fs.buf, st, RATE);
    fs.pos = 0;
    return fs;
}

uint8_t field_stream::next_byte() {
    if (pos == RATE) {
        keccak_p12(st);
        memcpy(buf, st, RATE);
        pos = 0;
    }
    return buf[pos++];
}

uint32_t field_stream::next_mod(uint32_t p) {
    for (;;) {
        const uint32_t b = next_byte();
        if (b < p) {
            return b;
        }
    }
}

uint64_t field_stream::next_u64() {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= (uint64_t) next_byte() << (8 * i);
    }
    return v;
}

uint64_t field_stream::next_below(uint64_t q) {
    uint64_t np2 = 1;
    while (np2 < q) {
        np2 <<= 1;
    }
    const uint64_t mask = np2 - 1;
    for (;;) {
        const uint64_t x = next_u64() & mask;
        if (x < q) {
            return x;
        }
    }
}

// ---------------------------------------------------------------- Merkle

digest node_hash(const digest & l, const digest & r) {
    ts h(ds::NODE);
    h.absorb(l.data(), 32).absorb(r.data(), 32);
    return h.digest_out();
}

digest zero_node(int l) {
    static std::mutex mu;
    static std::vector<digest> z{digest{}};
    std::lock_guard<std::mutex> lk(mu);
    while ((int) z.size() <= l) {
        z.push_back(node_hash(z.back(), z.back()));
    }
    return z[(size_t) l];
}

digest merkle::node(int l, size_t i) const {
    return i < levels[(size_t) l].size() ? levels[(size_t) l][i] : zero_node(l);
}

// next level from the stored nodes of level l (a missing right child is the zero subtree of level l)
static std::vector<digest> merkle_up(const std::vector<digest> & prev, int l) {
    std::vector<digest> next((prev.size() + 1) / 2);
    const digest z = zero_node(l);
    parallel_for((int64_t) next.size(), [&](int64_t i) {
        next[i] = node_hash(prev[2 * i], 2 * i + 1 < (int64_t) prev.size() ? prev[2 * i + 1] : z);
    });
    return next;
}

void merkle::build(std::vector<digest> leaves) {
    depth = 0;
    while ((size_t) 1 << depth < leaves.size()) {
        ++depth;
    }
    if (leaves.empty()) {
        leaves.push_back(digest{});
    }
    levels.clear();
    levels.push_back(std::move(leaves));
    for (int l = 0; l < depth; ++l) {
        levels.push_back(merkle_up(levels.back(), l));
    }
}

void merkle_suffix::build(const std::vector<digest> & leaves, int cl) {
    cached_levels = cl;
    n_leaves = leaves.size();
    lv.clear();
    lv.push_back(leaves);
    for (int l = 0; l < cl; ++l) {
        lv.push_back(merkle_up(lv.back(), l));
    }
}

void merkle::build_split(std::vector<digest> prefix, const merkle_suffix & sfx) {
    const size_t np = prefix.size(), total = np + sfx.n_leaves;
    depth = 0;
    while ((size_t) 1 << depth < total) {
        ++depth;
    }
    // cached levels usable: suffix nodes of level l line up with the full tree's when 2^l divides the prefix length
    int cl = std::min(sfx.cached_levels, depth);
    while (cl > 0 && np % ((size_t) 1 << cl) != 0) {
        --cl;
    }
    levels.clear();
    std::vector<digest> cur = std::move(prefix);
    for (int l = 0; l <= cl; ++l) {
        if (l > 0) {
            cur = merkle_up(cur, l - 1); // prefix nodes pair among themselves (np is a multiple of 2^cl)
        }
        std::vector<digest> lvl;
        lvl.reserve(cur.size() + sfx.lv[(size_t) l].size());
        lvl.insert(lvl.end(), cur.begin(), cur.end());
        lvl.insert(lvl.end(), sfx.lv[(size_t) l].begin(), sfx.lv[(size_t) l].end());
        levels.push_back(std::move(lvl));
    }
    for (int l = cl; l < depth; ++l) {
        levels.push_back(merkle_up(levels.back(), l));
    }
}

std::vector<digest> merkle::path(size_t idx) const {
    std::vector<digest> out;
    for (int l = 0; l < depth; ++l) {
        out.push_back(node(l, idx ^ 1));
        idx >>= 1;
    }
    return out;
}

bool merkle_verify(const digest & root, digest acc, size_t idx, const std::vector<digest> & path) {
    for (const auto & sib : path) {
        acc = (idx & 1) == 0 ? node_hash(acc, sib) : node_hash(sib, acc);
        idx >>= 1;
    }
    return idx == 0 && acc == root;
}

// ---------------------------------------------------------------- header, noise

void header::rate_prefix(uint8_t out[RATE]) const {
    memset(out, 0, RATE);
    memcpy(out, sigma.data(), 32);
    memcpy(out + 32, &eta, 8);
    memcpy(out + 40, root.data(), 32);
}

void header::ticket_midstate(uint64_t st[25]) const {
    uint8_t pre[RATE];
    rate_prefix(pre);
    memset(st, 0, 25 * sizeof(uint64_t));
    xor_rate(st, pre);
    keccak_p12(st);
}

// rr[k] = (rr[k] + f prow[k]) mod p for k < len; all values < p <= 251, so x = rr + f prow < 2^16 and with
// mu = floor(2^16 / p) (2^16 - p mu < p) the quotient estimate (x mu) >> 16 is floor(x / p) or one less.
static inline void row_axpy_mod(uint16_t * __restrict rr, const uint16_t * __restrict prow, uint32_t f, int len, uint32_t p, uint32_t mu) {
    int k = 0;
#if defined(__AVX2__)
    const __m256i vf = _mm256_set1_epi16((short) f), vp = _mm256_set1_epi16((short) p), vmu = _mm256_set1_epi16((short) mu);
    for (; k + 16 <= len; k += 16) {
        const __m256i a = _mm256_loadu_si256((const __m256i *) (rr + k));
        const __m256i b = _mm256_loadu_si256((const __m256i *) (prow + k));
        const __m256i x = _mm256_add_epi16(a, _mm256_mullo_epi16(b, vf));
        const __m256i q = _mm256_mulhi_epu16(x, vmu);
        const __m256i v = _mm256_sub_epi16(x, _mm256_mullo_epi16(q, vp));
        _mm256_storeu_si256((__m256i *) (rr + k), _mm256_min_epu16(v, _mm256_sub_epi16(v, vp)));
    }
#elif defined(__ARM_NEON)
    const uint16x8_t vf = vdupq_n_u16((uint16_t) f), vp = vdupq_n_u16((uint16_t) p);
    for (; k + 8 <= len; k += 8) {
        const uint16x8_t x = vmlaq_u16(vld1q_u16(rr + k), vld1q_u16(prow + k), vf);
        const uint32x4_t lo = vmull_n_u16(vget_low_u16(x), (uint16_t) mu), hi = vmull_n_u16(vget_high_u16(x), (uint16_t) mu);
        const uint16x8_t q = vcombine_u16(vshrn_n_u32(lo, 16), vshrn_n_u32(hi, 16));
        const uint16x8_t v = vmlsq_u16(x, q, vp);
        vst1q_u16(rr + k, vminq_u16(v, vsubq_u16(v, vp)));
    }
#endif
    for (; k < len; ++k) {
        const uint32_t x = (uint32_t) rr[k] + f * (uint32_t) prow[k];
        uint32_t v = x - ((x * mu) >> 16) * p;
        v -= v >= p ? p : 0;
        rr[k] = (uint16_t) v;
    }
}

bool is_invertible(const uint8_t * m, int r, uint32_t p) {
    // entries stay in [0, p); x = a + f b < p + (p - 1)^2 < 2^16. With mu = floor(2^16 / p), 2^16 - p mu < p, so
    // floor(x mu / 2^16) is floor(x / p) or one less: one conditional subtract, all in 32-bit lanes (vectorizes).
    const uint32_t mu = (uint32_t) ((1u << 16) / p);
    std::vector<uint16_t> a(m, m + (size_t) r * r);
    for (int col = 0; col < r; ++col) {
        int piv = -1;
        for (int row = col; row < r; ++row) {
            if (a[(size_t) row * r + col] != 0) {
                piv = row;
                break;
            }
        }
        if (piv < 0) {
            return false;
        }
        if (piv != col) {
            for (int k = col; k < r; ++k) {
                std::swap(a[(size_t) piv * r + k], a[(size_t) col * r + k]);
            }
        }
        const uint32_t pv = a[(size_t) col * r + col];
        uint32_t inv = 1;
        for (uint32_t e = p - 2, b = pv; e; e >>= 1, b = b * b % p) {
            if (e & 1) {
                inv = inv * b % p;
            }
        }
        // pivot row copied out so the row updates below do not alias it (lets the compiler vectorize them)
        std::vector<uint16_t> prow_buf(&a[(size_t) col * r], &a[(size_t) col * r] + r);
        const uint16_t * __restrict prow = prow_buf.data();
        for (int row = col + 1; row < r; ++row) {
            uint16_t * __restrict rr = &a[(size_t) row * r];
            const uint32_t e = rr[col];
            if (e == 0) {
                continue;
            }
            const uint32_t f = (p - e) * inv % p;
            row_axpy_mod(rr + col + 1, prow + col + 1, f, r - col - 1, p, mu);
        }
    }
    return true;
}

std::vector<uint8_t> noise_block(const header & h, int t, kind k, int idx, uint32_t p, int r) {
    const bool need_unit = k == ER || k == FL;
    std::vector<uint8_t> blk((size_t) r * r);
    for (uint32_t attempt = 0;; ++attempt) {
        ts x(ds::NOISE);
        x.absorb(h.sigma.data(), 32).absorb_u64(h.eta).absorb(h.root.data(), 32);
        const uint8_t tk[2] = {(uint8_t) t, (uint8_t) k};
        x.absorb(tk, 2).absorb_u32((uint32_t) idx).absorb_u32(attempt);
        field_stream st = x.reader();
        for (auto & v : blk) {
            v = (uint8_t) st.next_mod(p);
        }
        if (!need_unit || is_invertible(blk.data(), r, p)) {
            return blk;
        }
    }
}

#if defined(__AVX2__)
static inline __m256i rotl4(__m256i x, int s) { return _mm256_or_si256(_mm256_slli_epi64(x, s), _mm256_srli_epi64(x, 64 - s)); }

// Keccak-p[1600,12] on four states at once (lane i of every word is state i).
static void keccak_p12_x4(__m256i st[25]) {
    for (int rnd = 0; rnd < 12; ++rnd) {
        __m256i c[5];
        for (int x = 0; x < 5; ++x) {
            c[x] = _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(st[x], st[x + 5]), _mm256_xor_si256(st[x + 10], st[x + 15])), st[x + 20]);
        }
        for (int x = 0; x < 5; ++x) {
            const __m256i d = _mm256_xor_si256(c[(x + 4) % 5], rotl4(c[(x + 1) % 5], 1));
            for (int y = 0; y < 25; y += 5) {
                st[x + y] = _mm256_xor_si256(st[x + y], d);
            }
        }
        __m256i cur = st[1];
        for (int t = 0; t < 24; ++t) {
            const int dst = PI[t];
            const __m256i tmp = st[dst];
            st[dst] = rotl4(cur, RHO[t]);
            cur = tmp;
        }
        for (int y = 0; y < 25; y += 5) {
            const __m256i r0 = st[y], r1 = st[y + 1], r2 = st[y + 2], r3 = st[y + 3], r4 = st[y + 4];
            st[y + 0] = _mm256_xor_si256(r0, _mm256_andnot_si256(r1, r2));
            st[y + 1] = _mm256_xor_si256(r1, _mm256_andnot_si256(r2, r3));
            st[y + 2] = _mm256_xor_si256(r2, _mm256_andnot_si256(r3, r4));
            st[y + 3] = _mm256_xor_si256(r3, _mm256_andnot_si256(r4, r0));
            st[y + 4] = _mm256_xor_si256(r4, _mm256_andnot_si256(r0, r1));
        }
        st[0] = _mm256_xor_si256(st[0], _mm256_set1_epi64x((long long) RC12[rnd]));
    }
}
#endif

// The first attempt of noise_block for up to four indices of one (header, plane, kind): the same absorb and the same
// rejection-sampled byte stream as noise_block, with the four TurboSHAKE256 states permuted together (AVX2), else one
// by one. ok[l] is false when lane l's block needs the GL_r check and fails it; the caller then takes noise_block.
static void noise_blocks_first_attempt(const header & h, int t, kind k, const int * idx, int lanes, uint32_t p, uint8_t * const * out, bool * ok) {
    const int r = R;
    const size_t need = (size_t) r * r;
#if defined(__AVX2__)
    uint64_t w[4][25] = {};
    for (int l = 0; l < 4; ++l) {
        uint8_t blk[RATE] = {};
        size_t o = 0;
        memcpy(blk + o, h.sigma.data(), 32); o += 32;
        memcpy(blk + o, &h.eta, 8); o += 8;
        memcpy(blk + o, h.root.data(), 32); o += 32;
        blk[o++] = (uint8_t) t;
        blk[o++] = (uint8_t) k;
        const uint32_t ix = (uint32_t) idx[l < lanes ? l : 0], att = 0;
        memcpy(blk + o, &ix, 4); o += 4;
        memcpy(blk + o, &att, 4); o += 4;
        blk[o] ^= ds::NOISE;
        blk[RATE - 1] ^= 0x80;
        memcpy(w[l], blk, RATE);
    }
    __m256i st[25];
    for (int q = 0; q < 25; ++q) {
        st[q] = _mm256_set_epi64x((long long) w[3][q], (long long) w[2][q], (long long) w[1][q], (long long) w[0][q]);
    }
    size_t filled[4] = {0, 0, 0, 0};
    for (int l = lanes; l < 4; ++l) filled[l] = need;
    for (;;) {
        bool all = true;
        for (int l = 0; l < 4; ++l) all &= filled[l] == need;
        if (all) break;
        keccak_p12_x4(st);
        alignas(32) uint64_t lw[17][4];
        for (int q = 0; q < 17; ++q) _mm256_store_si256((__m256i *) lw[q], st[q]);
        for (int l = 0; l < 4; ++l) {
            for (int q = 0; q < 17 && filled[l] < need; ++q) {
                uint64_t v = lw[q][l];
                for (int b = 0; b < 8 && filled[l] < need; ++b, v >>= 8) {
                    const uint32_t byte = (uint32_t) (v & 0xff);
                    if (byte < p) out[l][filled[l]++] = (uint8_t) byte;
                }
            }
        }
    }
#else
    for (int l = 0; l < lanes; ++l) {
        ts x(ds::NOISE);
        x.absorb(h.sigma.data(), 32).absorb_u64(h.eta).absorb(h.root.data(), 32);
        const uint8_t tk[2] = {(uint8_t) t, (uint8_t) k};
        x.absorb(tk, 2).absorb_u32((uint32_t) idx[l]).absorb_u32(0);
        field_stream fs = x.reader();
        for (size_t q = 0; q < need; ++q) out[l][q] = (uint8_t) fs.next_mod(p);
    }
#endif
    const bool need_unit = k == ER || k == FL;
    for (int l = 0; l < lanes; ++l) ok[l] = !need_unit || is_invertible(out[l], r, p);
}

noise sample_noise(const header & h, int t, int64_t m, int64_t k, int64_t n, uint32_t p) {
    noise nz;
    nz.el.resize((size_t) m * R);
    nz.er.resize((size_t) R * k);
    nz.fl.resize((size_t) k * R);
    nz.fr.resize((size_t) R * n);
    // E_L block q covers rows q R .. q R + rows_in_tile(m, q); a short last block is the row-major prefix of the full
    // R x R block, so a job of m rows sees exactly the first m rows of the noise of the padded job.
    const int64_t mb = row_tiles(m), kb = k / R, nb = n / R;
    auto place = [&](kind kd, int64_t q, const uint8_t * b) {
        if (kd == EL) {
            memcpy(&nz.el[(size_t) q * R * R], b, (size_t) rows_in_tile(m, q) * R);
        } else if (kd == ER) {
            for (int row = 0; row < R; ++row) memcpy(&nz.er[(size_t) row * k + q * R], &b[(size_t) row * R], R);
        } else if (kd == FL) {
            memcpy(&nz.fl[(size_t) q * R * R], b, (size_t) R * R);
        } else {
            for (int row = 0; row < R; ++row) memcpy(&nz.fr[(size_t) row * n + q * R], &b[(size_t) row * R], R);
        }
    };
    // tasks: groups of up to four consecutive block indices of one kind
    struct grp { kind kd; int64_t first; int lanes; };
    std::vector<grp> groups;
    const std::pair<kind, int64_t> kinds[4] = {{EL, mb}, {ER, kb}, {FL, kb}, {FR, nb}};
    for (const auto & kc : kinds) {
        for (int64_t q = 0; q < kc.second; q += 4) groups.push_back({kc.first, q, (int) std::min<int64_t>(4, kc.second - q)});
    }
    parallel_for((int64_t) groups.size(), [&](int64_t gi) {
        const grp & g = groups[(size_t) gi];
        std::vector<uint8_t> bufs((size_t) 4 * R * R);
        uint8_t * outs[4] = {&bufs[0], &bufs[(size_t) R * R], &bufs[(size_t) 2 * R * R], &bufs[(size_t) 3 * R * R]};
        int idx[4];
        bool ok[4];
        for (int l = 0; l < 4; ++l) idx[l] = (int) (g.first + l);
        noise_blocks_first_attempt(h, t, g.kd, idx, g.lanes, p, outs, ok);
        for (int l = 0; l < g.lanes; ++l) {
            if (ok[l]) {
                place(g.kd, g.first + l, outs[l]);
            } else {
                place(g.kd, g.first + l, noise_block(h, t, g.kd, idx[l], p).data());
            }
        }
    });
    return nz;
}

// ---------------------------------------------------------------- PTQ1_0 weights

namespace {
struct trit_lut {
    int8_t t[256][5];
    trit_lut() {
        static const uint8_t pow3[5] = {1, 3, 9, 27, 81};
        for (int b = 0; b < 256; ++b) {
            for (int n = 0; n < 5; ++n) {
                const uint8_t q = (uint8_t) (b * pow3[n]);
                t[b][n] = (int8_t) ((((uint16_t) q * 3) >> 8) - 1);
            }
        }
    }
};
const trit_lut g_trits;
}

// element order follows dequantize_row_ptq1_0: 16 bytes x 5 trits, 8 bytes x 5 trits, 2 bytes x 4 trits
void ptq1_0_decode_trits(const uint8_t * blk, int8_t out[R]) {
    for (int n = 0; n < 5; ++n) {
        for (int m = 0; m < 16; ++m) {
            out[n * 16 + m] = g_trits.t[blk[m]][n];
        }
    }
    for (int n = 0; n < 5; ++n) {
        for (int m = 0; m < 8; ++m) {
            out[80 + n * 8 + m] = g_trits.t[blk[16 + m]][n];
        }
    }
    for (int n = 0; n < 4; ++n) {
        out[120 + n * 2 + 0] = g_trits.t[blk[24]][n];
        out[120 + n * 2 + 1] = g_trits.t[blk[25]][n];
    }
}

float ptq1_0_scale(const uint8_t * blk) {
    ggml_fp16_t d;
    memcpy(&d, blk + 26, 2);
    return ggml_fp16_to_fp32(d);
}

void tern_weight::decode_block(int64_t row, int64_t blk, int8_t out[R]) const {
    ptq1_0_decode_trits(blocks + (size_t) (row * (k / R) + blk) * PTQ1_BLOCK_BYTES, out);
    const int8_t s = qs(row, blk);
    if (s != 1) {
        for (int e = 0; e < R; ++e) {
            out[e] = (int8_t) (out[e] * s);
        }
    }
}

void tern_weight_set_scales(tern_weight & w, int L) {
    const int64_t nb = w.k / R;
    w.q.assign((size_t) w.n * nb, 0);
    w.row_scale.assign((size_t) w.n, 0.0f);
    parallel_for(w.n, [&](int64_t row) {
        float dmax = 0.0f;
        for (int64_t b = 0; b < nb; ++b) {
            dmax = std::max(dmax, std::fabs(ptq1_0_scale(w.blocks + (size_t) (row * nb + b) * PTQ1_BLOCK_BYTES)));
        }
        if (dmax == 0.0f) {
            dmax = 1.0f;
        }
        for (int64_t b = 0; b < nb; ++b) {
            const float d = ptq1_0_scale(w.blocks + (size_t) (row * nb + b) * PTQ1_BLOCK_BYTES);
            w.q[row * nb + b] = (int8_t) std::lround(std::clamp(d / dmax * L, -(float) L, (float) L));
        }
        w.row_scale[row] = dmax / L;
    });
}

cipher_params choose_params(int64_t k, int L, int x_max, int e_max) {
    const double noise = (double) e_max * k * L;
    uint64_t delta = 1;
    while ((double) delta <= 2.0 * noise) {
        delta <<= 1;
    }
    const double need = 2.0 * ((double) delta * k * x_max * L + noise);
    uint64_t q = 1;
    for (int n = 1; n <= 9; ++n) {
        q *= PRIMES[n - 1];
        if ((double) q > need) {
            return {n, q, delta};
        }
    }
    GGML_ABORT("dark-pouw: no plane count covers K=%lld L=%d", (long long) k, L);
}

// ---------------------------------------------------------------- tickets, commitment

void mine_stats::merge(const mine_stats & o) {
    subtiles += o.subtiles;
    winners += o.winners;
    if (o.best < best) {
        best = o.best;
        bi = o.bi; bl = o.bl; bj = o.bj; su = o.su; sv = o.sv;
    }
}

static inline void pack_tail(int t, int i, int l, int j, int su, int sv, const uint8_t sub[256], uint8_t out[TAIL_LEN]) {
    const uint16_t v[4] = {(uint16_t) t, (uint16_t) i, (uint16_t) l, (uint16_t) j};
    memcpy(out, v, 8);
    out[8] = (uint8_t) su;
    out[9] = (uint8_t) sv;
    memcpy(out + 10, sub, 256);
}

// TurboSHAKE256(TICKET; prefix || tail) from the prefix midstate: 2 permutations
static inline uint64_t ticket_from_mid(const uint64_t mid[25], const uint8_t tail[TAIL_LEN]) {
    uint64_t st[25];
    memcpy(st, mid, sizeof(st));
    xor_rate(st, tail);
    keccak_p12(st);
    uint8_t last[RATE] = {};
    memcpy(last, tail + RATE, TAIL_LEN - RATE);
    last[TAIL_LEN - RATE] ^= ds::TICKET;
    last[RATE - 1] ^= 0x80;
    xor_rate(st, last);
    keccak_p12(st);
    return st[0];
}

uint64_t single_ticket(const header & h, int t, int i, int l, int j, int su, int sv, const uint8_t sub[256]) {
    uint64_t mid[25];
    h.ticket_midstate(mid);
    uint8_t tail[TAIL_LEN];
    pack_tail(t, i, l, j, su, sv, sub, tail);
    return ticket_from_mid(mid, tail);
}

digest strip_leaf_hash(uint8_t which, int t, int b0, int b1, int sub, const uint8_t * data, size_t len) {
    ts h(ds::LEAF);
    const uint8_t pre[3] = {which, (uint8_t) t, (uint8_t) sub};
    h.absorb(pre, 3).absorb_u32((uint32_t) b0).absorb_u32((uint32_t) b1).absorb(data, len);
    return h.digest_out();
}

void extract_a_strip(const uint8_t * plane, int64_t cols, int bi, int bl, int su, uint8_t * out) {
    const int64_t r0 = (int64_t) bi * R + su * SUB;
    for (int row = 0; row < SUB; ++row) {
        memcpy(out + row * R, plane + (r0 + row) * cols + (int64_t) bl * R, R);
    }
}

void extract_w_strip(const tern_weight & w, uint32_t p, int bl, int bj, int sv, uint8_t * out) {
    int8_t vals[R];
    for (int v = 0; v < SUB; ++v) {
        w.decode_block((int64_t) bj * R + sv * SUB + v, bl, vals);
        for (int kk = 0; kk < R; ++kk) {
            out[kk * SUB + v] = mod_p(vals[kk], p);
        }
    }
}

std::vector<digest> act_leaves(const std::vector<std::vector<uint8_t>> & a, int64_t m, int64_t k) {
    const int64_t kt = k / R;
    const int64_t per = (m / SUB) * kt;
    std::vector<digest> out(a.size() * per);
    parallel_for((int64_t) out.size(), [&](int64_t q) {
        const int64_t t = q / per, idx = q % per;
        // strips in (bi, bl, su) order; the last row tile may hold fewer than R / SUB strips
        const int64_t bi = idx / ((R / SUB) * kt), rest = idx % ((R / SUB) * kt);
        const int64_t subs = strips_in_tile(m, bi);
        const int64_t bl = rest / subs, su = rest % subs;
        uint8_t strip[SUB * R];
        extract_a_strip(a[t].data(), k, (int) bi, (int) bl, (int) su, strip);
        out[q] = strip_leaf_hash('A', (int) t, (int) bi, (int) bl, (int) su, strip, sizeof(strip));
    });
    return out;
}

std::vector<digest> weight_leaves(const tern_weight & w, int n_planes, int) {
    const int64_t subs = R / SUB, nt = w.n / R;
    const int64_t per = (w.k / R) * (w.n / SUB);
    std::vector<digest> out(n_planes * per);
    // one task per (bl, weight sub-strip): decode once, hash every plane
    parallel_for(per, [&](int64_t idx) {
        const int64_t tile = idx / subs, sv = idx % subs;
        const int64_t bl = tile / nt, bj = tile % nt;
        int8_t vals[SUB][R];
        for (int v = 0; v < SUB; ++v) {
            w.decode_block(bj * R + sv * SUB + v, bl, vals[v]);
        }
        uint8_t strip[R * SUB];
        for (int t = 0; t < n_planes; ++t) {
            const uint32_t p = PRIMES[t];
            for (int kk = 0; kk < R; ++kk) {
                for (int v = 0; v < SUB; ++v) {
                    strip[kk * SUB + v] = mod_p(vals[v][kk], p);
                }
            }
            out[t * per + idx] = strip_leaf_hash('B', t, (int) bl, (int) bj, (int) sv, strip, sizeof(strip));
        }
    });
    return out;
}

size_t job::leaf_idx_a(int t, int bi, int bl, int su) const {
    return act_leaf_index(m, k, t, bi, bl, su);
}

size_t act_leaf_index(int64_t m, int64_t k, int t, int bi, int bl, int su) {
    const int64_t kt = k / R;
    return (size_t) (t * (m / SUB) * kt + (int64_t) bi * (R / SUB) * kt + (int64_t) bl * strips_in_tile(m, bi) + su);
}

size_t job::leaf_idx_b(int t, int bl, int bj, int sv) const {
    const int64_t subs = R / SUB;
    return (size_t) (n_planes * (m / SUB) * (k / R) + t * (k / R) * (n / SUB) + ((int64_t) bl * (n / R) + bj) * subs + sv);
}

void job::commit_cached(const merkle_suffix & w_tree) {
    GGML_ASSERT(m > 0 && m % SUB == 0 && k % R == 0 && n % R == 0);
    tree.build_split(act_leaves(a, m, k), w_tree);
}

void job::commit(const std::vector<digest> * w_leaves) {
    GGML_ASSERT(m > 0 && m % SUB == 0 && k % R == 0 && n % R == 0);
    std::vector<digest> leaves = act_leaves(a, m, k);
    if (w_leaves && !w_leaves->empty()) {
        leaves.insert(leaves.end(), w_leaves->begin(), w_leaves->end());
    } else {
        auto wl = weight_leaves(*w, n_planes);
        leaves.insert(leaves.end(), wl.begin(), wl.end());
    }
    tree.build(std::move(leaves));
}

// ---------------------------------------------------------------- int8 products

uint8_t mod_p(int64_t v, uint32_t p) {
    int64_t r = v % (int64_t) p;
    return (uint8_t) (r < 0 ? r + p : r);
}

void center_bytes(const uint8_t * in, int8_t * out, size_t n, uint32_t p) {
    const uint32_t half = p / 2;
    for (size_t i = 0; i < n; ++i) {
        out[i] = (int8_t) (in[i] > half ? (int) in[i] - (int) p : (int) in[i]);
    }
}

// 4x4 output block, depth multiple of 16
static inline void dot4x4(const int8_t * X, int64_t ldx, const int8_t * Yt, int64_t ldy, int64_t depth, int32_t out[4][4]) {
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc[4][4];
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            acc[a][b] = vdupq_n_s32(0);
        }
    }
    for (int64_t kk = 0; kk < depth; kk += 16) {
        const int8x16_t x0 = vld1q_s8(X + 0 * ldx + kk), x1 = vld1q_s8(X + 1 * ldx + kk);
        const int8x16_t x2 = vld1q_s8(X + 2 * ldx + kk), x3 = vld1q_s8(X + 3 * ldx + kk);
        const int8x16_t y0 = vld1q_s8(Yt + 0 * ldy + kk), y1 = vld1q_s8(Yt + 1 * ldy + kk);
        const int8x16_t y2 = vld1q_s8(Yt + 2 * ldy + kk), y3 = vld1q_s8(Yt + 3 * ldy + kk);
        acc[0][0] = vdotq_s32(acc[0][0], x0, y0); acc[0][1] = vdotq_s32(acc[0][1], x0, y1);
        acc[0][2] = vdotq_s32(acc[0][2], x0, y2); acc[0][3] = vdotq_s32(acc[0][3], x0, y3);
        acc[1][0] = vdotq_s32(acc[1][0], x1, y0); acc[1][1] = vdotq_s32(acc[1][1], x1, y1);
        acc[1][2] = vdotq_s32(acc[1][2], x1, y2); acc[1][3] = vdotq_s32(acc[1][3], x1, y3);
        acc[2][0] = vdotq_s32(acc[2][0], x2, y0); acc[2][1] = vdotq_s32(acc[2][1], x2, y1);
        acc[2][2] = vdotq_s32(acc[2][2], x2, y2); acc[2][3] = vdotq_s32(acc[2][3], x2, y3);
        acc[3][0] = vdotq_s32(acc[3][0], x3, y0); acc[3][1] = vdotq_s32(acc[3][1], x3, y1);
        acc[3][2] = vdotq_s32(acc[3][2], x3, y2); acc[3][3] = vdotq_s32(acc[3][3], x3, y3);
    }
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            out[a][b] = vaddvq_s32(acc[a][b]);
        }
    }
#elif defined(__AVX2__)
    __m256i acc[4][4];
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            acc[a][b] = _mm256_setzero_si256();
        }
    }
    for (int64_t kk = 0; kk < depth; kk += 16) {
        __m256i xs[4], ys[4];
        for (int a = 0; a < 4; ++a) {
            xs[a] = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) (X + a * ldx + kk)));
            ys[a] = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) (Yt + a * ldy + kk)));
        }
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) {
                acc[a][b] = _mm256_add_epi32(acc[a][b], _mm256_madd_epi16(xs[a], ys[b]));
            }
        }
    }
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc[a][b]), _mm256_extracti128_si256(acc[a][b], 1));
            const __m128i s2 = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
            out[a][b] = _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0xb1)));
        }
    }
#else
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            const int8_t * xa = X + a * ldx;
            const int8_t * yb = Yt + b * ldy;
            int32_t s = 0;
            for (int64_t kk = 0; kk < depth; ++kk) {
                s += (int32_t) xa[kk] * yb[kk];
            }
            out[a][b] = s;
        }
    }
#endif
}

// 1 x 4 output block, depth multiple of 16 (the rows % 4 remainder of gemm_i8_tn, e.g. a T = 1 decode row)
static inline void dot1x4(const int8_t * X, const int8_t * Yt, int64_t ldy, int64_t depth, int32_t out[4]) {
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)};
    for (int64_t kk = 0; kk < depth; kk += 16) {
        const int8x16_t x0 = vld1q_s8(X + kk);
        for (int b = 0; b < 4; ++b) {
            acc[b] = vdotq_s32(acc[b], x0, vld1q_s8(Yt + b * ldy + kk));
        }
    }
    for (int b = 0; b < 4; ++b) {
        out[b] = vaddvq_s32(acc[b]);
    }
#elif defined(__AVX2__)
    __m256i acc[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
    for (int64_t kk = 0; kk < depth; kk += 16) {
        const __m256i x0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) (X + kk)));
        for (int b = 0; b < 4; ++b) {
            acc[b] = _mm256_add_epi32(acc[b], _mm256_madd_epi16(x0, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) (Yt + b * ldy + kk)))));
        }
    }
    for (int b = 0; b < 4; ++b) {
        const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc[b]), _mm256_extracti128_si256(acc[b], 1));
        const __m128i s2 = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
        out[b] = _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0xb1)));
    }
#else
    for (int b = 0; b < 4; ++b) {
        const int8_t * yb = Yt + b * ldy;
        int32_t s = 0;
        for (int64_t kk = 0; kk < depth; ++kk) {
            s += (int32_t) X[kk] * yb[kk];
        }
        out[b] = s;
    }
#endif
}

void gemm_i8_tn(const int8_t * X, int64_t ldx, const int8_t * Yt, int64_t ldy, int64_t rows, int64_t cols, int64_t depth, int32_t * out, int64_t ldo) {
    GGML_ASSERT(cols % 4 == 0 && depth % 16 == 0);
    int32_t blk[4][4];
    const int64_t rows4 = rows / 4 * 4;
    for (int64_t u = 0; u < rows4; u += 4) {
        for (int64_t v = 0; v < cols; v += 4) {
            dot4x4(X + u * ldx, ldx, Yt + v * ldy, ldy, depth, blk);
            for (int a = 0; a < 4; ++a) {
                memcpy(out + (u + a) * ldo + v, blk[a], 16);
            }
        }
    }
    const int64_t rem = rows - rows4;
    if (rem == 1) {
        for (int64_t v = 0; v < cols; v += 4) {
            dot1x4(X + rows4 * ldx, Yt + v * ldy, ldy, depth, out + rows4 * ldo + v);
        }
    } else if (rem > 1) {
        // 2 or 3 remainder rows: one zero-padded 4-row pass, so Yt is read once for them, not once per row
        std::vector<int8_t> xp((size_t) 4 * depth, 0);
        for (int64_t a = 0; a < rem; ++a) memcpy(&xp[(size_t) a * depth], X + (rows4 + a) * ldx, (size_t) depth);
        for (int64_t v = 0; v < cols; v += 4) {
            dot4x4(xp.data(), depth, Yt + v * ldy, ldy, depth, blk);
            for (int64_t a = 0; a < rem; ++a) memcpy(out + (rows4 + a) * ldo + v, blk[a], 16);
        }
    }
}

// rows x cols mod-p product, parallel over 64-row bands
static void gemm_modp(const int8_t * X, int64_t ldx, const int8_t * Yt, int64_t ldy, int64_t rows, int64_t cols, int64_t depth,
                      uint32_t p, const std::function<void(int64_t row, int64_t col, int32_t v)> & sink) {
    const int64_t band = 64;
    const int64_t nbands = (rows + band - 1) / band;
    const int64_t cband = 128;
    const int64_t ncb = (cols + cband - 1) / cband;
    parallel_for(nbands * ncb, [&](int64_t q) {
        const int64_t b = q / ncb, cb = q % ncb;
        const int64_t r0 = b * band, r1 = std::min(rows, r0 + band);
        const int64_t c0 = cb * cband, c1 = std::min(cols, c0 + cband);
        std::vector<int32_t> tmp((size_t) (r1 - r0) * (c1 - c0));
        gemm_i8_tn(X + r0 * ldx, ldx, Yt + c0 * ldy, ldy, r1 - r0, c1 - c0, depth, tmp.data(), c1 - c0);
        for (int64_t r = r0; r < r1; ++r) {
            for (int64_t c = c0; c < c1; ++c) {
                sink(r, c, tmp[(size_t) (r - r0) * (c1 - c0) + (c - c0)]);
            }
        }
    });
    (void) p;
}

static std::vector<int8_t> transpose_centered(const uint8_t * in, int64_t rows, int64_t cols, uint32_t p) {
    std::vector<int8_t> out((size_t) rows * cols);
    const uint32_t half = p / 2;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            const uint8_t v = in[r * cols + c];
            out[(size_t) c * rows + r] = (int8_t) (v > half ? (int) v - (int) p : (int) v);
        }
    }
    return out;
}

static std::vector<int8_t> centered(const std::vector<uint8_t> & in, uint32_t p) {
    std::vector<int8_t> out(in.size());
    center_bytes(in.data(), out.data(), in.size(), p);
    return out;
}

// ---------------------------------------------------------------- plane solve

plane_prep prepare_plane(const job & jb, const header & h, int t) {
    const uint32_t p = PRIMES[t];
    const int64_t m = jb.m, k = jb.k, n = jb.n;
    plane_prep pp;
    const double t0 = now_ms();
    pp.nz = sample_noise(h, t, m, k, n, p);
    pp.noise_ms = now_ms() - t0;

    // Per K-slab l, in one parallel pass: A'_l = A_l + E_L E_{R,l} and P_l = A'_l F_{L,l} (both m x R, mod p)
    pp.a1.resize((size_t) m * k);
    pp.pl.resize((size_t) m * k);
    const int64_t kt = k / R;
    auto el = centered(pp.nz.el, p); // m x R
    const auto & a = jb.a[t];
    parallel_for(kt, [&](int64_t l) {
        std::vector<int8_t> ert((size_t) R * R), flt((size_t) R * R), a1c((size_t) m * R);
        // E_{R,l}^T and F_{L,l}^T (R x R, centered), as gemm_i8_tn's transposed right operand
        for (int row = 0; row < R; ++row) {
            for (int c = 0; c < R; ++c) {
                const uint8_t er = pp.nz.er[(size_t) row * k + l * R + c];
                const uint8_t fl = pp.nz.fl[(size_t) l * R * R + (size_t) row * R + c];
                ert[(size_t) c * R + row] = (int8_t) (er > p / 2 ? (int) er - (int) p : (int) er);
                flt[(size_t) c * R + row] = (int8_t) (fl > p / 2 ? (int) fl - (int) p : (int) fl);
            }
        }
        std::vector<int32_t> tmp((size_t) m * R);
        gemm_i8_tn(el.data(), R, ert.data(), R, m, R, R, tmp.data(), R);
        for (int64_t r = 0; r < m; ++r) {
            for (int c = 0; c < R; ++c) {
                const size_t o = (size_t) r * k + l * R + c;
                const uint8_t v = mod_p((int64_t) a[o] + tmp[(size_t) r * R + c], p);
                pp.a1[o] = v;
                a1c[(size_t) r * R + c] = (int8_t) (v > p / 2 ? (int) v - (int) p : (int) v);
            }
        }
        gemm_i8_tn(a1c.data(), R, flt.data(), R, m, R, R, tmp.data(), R);
        for (int64_t r = 0; r < m; ++r) {
            for (int c = 0; c < R; ++c) pp.pl[(size_t) r * k + l * R + c] = mod_p(tmp[(size_t) r * R + c], p);
        }
    });
    return pp;
}

// Few active rows: C = C' - (A' F_L) F_R - (A' - A) W with A' F_L = sum_l P_l, i.e. n_out (R N + K N) MACs instead of the
// R K N of E_R B' in the general path. Both paths compute A W mod p exactly.
static void denoise_plane_rows(const job & jb, int t, const plane_prep & pp, const std::vector<uint8_t> & c_prime, int64_t n_out, std::vector<uint8_t> & c) {
    const uint32_t p = PRIMES[t];
    const int64_t k = jb.k, n = jb.n, kt = k / R;
    const int64_t n_out4 = (n_out + 3) / 4 * 4;
    // U = [sum_l P_l | A' - A] (n_out4 x (R + K)), V^T = [F_R^T | W] (N x (R + K))
    const int64_t du = R + k;
    std::vector<int8_t> u((size_t) n_out4 * du, 0);
    for (int64_t r = 0; r < n_out; ++r) {
        for (int cc = 0; cc < R; ++cc) {
            uint32_t s = 0;
            for (int64_t l = 0; l < kt; ++l) s += pp.pl[(size_t) r * k + l * R + cc];
            const uint8_t v = (uint8_t) (s % p);
            u[(size_t) r * du + cc] = (int8_t) (v > p / 2 ? (int) v - (int) p : (int) v);
        }
        for (int64_t q = 0; q < k; ++q) {
            const uint8_t v = mod_p((int64_t) pp.a1[(size_t) r * k + q] - jb.a[t][(size_t) r * k + q], p);
            u[(size_t) r * du + R + q] = (int8_t) (v > p / 2 ? (int) v - (int) p : (int) v);
        }
    }
    auto frt = transpose_centered(pp.nz.fr.data(), R, n, p); // N x R
    c.assign((size_t) n_out * n, 0);
    parallel_for(n / R, [&](int64_t j) {
        std::vector<int8_t> vt((size_t) R * du);
        for (int v = 0; v < R; ++v) {
            int8_t * row = &vt[(size_t) v * du];
            memcpy(row, &frt[(size_t) (j * R + v) * R], R);
            if (jb.w_i8) {
                memcpy(row + R, jb.w_i8 + (size_t) (j * R + v) * k, (size_t) k);
            } else {
                for (int64_t l = 0; l < kt; ++l) jb.w->decode_block(j * R + v, l, row + R + l * R);
            }
        }
        std::vector<int32_t> acc((size_t) n_out * R);
        gemm_i8_tn(u.data(), du, vt.data(), du, n_out, R, du, acc.data(), R);
        for (int64_t r = 0; r < n_out; ++r) {
            for (int v = 0; v < R; ++v) {
                const size_t o = (size_t) r * n + j * R + v;
                c[o] = mod_p((int64_t) c_prime[o] - acc[(size_t) r * R + v], p);
            }
        }
    });
}

void denoise_d_rows(const job & jb, const plane_prep & pp, int t, int64_t n_out, uint8_t * d) {
    const uint32_t p = PRIMES[t];
    const int64_t k = jb.k;
    for (int64_t q = 0; q < n_out * k; ++q) d[q] = mod_p((int64_t) pp.a1[(size_t) q] - jb.a[t][(size_t) q], p);
}

void denoise_planes_rows(const job & jb, const std::vector<plane_prep> & pps, const std::vector<std::vector<uint8_t>> & c_primes, int64_t n_out,
                         std::vector<std::vector<uint8_t>> & c, const std::vector<std::vector<uint8_t>> * dw_modp) {
    GGML_ASSERT(dw_modp != nullptr || jb.w_i8 != nullptr);
    const int np = (int) pps.size();
    const int64_t k = jb.k, n = jb.n, kt = k / R, rows = (int64_t) np * n_out;
    // D = A' - A of every plane, stacked: row t n_out + r is plane t, row r (centered mod p_t)
    std::vector<int8_t> d(dw_modp ? 0 : (size_t) rows * k);
    // S_t = sum_l P_l of every plane (n_out x R, centered)
    std::vector<int8_t> sp((size_t) rows * R);
    for (int t = 0; t < np; ++t) {
        const uint32_t p = PRIMES[t];
        const plane_prep & pp = pps[(size_t) t];
        for (int64_t r = 0; r < n_out; ++r) {
            if (!dw_modp) {
                int8_t * dr = &d[(size_t) (t * n_out + r) * k];
                for (int64_t q = 0; q < k; ++q) {
                    const uint8_t v = mod_p((int64_t) pp.a1[(size_t) r * k + q] - jb.a[t][(size_t) r * k + q], p);
                    dr[q] = (int8_t) (v > p / 2 ? (int) v - (int) p : (int) v);
                }
            }
            for (int cc = 0; cc < R; ++cc) {
                uint32_t acc = 0;
                for (int64_t l = 0; l < kt; ++l) acc += pp.pl[(size_t) r * k + l * R + cc];
                const uint8_t v = (uint8_t) (acc % p);
                sp[(size_t) (t * n_out + r) * R + cc] = (int8_t) (v > p / 2 ? (int) v - (int) p : (int) v);
            }
        }
    }
    std::vector<std::vector<int8_t>> frt((size_t) np);
    for (int t = 0; t < np; ++t) frt[(size_t) t] = transpose_centered(pps[(size_t) t].nz.fr.data(), R, n, PRIMES[t]); // N x R
    c.assign((size_t) np, std::vector<uint8_t>((size_t) n_out * n, 0));
    parallel_for(n / R, [&](int64_t j) {
        std::vector<int32_t> dw((size_t) rows * R), pf((size_t) n_out * R);
        if (!dw_modp) {
            gemm_i8_tn(d.data(), k, jb.w_i8 + (size_t) j * R * k, k, rows, R, k, dw.data(), R); // one pass over W for all planes
        }
        for (int t = 0; t < np; ++t) {
            const uint32_t p = PRIMES[t];
            gemm_i8_tn(&sp[(size_t) t * n_out * R], R, &frt[(size_t) t][(size_t) j * R * R], R, n_out, R, R, pf.data(), R);
            for (int64_t r = 0; r < n_out; ++r) {
                for (int v = 0; v < R; ++v) {
                    const size_t o = (size_t) r * n + j * R + v;
                    const int64_t dwv = dw_modp ? (int64_t) (*dw_modp)[(size_t) t][o] : (int64_t) dw[(size_t) (t * n_out + r) * R + v];
                    const int64_t corr = dwv + pf[(size_t) r * R + v];
                    c[(size_t) t][o] = mod_p((int64_t) c_primes[(size_t) t][o] - corr, p);
                }
            }
        }
    });
}

void denoise_plane(const job & jb, int t, const plane_prep & pp, const std::vector<uint8_t> & c_prime, int64_t n_out, std::vector<uint8_t> & c, denoise_path path) {
    if (path == denoise_path::rows || (path == denoise_path::automatic && (n_out + 3) / 4 * 4 < R)) {
        denoise_plane_rows(jb, t, pp, c_prime, n_out, c);
        return;
    }
    const uint32_t p = PRIMES[t];
    const int64_t k = jb.k, n = jb.n, kt = k / R;
    const auto & nz = pp.nz;

    auto flt = transpose_centered(nz.fl.data(), k, R, p); // R x K
    auto erc = centered(nz.er, p);                         // R x K

    // U = [A F_L | E_L] for the active rows
    const int64_t n_out4 = (n_out + 3) / 4 * 4;
    std::vector<int8_t> u((size_t) n_out4 * 2 * R, 0);
    {
        std::vector<int8_t> ac((size_t) n_out4 * k, 0);
        center_bytes(jb.a[t].data(), ac.data(), (size_t) n_out * k, p);
        std::vector<uint8_t> afl((size_t) n_out4 * R);
        gemm_modp(ac.data(), k, flt.data(), k, n_out4, R, k, p, [&](int64_t r, int64_t cc, int32_t v) { afl[(size_t) r * R + cc] = mod_p(v, p); });
        for (int64_t r = 0; r < n_out; ++r) {
            center_bytes(&afl[(size_t) r * R], &u[(size_t) r * 2 * R], R, p);
            center_bytes(&nz.el[(size_t) r * R], &u[(size_t) r * 2 * R + R], R, p);
        }
    }
    // G = E_R F_L (R x R), E_R B' = E_R B + G F_R (R x N)
    std::vector<uint8_t> g((size_t) R * R);
    gemm_modp(erc.data(), k, flt.data(), k, R, R, k, p, [&](int64_t r, int64_t cc, int32_t v) { g[(size_t) r * R + cc] = mod_p(v, p); });
    auto gc = centered(g, p);
    auto frt = transpose_centered(nz.fr.data(), R, n, p); // N x R
    std::vector<uint8_t> erb((size_t) R * n);
    parallel_for(n / R, [&](int64_t j) {
        std::vector<int8_t> wrows;
        const int8_t * wj = nullptr;
        if (jb.w_i8) {
            wj = jb.w_i8 + (size_t) j * R * k;
        } else {
            wrows.resize((size_t) R * k);
            for (int v = 0; v < R; ++v) {
                for (int64_t l = 0; l < kt; ++l) {
                    jb.w->decode_block(j * R + v, l, &wrows[(size_t) v * k + l * R]);
                }
            }
            wj = wrows.data();
        }
        std::vector<int32_t> t1((size_t) R * R), t2((size_t) R * R);
        gemm_i8_tn(erc.data(), k, wj, k, R, R, k, t1.data(), R);
        gemm_i8_tn(gc.data(), R, &frt[(size_t) j * R * R], R, R, R, R, t2.data(), R);
        for (int r = 0; r < R; ++r) {
            for (int cc = 0; cc < R; ++cc) {
                erb[(size_t) r * n + j * R + cc] = mod_p((int64_t) t1[r * R + cc] + t2[r * R + cc], p);
            }
        }
    });
    // V^T = [F_R ; E_R B']^T  (N x 2R)
    std::vector<int8_t> vt((size_t) n * 2 * R);
    {
        auto erbt = transpose_centered(erb.data(), R, n, p);
        for (int64_t col = 0; col < n; ++col) {
            memcpy(&vt[(size_t) col * 2 * R], &frt[(size_t) col * R], R);
            memcpy(&vt[(size_t) col * 2 * R + R], &erbt[(size_t) col * R], R);
        }
    }
    c.assign((size_t) n_out * n, 0);
    gemm_modp(u.data(), 2 * R, vt.data(), 2 * R, n_out4, n, 2 * R, p, [&](int64_t r, int64_t cc, int32_t v) {
        if (r < n_out) {
            c[(size_t) r * n + cc] = mod_p((int64_t) c_prime[(size_t) r * n + cc] - v, p);
        }
    });
}

// Hash the sub-tiles of rows su SUB .. (su + 1) SUB for su < n_su (n_su = R / SUB except in a short last row tile).
static inline void hash_tile(const uint64_t mid[25], int t, int i, int l, int j, const uint8_t * tile, int n_su, uint64_t target, mine_stats & st) {
    uint8_t tail[TAIL_LEN];
    uint8_t sub[256];
    for (int su = 0; su < n_su; ++su) {
        for (int sv = 0; sv < R / SUB; ++sv) {
            for (int row = 0; row < SUB; ++row) {
                memcpy(sub + row * SUB, tile + (su * SUB + row) * R + sv * SUB, SUB);
            }
            pack_tail(t, i, l, j, su, sv, sub, tail);
            const uint64_t z = ticket_from_mid(mid, tail);
            st.subtiles++;
            st.winners += z < target;
            if (z < st.best) {
                st.best = z;
                st.bi = (uint16_t) i; st.bl = (uint16_t) l; st.bj = (uint16_t) j;
                st.su = (uint8_t) su; st.sv = (uint8_t) sv;
            }
        }
    }
}

void mine_plane_cpu(const job & jb, const header & h, int t, const plane_prep & pp, uint64_t target, transcript tm, bool do_hash, int64_t n_out,
                    std::vector<uint8_t> & c_prime, mine_stats & st_out, std::vector<mine_stats> * per_tile) {
    const uint32_t p = PRIMES[t];
    const int64_t m = jb.m, k = jb.k, n = jb.n;
    const int64_t mt = row_tiles(m), kt = k / R, nt = n / R;

    // Acat[u][l] = [A'_c(u, slab l) | P_c(u, slab l)]
    std::vector<int8_t> acat((size_t) m * kt * 2 * R);
    parallel_for(m, [&](int64_t u) {
        for (int64_t l = 0; l < kt; ++l) {
            int8_t * dst = &acat[((size_t) u * kt + l) * 2 * R];
            center_bytes(&pp.a1[(size_t) u * k + l * R], dst, R, p);
            center_bytes(&pp.pl[(size_t) u * k + l * R], dst + R, R, p);
        }
    });
    auto frt = transpose_centered(pp.nz.fr.data(), R, n, p); // N x R

    uint64_t mid[25];
    h.ticket_midstate(mid);

    c_prime.assign((size_t) std::max<int64_t>(n_out, 1) * n, 0);
    std::vector<mine_stats> stats((size_t) nt * mt);
    parallel_for(nt * mt, [&](int64_t q) {
        const int64_t j = q / mt, i = q % mt;
        const int rows = (int) rows_in_tile(m, i);
        std::vector<int8_t> bcols((size_t) R * 2 * R);
        std::vector<int32_t> acc((size_t) R * R);
        std::vector<uint32_t> csum((size_t) R * R, 0);
        std::vector<uint8_t> tile((size_t) R * R);
        mine_stats st;
        for (int v = 0; v < R; ++v) {
            memcpy(&bcols[(size_t) v * 2 * R + R], &frt[(size_t) (j * R + v) * R], R);
        }
        for (int64_t l = 0; l < kt; ++l) {
            for (int v = 0; v < R; ++v) {
                if (jb.w_i8) {
                    memcpy(&bcols[(size_t) v * 2 * R], jb.w_i8 + (size_t) (j * R + v) * k + l * R, R);
                } else {
                    jb.w->decode_block(j * R + v, l, &bcols[(size_t) v * 2 * R]);
                }
            }
            gemm_i8_tn(&acat[((size_t) i * R * kt + l) * 2 * R], kt * 2 * R, bcols.data(), 2 * R, rows, R, 2 * R, acc.data(), R);
            if (tm == transcript::product_tile) {
                for (int e = 0; e < rows * R; ++e) {
                    tile[e] = mod_p(acc[e], p);
                    csum[e] += tile[e];
                }
            } else {
                for (int e = 0; e < rows * R; ++e) {
                    csum[e] = (csum[e] + mod_p(acc[e], p)) % p;
                    tile[e] = (uint8_t) csum[e];
                }
            }
            if (do_hash) {
                hash_tile(mid, t, (int) i, (int) l, (int) j, tile.data(), rows / SUB, target, st);
            }
        }
        for (int u = 0; u < rows; ++u) {
            const int64_t row = i * R + u;
            if (row >= n_out) {
                break;
            }
            for (int v = 0; v < R; ++v) {
                c_prime[(size_t) row * n + j * R + v] = (uint8_t) (csum[u * R + v] % p);
            }
        }
        stats[(size_t) (i * nt + j)] = st;
    });
    st_out = mine_stats();
    for (const auto & s : stats) {
        st_out.merge(s);
    }
    if (per_tile) {
        *per_tile = std::move(stats);
    }
}

plane_out solve_plane_cpu(const job & jb, const header & h, int t, uint64_t target, transcript tm, bool do_hash, int64_t n_out) {
    plane_out out;
    double t0 = now_ms();
    plane_prep pp = prepare_plane(jb, h, t);
    out.tm.prep_ms = now_ms() - t0;

    t0 = now_ms();
    std::vector<uint8_t> c_prime;
    mine_plane_cpu(jb, h, t, pp, target, tm, do_hash, n_out, c_prime, out.st);
    out.tm.mine_ms = now_ms() - t0;

    t0 = now_ms();
    denoise_plane(jb, t, pp, c_prime, n_out, out.c);
    out.tm.denoise_ms = now_ms() - t0;
    return out;
}

void cheater_operands(int64_t m, int64_t k, int64_t n, const header & h, int t, std::vector<uint8_t> & hstack, noise & nz) {
    const uint32_t p = PRIMES[t];
    const int64_t mt = row_tiles(m), kt = k / R;
    nz = sample_noise(h, t, m, k, n, p);
    auto erc = centered(nz.er, p);
    hstack.assign((size_t) m * k, 0);
    parallel_for(kt, [&](int64_t l) {
        std::vector<int8_t> erl((size_t) R * R);
        for (int r = 0; r < R; ++r) {
            memcpy(&erl[(size_t) r * R], &erc[(size_t) r * k + l * R], R);
        }
        auto flt = transpose_centered(&nz.fl[(size_t) l * R * R], R, R, p);
        std::vector<int32_t> tmp((size_t) R * R);
        gemm_i8_tn(erl.data(), R, flt.data(), R, R, R, R, tmp.data(), R);
        std::vector<uint8_t> g((size_t) R * R);
        for (int e = 0; e < R * R; ++e) {
            g[e] = mod_p(tmp[e], p);
        }
        auto gt = transpose_centered(g.data(), R, R, p);
        std::vector<int8_t> eli((size_t) R * R);
        for (int64_t i = 0; i < mt; ++i) {
            const int rows = (int) rows_in_tile(m, i);
            center_bytes(&nz.el[(size_t) i * R * R], eli.data(), (size_t) rows * R, p);
            gemm_i8_tn(eli.data(), R, gt.data(), R, rows, R, R, tmp.data(), R);
            for (int u = 0; u < rows; ++u) {
                for (int z = 0; z < R; ++z) {
                    hstack[(size_t) (i * R + u) * k + l * R + z] = mod_p(tmp[u * R + z], p);
                }
            }
        }
    });
}

mine_stats mine_cheater_cpu(int64_t m, int64_t k, int64_t n, const header & h, int t, const std::vector<uint8_t> & hstack, const noise & nz, uint64_t target) {
    const uint32_t p = PRIMES[t];
    const int64_t mt = row_tiles(m), kt = k / R, nt = n / R;
    auto frt = transpose_centered(nz.fr.data(), R, n, p);
    uint64_t mid[25];
    h.ticket_midstate(mid);
    std::vector<mine_stats> stats((size_t) mt * kt);
    parallel_for(mt * kt, [&](int64_t il) {
        const int64_t i = il / kt, l = il % kt;
        const int rows = (int) rows_in_tile(m, i);
        std::vector<int8_t> hil((size_t) R * R);
        for (int u = 0; u < rows; ++u) {
            center_bytes(&hstack[(size_t) (i * R + u) * k + l * R], &hil[(size_t) u * R], R, p);
        }
        std::vector<int32_t> acc((size_t) R * R);
        std::vector<uint8_t> tile((size_t) R * R);
        mine_stats st;
        for (int64_t j = 0; j < nt; ++j) {
            gemm_i8_tn(hil.data(), R, &frt[(size_t) j * R * R], R, rows, R, R, acc.data(), R);
            for (int e = 0; e < rows * R; ++e) {
                tile[e] = mod_p(acc[e], p);
            }
            hash_tile(mid, t, (int) i, (int) l, (int) j, tile.data(), rows / SUB, target, st);
        }
        stats[il] = st;
    });
    mine_stats out;
    for (const auto & s : stats) {
        out.merge(s);
    }
    return out;
}

mine_stats solve_plane_cheater_cpu(int64_t m, int64_t k, int64_t n, const header & h, int t, uint64_t target, double * ms) {
    const double t0 = now_ms();
    std::vector<uint8_t> hs;
    noise nz;
    cheater_operands(m, k, n, h, t, hs, nz);
    mine_stats out = mine_cheater_cpu(m, k, n, h, t, hs, nz, target);
    if (ms) {
        *ms = now_ms() - t0;
    }
    return out;
}

// ---------------------------------------------------------------- tile proof

static std::vector<uint32_t> noise_el_subrows(const header & h, int t, int i, int su, uint32_t p) {
    ts x(ds::NOISE);
    x.absorb(h.sigma.data(), 32).absorb_u64(h.eta).absorb(h.root.data(), 32);
    const uint8_t tk[2] = {(uint8_t) t, (uint8_t) EL};
    x.absorb(tk, 2).absorb_u32((uint32_t) i).absorb_u32(0);
    field_stream st = x.reader();
    for (int q = 0; q < su * SUB * R; ++q) {
        st.next_mod(p);
    }
    std::vector<uint32_t> out(SUB * R);
    for (auto & v : out) {
        v = st.next_mod(p);
    }
    return out;
}

static std::vector<uint32_t> noise_fr_subcols(const header & h, int t, int j, int sv, uint32_t p) {
    ts x(ds::NOISE);
    x.absorb(h.sigma.data(), 32).absorb_u64(h.eta).absorb(h.root.data(), 32);
    const uint8_t tk[2] = {(uint8_t) t, (uint8_t) FR};
    x.absorb(tk, 2).absorb_u32((uint32_t) j).absorb_u32(0);
    field_stream st = x.reader();
    std::vector<uint32_t> out(R * SUB);
    const int c0 = sv * SUB;
    for (int row = 0; row < R; ++row) {
        for (int q = 0; q < c0; ++q) {
            st.next_mod(p);
        }
        for (int v = 0; v < SUB; ++v) {
            out[row * SUB + v] = st.next_mod(p);
        }
        for (int q = c0 + SUB; q < R; ++q) {
            st.next_mod(p);
        }
    }
    return out;
}

static void noised_subtile(const header & h, int t, int i, int l, int j, int su, int sv, uint32_t p, const uint8_t * a_strip, const uint8_t * b_strip, uint8_t m_sub[256]) {
    const auto el = noise_el_subrows(h, t, i, su, p);
    const auto er = noise_block(h, t, ER, l, p);
    const auto fl = noise_block(h, t, FL, l, p);
    const auto fr = noise_fr_subcols(h, t, j, sv, p);
    std::vector<uint64_t> ta(SUB * R), tb(R * SUB);
    for (int u = 0; u < SUB; ++u) {
        for (int kk = 0; kk < R; ++kk) {
            uint64_t acc = a_strip[u * R + kk];
            for (int z = 0; z < R; ++z) {
                acc += (uint64_t) el[u * R + z] * er[z * R + kk];
            }
            ta[u * R + kk] = acc;
        }
    }
    for (int kk = 0; kk < R; ++kk) {
        for (int v = 0; v < SUB; ++v) {
            uint64_t acc = b_strip[kk * SUB + v];
            for (int z = 0; z < R; ++z) {
                acc += (uint64_t) fl[kk * R + z] * fr[z * SUB + v];
            }
            tb[kk * SUB + v] = acc;
        }
    }
    for (int u = 0; u < SUB; ++u) {
        for (int v = 0; v < SUB; ++v) {
            unsigned __int128 s = 0;
            for (int kk = 0; kk < R; ++kk) {
                s += (unsigned __int128) ta[u * R + kk] * tb[kk * SUB + v];
            }
            m_sub[u * SUB + v] = (uint8_t) (s % p);
        }
    }
}

tile_proof prove_tile(const job & jb, const header & h, int t, const mine_stats & st) {
    tile_proof pf;
    pf.t = (uint16_t) t; pf.i = st.bi; pf.l = st.bl; pf.j = st.bj; pf.su = st.su; pf.sv = st.sv;
    pf.a_strip.resize(SUB * R);
    pf.b_strip.resize(R * SUB);
    extract_a_strip(jb.a[t].data(), jb.k, pf.i, pf.l, pf.su, pf.a_strip.data());
    extract_w_strip(*jb.w, PRIMES[t], pf.l, pf.j, pf.sv, pf.b_strip.data());
    noised_subtile(h, t, pf.i, pf.l, pf.j, pf.su, pf.sv, PRIMES[t], pf.a_strip.data(), pf.b_strip.data(), pf.m_sub);
    pf.a_path = jb.tree.path(jb.leaf_idx_a(t, pf.i, pf.l, pf.su));
    pf.b_path = jb.tree.path(jb.leaf_idx_b(t, pf.l, pf.j, pf.sv));
    return pf;
}

bool verify_tile(const header & h, int64_t m, int64_t k, int64_t n, int n_planes, const tile_proof & pf, uint64_t target) {
    if (m <= 0 || m % SUB != 0 || pf.t >= n_planes || pf.i >= row_tiles(m) || pf.l >= k / R || pf.j >= n / R ||
        pf.su >= strips_in_tile(m, pf.i) || pf.sv >= R / SUB) {
        return false;
    }
    if (pf.a_strip.size() != SUB * R || pf.b_strip.size() != R * SUB) {
        return false;
    }
    const uint32_t p = PRIMES[pf.t];
    for (int q = 0; q < 256; ++q) {
        if (pf.m_sub[q] >= p) {
            return false;
        }
    }
    for (uint8_t b : pf.a_strip) {
        if (b >= p) {
            return false;
        }
    }
    for (uint8_t b : pf.b_strip) {
        if (b >= p) {
            return false;
        }
    }
    if (single_ticket(h, pf.t, pf.i, pf.l, pf.j, pf.su, pf.sv, pf.m_sub) >= target) {
        return false;
    }
    const size_t strips_a = (size_t) (m / SUB) * (k / R);
    const size_t strips_b = (size_t) (k / R) * (n / SUB);
    const size_t idx_a = act_leaf_index(m, k, pf.t, pf.i, pf.l, pf.su);
    const size_t idx_b = n_planes * strips_a + pf.t * strips_b + ((size_t) pf.l * (n / R) + pf.j) * (R / SUB) + pf.sv;
    if (!merkle_verify(h.root, strip_leaf_hash('A', pf.t, pf.i, pf.l, pf.su, pf.a_strip.data(), pf.a_strip.size()), idx_a, pf.a_path) ||
        !merkle_verify(h.root, strip_leaf_hash('B', pf.t, pf.l, pf.j, pf.sv, pf.b_strip.data(), pf.b_strip.size()), idx_b, pf.b_path)) {
        return false;
    }
    uint8_t m_sub[256];
    noised_subtile(h, pf.t, pf.i, pf.l, pf.j, pf.su, pf.sv, p, pf.a_strip.data(), pf.b_strip.data(), m_sub);
    return memcmp(m_sub, pf.m_sub, 256) == 0;
}

static size_t weight_leaf_index(int64_t k, int64_t n, int t, int bl, int bj, int sv) {
    return (size_t) t * (size_t) ((k / R) * (n / SUB)) + ((size_t) bl * (n / R) + bj) * (R / SUB) + sv;
}

int rank_mod_p(const uint8_t * m, int r, uint32_t p) {
    std::vector<uint32_t> a((size_t) r * r);
    for (size_t q = 0; q < a.size(); ++q) {
        a[q] = m[q] % p;
    }
    int rank = 0;
    for (int col = 0; col < r && rank < r; ++col) {
        int piv = -1;
        for (int row = rank; row < r; ++row) {
            if (a[(size_t) row * r + col] != 0) {
                piv = row;
                break;
            }
        }
        if (piv < 0) {
            continue;
        }
        for (int k = 0; k < r; ++k) {
            std::swap(a[(size_t) piv * r + k], a[(size_t) rank * r + k]);
        }
        uint32_t inv = 1;
        for (uint32_t e = p - 2, b = a[(size_t) rank * r + col]; e; e >>= 1, b = b * b % p) {
            if (e & 1) {
                inv = inv * b % p;
            }
        }
        for (int row = 0; row < r; ++row) {
            const uint32_t v = a[(size_t) row * r + col];
            if (row == rank || v == 0) {
                continue;
            }
            const uint32_t c = v * inv % p;
            for (int k = col; k < r; ++k) {
                a[(size_t) row * r + k] = (a[(size_t) row * r + k] + (p - c) * a[(size_t) rank * r + k]) % p;
            }
        }
        ++rank;
    }
    return rank;
}

bool block_admissible(const uint8_t * block, int r, uint32_t p) {
    if (r < 16 || r % 4 != 0) {
        return false;
    }
    if (rank_mod_p(block, r, p) < r - RANK_SLACK) {
        return false;
    }
    const int sub = r / 4;
    const int off_min = (3 * sub) / 4;
    std::vector<uint8_t> sbuf((size_t) sub * sub);
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            if (a == b) {
                continue;
            }
            for (int row = 0; row < sub; ++row) {
                memcpy(&sbuf[(size_t) row * sub], &block[(size_t) (a * sub + row) * r + b * sub], (size_t) sub);
            }
            if (rank_mod_p(sbuf.data(), sub, p) < off_min) {
                return false;
            }
        }
    }
    uint8_t kmat[16 * 16];
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            const int row = 4 * a + b;
            for (int c = 0; c < 4; ++c) {
                for (int d = 0; d < 4; ++d) {
                    kmat[row * 16 + (4 * c + d)] = block[(size_t) (a * sub + c) * r + (b * sub + d)];
                }
            }
        }
    }
    return rank_mod_p(kmat, 16, p) >= KRON_MIN_RANK;
}

digest ptq1_block_leaf_hash(int64_t bl, int64_t bj, const uint8_t * blocks, const int8_t * q) {
    ts h(ds::LEAF);
    const uint8_t tag = 'P';
    h.absorb(&tag, 1).absorb_u32((uint32_t) bl).absorb_u32((uint32_t) bj);
    h.absorb(blocks, (size_t) R * PTQ1_BLOCK_BYTES);
    h.absorb(q, (size_t) R);
    return h.digest_out();
}

static void extract_ptq1_block(const tern_weight & w, int64_t bl, int64_t bj, std::vector<uint8_t> & blocks, std::vector<int8_t> & q) {
    const int64_t kt = w.k / R;
    blocks.resize((size_t) R * PTQ1_BLOCK_BYTES);
    q.resize((size_t) R);
    for (int c = 0; c < R; ++c) {
        const int64_t col = bj * R + c;
        const size_t idx = (size_t) (col * kt + bl);
        memcpy(&blocks[(size_t) c * PTQ1_BLOCK_BYTES], w.blocks + idx * PTQ1_BLOCK_BYTES, PTQ1_BLOCK_BYTES);
        q[c] = w.qs(col, bl);
    }
}

registered_ptq1_weight register_weight_ptq1(const tern_weight & w, merkle * tree) {
    const int64_t kt = w.k / R, nt = w.n / R;
    std::vector<digest> leaves((size_t) (kt * nt));
    parallel_for(kt * nt, [&](int64_t idx) {
        std::vector<uint8_t> blk;
        std::vector<int8_t> q;
        extract_ptq1_block(w, idx / nt, idx % nt, blk, q);
        leaves[(size_t) idx] = ptq1_block_leaf_hash(idx / nt, idx % nt, blk.data(), q.data());
    });
    merkle local;
    merkle & mt = tree ? *tree : local;
    mt.build(std::move(leaves));
    return {w.k, w.n, mt.root()};
}

ptq1_weight_opening open_weight_block_ptq1(const merkle & ptree, const tern_weight & w, const tile_proof & pf) {
    ptq1_weight_opening o;
    extract_ptq1_block(w, pf.l, pf.j, o.blocks, o.q);
    o.path = ptree.path((size_t) pf.l * (size_t) (w.n / R) + (size_t) pf.j);
    return o;
}

bool verify_tile_ptq1(const header & h, int64_t m, int64_t k, int64_t n, int n_planes, const tile_proof & pf, uint64_t target,
                      const registered_ptq1_weight & w, const ptq1_weight_opening & opening) {
    if (k != w.k || n != w.n || !verify_tile(h, m, k, n, n_planes, pf, target)) {
        return false;
    }
    if (opening.blocks.size() != (size_t) R * PTQ1_BLOCK_BYTES || opening.q.size() != (size_t) R) {
        return false;
    }
    const digest leaf = ptq1_block_leaf_hash(pf.l, pf.j, opening.blocks.data(), opening.q.data());
    if (!merkle_verify(w.root, leaf, (size_t) pf.l * (size_t) (n / R) + (size_t) pf.j, opening.path)) {
        return false;
    }
    const uint32_t p = PRIMES[pf.t];
    std::vector<uint8_t> block((size_t) R * R);
    int8_t tr[R];
    for (int col = 0; col < R; ++col) {
        ptq1_0_decode_trits(&opening.blocks[(size_t) col * PTQ1_BLOCK_BYTES], tr);
        const int sc = opening.q[col];
        for (int row = 0; row < R; ++row) {
            block[(size_t) row * R + col] = mod_p((int64_t) tr[row] * sc, p);
        }
    }
    for (int row = 0; row < R; ++row) {
        if (memcmp(&block[(size_t) row * R + pf.sv * SUB], &pf.b_strip[(size_t) row * SUB], SUB) != 0) {
            return false;
        }
    }
    return block_admissible(block.data(), R, p);
}

registered_weight register_weight(const tern_weight & w, int n_planes, merkle * tree) {
    merkle local;
    merkle & mt = tree ? *tree : local;
    mt.build(weight_leaves(w, n_planes));
    registered_weight rw;
    rw.k = w.k;
    rw.n = w.n;
    rw.n_planes = n_planes;
    rw.root = mt.root();
    return rw;
}

// The R x R block W_{l,j} (K-rows bl R.., N-columns bj R..) as residues mod p, row-major.
static void weight_block_mod_p(const tern_weight & w, uint32_t p, int64_t bl, int64_t bj, uint8_t * out) {
    int8_t col[R];
    for (int c = 0; c < R; ++c) {
        w.decode_block(bj * R + c, bl, col);
        for (int kk = 0; kk < R; ++kk) {
            out[(size_t) kk * R + c] = mod_p(col[kk], p);
        }
    }
}

int min_block_rank(const tern_weight & w, int n_planes) {
    const int64_t kt = w.k / R, nt = w.n / R;
    if (kt <= 0 || nt <= 0 || n_planes <= 0) {
        return 0;
    }
    std::vector<int> ranks((size_t) kt * nt * n_planes, R);
    parallel_for(kt * nt, [&](int64_t blk) {
        std::vector<uint8_t> m((size_t) R * R);
        for (int t = 0; t < n_planes; ++t) {
            weight_block_mod_p(w, PRIMES[t], blk / nt, blk % nt, m.data());
            ranks[(size_t) blk * n_planes + t] = rank_mod_p(m.data(), R, PRIMES[t]);
        }
    });
    return *std::min_element(ranks.begin(), ranks.end());
}

weight_opening open_weight_block(const merkle & wtree, const tern_weight & w, const tile_proof & pf) {
    weight_opening o;
    for (int s = 0; s < R / SUB; ++s) {
        std::vector<uint8_t> strip((size_t) R * SUB);
        extract_w_strip(w, PRIMES[pf.t], pf.l, pf.j, s, strip.data());
        o.strips.push_back(strip);
        o.paths.push_back(wtree.path(weight_leaf_index(w.k, w.n, pf.t, pf.l, pf.j, s)));
    }
    return o;
}

bool verify_tile_registered(const header & h, int64_t m, int64_t k, int64_t n, int n_planes, const tile_proof & pf, uint64_t target,
                            const registered_weight & w, const weight_opening & opening) {
    if (k != w.k || n != w.n || n_planes != w.n_planes || !verify_tile(h, m, k, n, n_planes, pf, target)) {
        return false;
    }
    const int subs = R / SUB;
    if ((int) opening.strips.size() != subs || (int) opening.paths.size() != subs || opening.strips[pf.sv] != pf.b_strip) {
        return false;
    }
    const uint32_t p = PRIMES[pf.t];
    std::vector<uint8_t> block((size_t) R * R);
    for (int s = 0; s < subs; ++s) {
        const std::vector<uint8_t> & strip = opening.strips[s];
        if (strip.size() != (size_t) R * SUB) {
            return false;
        }
        for (uint8_t b : strip) {
            if (b >= p) {
                return false;
            }
        }
        if (!merkle_verify(w.root, strip_leaf_hash('B', pf.t, pf.l, pf.j, s, strip.data(), strip.size()),
                           weight_leaf_index(k, n, pf.t, pf.l, pf.j, s), opening.paths[s])) {
            return false;
        }
        for (int row = 0; row < R; ++row) {
            memcpy(&block[(size_t) row * R + s * SUB], &strip[(size_t) row * SUB], SUB);
        }
    }
    return block_admissible(block.data(), R, p);
}

// ---------------------------------------------------------------- Freivalds settlement

static const uint64_t P61 = (1ULL << 61) - (1ULL << 54) + 1;
static const uint64_t M61 = (1ULL << 61) - 1;

static inline uint64_t mulmod(uint64_t a, uint64_t b, uint64_t q) { return (uint64_t) ((unsigned __int128) a * b % q); }
static inline uint64_t addmod(uint64_t a, uint64_t b, uint64_t q) { const uint64_t s = a + b; return s >= q ? s - q : s; }
static inline uint64_t from_i64(int64_t v, uint64_t q) { int64_t r = v % (int64_t) q; return (uint64_t) (r < 0 ? r + (int64_t) q : r); }

bool settle_integer_gemm(const int64_t * a, int64_t m, int64_t k, const tern_weight & w, const int64_t * x, int64_t a_abs_max, const digest & ctx) {
    const int64_t n = w.n;
    GGML_ASSERT(w.k == k);
    int64_t wmax = 1;
    for (int8_t q : w.q) {
        wmax = std::max<int64_t>(wmax, std::abs((int) q));
    }
    const unsigned __int128 bound = (unsigned __int128) k * a_abs_max * wmax;
    if (2 * bound >= (unsigned __int128) P61 * M61) {
        return false;
    }
    for (int64_t q = 0; q < m * k; ++q) {
        if ((uint64_t) std::llabs(a[q]) > (uint64_t) a_abs_max) {
            return false;
        }
    }
    for (int64_t q = 0; q < m * n; ++q) {
        if ((unsigned __int128) std::llabs(x[q]) > bound) {
            return false;
        }
    }
    ts h(ds::FREIVALDS);
    const char * tag = "dark-pouw/integer-gemm-settlement/v1";
    h.absorb(tag, strlen(tag)).absorb(ctx.data(), 32);
    h.absorb_u64((uint64_t) m).absorb_u64((uint64_t) k).absorb_u64((uint64_t) n).absorb_u64((uint64_t) a_abs_max);
    h.absorb(&bound, 16).absorb_u64(P61).absorb_u64(M61);
    for (int64_t q = 0; q < m * n; ++q) {
        const __int128 v = x[q];
        h.absorb(&v, 16);
    }
    field_stream rd = h.reader();
    const int NPROBE = 3;
    const uint64_t qs[2] = {P61, M61};
    std::vector<uint64_t> v[2];
    for (int qi = 0; qi < 2; ++qi) {
        v[qi].resize((size_t) n * NPROBE);
        for (auto & e : v[qi]) {
            e = rd.next_below(qs[qi]);
        }
    }
    for (int qi = 0; qi < 2; ++qi) {
        const uint64_t q = qs[qi];
        // W v (K x NPROBE): partial sums per weight-row band, reduced after
        const int64_t band = 256;
        const int64_t nb = (n + band - 1) / band;
        std::vector<std::vector<uint64_t>> part((size_t) nb, std::vector<uint64_t>((size_t) k * NPROBE, 0));
        parallel_for(nb, [&](int64_t b) {
            int8_t vals[R];
            auto & pw = part[b];
            for (int64_t row = b * band; row < std::min(n, (b + 1) * band); ++row) {
                const uint64_t * vr = &v[qi][(size_t) row * NPROBE];
                for (int64_t l = 0; l < k / R; ++l) {
                    w.decode_block(row, l, vals);
                    for (int e = 0; e < R; ++e) {
                        if (vals[e] == 0) {
                            continue;
                        }
                        const uint64_t wv = from_i64(vals[e], q);
                        uint64_t * dst = &pw[(size_t) (l * R + e) * NPROBE];
                        for (int s = 0; s < NPROBE; ++s) {
                            dst[s] = addmod(dst[s], mulmod(wv, vr[s], q), q);
                        }
                    }
                }
            }
        });
        std::vector<uint64_t> wv((size_t) k * NPROBE, 0);
        for (const auto & pw : part) {
            for (size_t e = 0; e < wv.size(); ++e) {
                wv[e] = addmod(wv[e], pw[e], q);
            }
        }
        std::atomic<bool> ok{true};
        parallel_for(m, [&](int64_t row) {
            uint64_t lhs[NPROBE] = {}, rhs[NPROBE] = {};
            for (int64_t c = 0; c < k; ++c) {
                const uint64_t av = from_i64(a[row * k + c], q);
                for (int s = 0; s < NPROBE; ++s) {
                    lhs[s] = addmod(lhs[s], mulmod(av, wv[(size_t) c * NPROBE + s], q), q);
                }
            }
            for (int64_t c = 0; c < n; ++c) {
                const uint64_t xv = from_i64(x[row * n + c], q);
                for (int s = 0; s < NPROBE; ++s) {
                    rhs[s] = addmod(rhs[s], mulmod(xv, v[qi][(size_t) c * NPROBE + s], q), q);
                }
            }
            for (int s = 0; s < NPROBE; ++s) {
                if (lhs[s] != rhs[s]) {
                    ok = false;
                }
            }
        });
        if (!ok) {
            return false;
        }
    }
    return true;
}

static digest operand_digest_i64(const int64_t * a, int64_t rows, int64_t cols, uint64_t h_bound) {
    ts h(ds::FREIVALDS);
    const char * tag = "dark-pouw/signed-operand/v1";
    h.absorb(tag, strlen(tag)).absorb_u64((uint64_t) rows).absorb_u64((uint64_t) cols).absorb_u64(h_bound);
    h.absorb(a, (size_t) rows * (size_t) cols * sizeof(int64_t));
    return h.digest_out();
}

static digest weight_digest_ptq1(const tern_weight & w) {
    ts h(ds::FREIVALDS);
    const char * tag = "dark-pouw/ptq1-weight-digest/v1";
    const int64_t nb = w.k / R;
    h.absorb(tag, strlen(tag)).absorb_u64((uint64_t) w.k).absorb_u64((uint64_t) w.n);
    h.absorb(w.blocks, (size_t) w.n * (size_t) nb * PTQ1_BLOCK_BYTES);
    if (!w.q.empty()) {
        h.absorb(w.q.data(), w.q.size());
    }
    return h.digest_out();
}

bool settle_ct_lift(const std::vector<std::vector<uint8_t>> & ct_b, const std::vector<std::vector<uint8_t>> & y_planes,
                    int n_planes, int64_t t_tok, const tern_weight & w, const digest & root) {
    if (n_planes < 1 || n_planes > 9 || (int) ct_b.size() < n_planes || (int) y_planes.size() < n_planes) {
        return false;
    }
    const int64_t k = w.k, n = w.n;
    const int64_t kt = k / R;
    uint64_t Q = 1;
    uint64_t inv[9] = {};
    for (int pl = 0; pl < n_planes; ++pl) {
        const uint32_t pr = PRIMES[pl];
        const uint64_t pm = Q % pr;
        uint64_t iv = 1;
        for (uint32_t e = pr - 2, b = (uint32_t) pm; e; e >>= 1, b = (uint32_t) ((uint64_t) b * b % pr)) {
            if (e & 1) iv = iv * b % pr;
        }
        inv[pl] = iv;
        Q *= pr;
    }
    const uint64_t H = (Q - 1) / 2;
    auto crt_centered = [&](const std::vector<std::vector<uint8_t>> & pl, size_t idx) -> int64_t {
        uint64_t xv = pl[0][idx], P = PRIMES[0];
        for (int j = 1; j < n_planes; ++j) {
            const uint32_t pr = PRIMES[j];
            const uint64_t diff = (pl[j][idx] + pr - xv % pr) % pr;
            xv += (diff * inv[j] % pr) * P;
            P *= pr;
        }
        return xv > H ? (int64_t) xv - (int64_t) Q : (int64_t) xv;
    };

    // Public centered ciphertext B_c (T x K) and miner output Y_c (T x N).
    std::vector<int64_t> bc((size_t) t_tok * k);
    std::vector<int64_t> yc((size_t) t_tok * n);
    parallel_for(t_tok, [&](int64_t t) {
        for (int64_t q = 0; q < k; ++q) bc[(size_t) t * k + q] = crt_centered(ct_b, (size_t) t * k + q);
        for (int64_t c = 0; c < n; ++c) yc[(size_t) t * n + c] = crt_centered(y_planes, (size_t) t * n + c);
    });

    // Exact integer quotient lift Z = (B_c W - Y_c) / Q and max column L1 norm of W.
    std::vector<int64_t> z_lift((size_t) t_tok * n, 0);
    std::vector<int64_t> col_l1((size_t) n, 0);
    std::atomic<bool> div_ok{true};
    parallel_for(n, [&](int64_t col) {
        int8_t tr[R];
        int64_t l1 = 0;
        for (int64_t l = 0; l < kt; ++l) {
            ptq1_0_decode_trits(w.blocks + (size_t) (col * kt + l) * PTQ1_BLOCK_BYTES, tr);
            const int sc = w.qs(col, l);
            const int asc = std::abs(sc);
            for (int e = 0; e < R; ++e) {
                if (tr[e] != 0) l1 += asc;
            }
        }
        col_l1[(size_t) col] = l1;
        for (int64_t t = 0; t < t_tok; ++t) {
            __int128 acc = 0;
            const int64_t * brow = &bc[(size_t) t * k];
            for (int64_t l = 0; l < kt; ++l) {
                ptq1_0_decode_trits(w.blocks + (size_t) (col * kt + l) * PTQ1_BLOCK_BYTES, tr);
                const int sc = w.qs(col, l);
                if (sc == 0) continue;
                __int128 sb = 0;
                for (int e = 0; e < R; ++e) {
                    if (tr[e] == 1) sb += brow[l * R + e];
                    else if (tr[e] == -1) sb -= brow[l * R + e];
                }
                acc += sb * sc;
            }
            const __int128 diff = acc - yc[(size_t) t * n + col];
            if (diff % (__int128) Q != 0) {
                div_ok = false;
            }
            z_lift[(size_t) t * n + col] = (int64_t) (diff / (__int128) Q);
        }
    });
    if (!div_ok) {
        return false;
    }
    int64_t l1_max = 1;
    for (int64_t v : col_l1) l1_max = std::max(l1_max, v);
    const int64_t z_max = (l1_max + 1) / 2 + 1;
    const unsigned __int128 bound = (unsigned __int128) H * (unsigned __int128) l1_max;
    if (2 * bound >= (unsigned __int128) P61 * M61) {
        return false;
    }
    for (size_t q = 0; q < bc.size(); ++q) {
        if ((uint64_t) std::llabs(bc[q]) > H) return false;
    }
    for (size_t q = 0; q < yc.size(); ++q) {
        if ((uint64_t) std::llabs(yc[q]) > H || std::llabs(z_lift[q]) > z_max) return false;
    }

    const digest a_dig = operand_digest_i64(bc.data(), t_tok, k, H);
    const digest w_dig = weight_digest_ptq1(w);
    ts h(ds::FREIVALDS);
    const char * tag = "dark-pouw/ct-lift-settlement/v2";
    h.absorb(tag, strlen(tag)).absorb(root.data(), 32).absorb(a_dig.data(), 32).absorb(w_dig.data(), 32);
    h.absorb_u64((uint64_t) t_tok).absorb_u64((uint64_t) k).absorb_u64((uint64_t) n);
    h.absorb_u64(Q).absorb_u64(H).absorb_u64((uint64_t) z_max);
    h.absorb(yc.data(), yc.size() * sizeof(int64_t));
    h.absorb(z_lift.data(), z_lift.size() * sizeof(int64_t));
    field_stream rd = h.reader();

    const int NPROBE = 3;
    const uint64_t qs[2] = {P61, M61};
    std::vector<uint64_t> v[2];
    for (int qi = 0; qi < 2; ++qi) {
        v[qi].resize((size_t) n * NPROBE);
        for (auto & e : v[qi]) e = rd.next_below(qs[qi]);
    }
    for (int qi = 0; qi < 2; ++qi) {
        const uint64_t q = qs[qi];
        const uint64_t qmod = Q % q;
        const int64_t band = 256;
        const int64_t nb = (n + band - 1) / band;
        std::vector<std::vector<uint64_t>> part((size_t) nb, std::vector<uint64_t>((size_t) k * NPROBE, 0));
        parallel_for(nb, [&](int64_t b) {
            int8_t vals[R];
            auto & pw = part[(size_t) b];
            for (int64_t row = b * band; row < std::min(n, (b + 1) * band); ++row) {
                const uint64_t * vr = &v[qi][(size_t) row * NPROBE];
                for (int64_t l = 0; l < kt; ++l) {
                    w.decode_block(row, l, vals);
                    for (int e = 0; e < R; ++e) {
                        if (vals[e] == 0) continue;
                        const uint64_t wv = from_i64(vals[e], q);
                        uint64_t * dst = &pw[(size_t) (l * R + e) * NPROBE];
                        for (int s = 0; s < NPROBE; ++s) {
                            dst[s] = addmod(dst[s], mulmod(wv, vr[s], q), q);
                        }
                    }
                }
            }
        });
        std::vector<uint64_t> wv((size_t) k * NPROBE, 0);
        for (const auto & pw : part) {
            for (size_t e = 0; e < wv.size(); ++e) wv[e] = addmod(wv[e], pw[e], q);
        }
        std::atomic<bool> ok{true};
        parallel_for(t_tok, [&](int64_t row) {
            uint64_t lhs[NPROBE] = {}, rhs[NPROBE] = {};
            for (int64_t c = 0; c < k; ++c) {
                const uint64_t av = from_i64(bc[(size_t) row * k + c], q);
                for (int s = 0; s < NPROBE; ++s) lhs[s] = addmod(lhs[s], mulmod(av, wv[(size_t) c * NPROBE + s], q), q);
            }
            for (int64_t c = 0; c < n; ++c) {
                const uint64_t yv = from_i64(yc[(size_t) row * n + c], q);
                const uint64_t zv = from_i64(z_lift[(size_t) row * n + c], q);
                const uint64_t xv = addmod(yv, mulmod(qmod, zv, q), q);
                for (int s = 0; s < NPROBE; ++s) rhs[s] = addmod(rhs[s], mulmod(xv, v[qi][(size_t) c * NPROBE + s], q), q);
            }
            for (int s = 0; s < NPROBE; ++s) {
                if (lhs[s] != rhs[s]) ok = false;
            }
        });
        if (!ok) {
            return false;
        }
    }
    return true;
}

void tern_weight_decode_all(const tern_weight & w, std::vector<int8_t> & out) {
    out.resize((size_t) w.n * w.k);
    const int64_t kt = w.k / R;
    parallel_for(w.n, [&](int64_t row) {
        for (int64_t l = 0; l < kt; ++l) {
            w.decode_block(row, l, &out[(size_t) row * w.k + l * R]);
        }
    });
}

int min_secure_d_lwe(int n_planes) {
    if (n_planes < 1 || n_planes > 9) {
        GGML_ABORT("dark-pouw: no Compact-MLWE dimension table entry for %d planes", n_planes);
    }
    return CMLWE_D_LWE_BY_PLANES[n_planes];
}

std::string cmlwe_d_lwe_refusal(int d, int n_planes) {
    char buf[200];
    if (n_planes < 1 || n_planes > 9) {
        snprintf(buf, sizeof buf, "no Compact-MLWE dimension table entry for %d planes", n_planes);
        return buf;
    }
    const int need = CMLWE_D_LWE_BY_PLANES[n_planes];
    if (d < need) {
        snprintf(buf, sizeof buf, "d_lwe = %d is below the %d-plane minimum %d (128-bit core-SVP, one corrupt custodian)", d, n_planes, need);
        return buf;
    }
    if (d % 16 != 0) {
        snprintf(buf, sizeof buf, "d_lwe = %d is not a multiple of 16", d);
        return buf;
    }
    return {};
}

bool cmlwe_keygen(cmlwe_key & key, int64_t k, int d, const cipher_params & cp, const digest & seed) {
    if (!cmlwe_d_lwe_refusal(d, cp.n_planes).empty()) {
        key = cmlwe_key{};
        return false;
    }
    key.d = d;
    key.k = k;
    key.cp = cp;
    key.rows_used = 0;
    key.batches = 0;
    static std::atomic<uint64_t> g_key_gen{1};
    key.gen = g_key_gen.fetch_add(1);
    for (int party = 0; party < 3; ++party) {
        auto & st = key.st[party];
        st.assign((size_t) k * d, 0);
        parallel_for(d, [&](int64_t dd) {
            ts h(ds::KEYGEN);
            const char * tag = "compact_mlwe_sk";
            h.absorb(seed.data(), 32).absorb(tag, strlen(tag)).absorb_u32((uint32_t) party).absorb_u32((uint32_t) dd);
            field_stream fs = h.reader();
            for (int64_t col = 0; col < k; ++col) {
                const uint32_t v = fs.next_mod(6);
                st[(size_t) col * d + dd] = v == 0 ? -1 : (v == 1 ? 1 : 0);
            }
        });
    }
    return true;
}

void cmlwe_precompute_hints(const cmlwe_key & key, const tern_weight & w, cmlwe_hints & hints) {
    GGML_ASSERT(key.k == w.k && key.d > 0);
    const int d = key.d;
    const int64_t n = w.n, kt = w.k / R;
    hints.key_gen = key.gen;
    hints.d = d;
    hints.n = n;
    for (int party = 0; party < 3; ++party) {
        hints.u[party].assign((size_t) n * d, 0);
        const int8_t * st = key.st[party].data(); // K x d
        int32_t * out = hints.u[party].data();    // N x d
        parallel_for(n, [&](int64_t col) {
            int32_t * dst = &out[(size_t) col * d];
            std::vector<int16_t> blk_acc((size_t) d);
            int8_t tr[R];
            for (int64_t l = 0; l < kt; ++l) {
                const int32_t sc = w.qs(col, l);
                if (sc == 0) continue;
                ptq1_0_decode_trits(w.blocks + (size_t) (col * kt + l) * PTQ1_BLOCK_BYTES, tr);
                std::fill(blk_acc.begin(), blk_acc.end(), 0);
                for (int e = 0; e < R; ++e) {
                    const int8_t tv = tr[e];
                    if (tv == 0) continue;
                    const int8_t * srow = &st[(size_t) (l * R + e) * d];
                    if (tv == 1) {
                        for (int dd = 0; dd < d; ++dd) blk_acc[dd] += srow[dd];
                    } else {
                        for (int dd = 0; dd < d; ++dd) blk_acc[dd] -= srow[dd];
                    }
                }
                if (sc == 1) {
                    for (int dd = 0; dd < d; ++dd) dst[dd] += blk_acc[dd];
                } else {
                    for (int dd = 0; dd < d; ++dd) dst[dd] += (int32_t) blk_acc[dd] * sc;
                }
            }
        });
    }
}

bool cmlwe_encrypt(cmlwe_key & key, const int32_t * x, int64_t t_tok, const digest & seed_a, const digest seed_e[3], const digest & seed_m, cmlwe_ct & ct) {
    if (key.rows_used + (uint64_t) t_tok > CMLWE_SAMPLE_CAP || !cmlwe_d_lwe_refusal(key.d, key.cp.n_planes).empty()) {
        return false;
    }
    key.rows_used += (uint64_t) t_tok;
    const int64_t k = key.k, d = key.d;
    const int np = key.cp.n_planes;
    const uint64_t Q = key.cp.q;
    ct.t_tok = t_tok;
    ct.seed_a = seed_a;
    ct.batch = key.batches++;

    // public A, row by row
    ct.a.resize((size_t) t_tok * d);
    auto & a = ct.a;
    parallel_for(t_tok, [&](int64_t t) {
        ts h(ds::KEYGEN);
        const char * tag = "compact_mlwe_a";
        h.absorb(seed_a.data(), 32).absorb(tag, strlen(tag)).absorb_u64(ct.batch).absorb_u32((uint32_t) t);
        field_stream fs = h.reader();
        for (int64_t q = 0; q < d; ++q) {
            a[(size_t) t * d + q] = fs.next_below(Q);
        }
    });
    // message shares m_0, m_1 uniform mod Q, m_2 = X - m_0 - m_1; noise e_p in {-1, 0, 1}
    std::vector<uint64_t> msh[3];
    std::vector<int8_t> e[3];
    for (int p = 0; p < 3; ++p) {
        msh[p].resize((size_t) t_tok * k);
        e[p].resize((size_t) t_tok * k);
    }
    parallel_for(t_tok, [&](int64_t t) {
        field_stream fm[2], fe[3];
        for (int p = 0; p < 2; ++p) {
            ts h(ds::NOISE);
            const char * tag = "cmlwe_msg_share";
            h.absorb(seed_m.data(), 32).absorb(tag, strlen(tag)).absorb_u32((uint32_t) p).absorb_u64(ct.batch).absorb_u32((uint32_t) t);
            fm[p] = h.reader();
        }
        for (int p = 0; p < 3; ++p) {
            ts h(ds::NOISE);
            const char * tag = "cmlwe_3pc_e";
            h.absorb(seed_e[p].data(), 32).absorb(tag, strlen(tag)).absorb_u32((uint32_t) p).absorb(seed_a.data(), 32).absorb_u64(ct.batch).absorb_u32((uint32_t) t);
            fe[p] = h.reader();
        }
        for (int64_t c = 0; c < k; ++c) {
            const size_t q = (size_t) t * k + c;
            const uint64_t m0 = fm[0].next_below(Q), m1 = fm[1].next_below(Q);
            const int64_t xv = x[q];
            const uint64_t xq = xv >= 0 ? (uint64_t) xv : Q - (uint64_t) (-xv);
            msh[0][q] = m0;
            msh[1][q] = m1;
            msh[2][q] = (uint64_t) (((unsigned __int128) xq + 2 * (unsigned __int128) Q - m0 - m1) % Q);
            for (int p = 0; p < 3; ++p) {
                e[p][q] = fe[p].next_mod(4) == 0 ? (int8_t) ((int) fe[p].next_mod(2) * 2 - 1) : 0;
            }
        }
    });
    ct.b.assign(np, std::vector<uint8_t>((size_t) t_tok * k));
    for (int p = 0; p < 3; ++p) {
        ct.g[p].assign(np, std::vector<uint8_t>((size_t) t_tok * k));
    }
    // G_p = A S_p for every plane: A's residues of all planes stacked (n_planes T rows), one pass over S_p per custodian
    std::vector<int8_t> ac((size_t) np * t_tok * d, 0);
    for (int pl = 0; pl < np; ++pl) {
        const uint32_t pr = PRIMES[pl];
        int8_t * dst = &ac[(size_t) pl * t_tok * d];
        for (size_t q = 0; q < (size_t) t_tok * d; ++q) {
            const uint32_t v = (uint32_t) (a[q] % pr);
            dst[q] = (int8_t) (v > pr / 2 ? (int) v - (int) pr : (int) v);
        }
    }
    for (int p = 0; p < 3; ++p) {
        gemm_modp(ac.data(), d, key.st[p].data(), d, (int64_t) np * t_tok, k, d, 0, [&](int64_t r, int64_t c, int32_t v) {
            const int64_t pl = r / t_tok;
            ct.g[p][(size_t) pl][(size_t) (r % t_tok) * k + c] = mod_p(v, PRIMES[pl]);
        });
    }
    for (int pl = 0; pl < np; ++pl) {
        const uint32_t pr = PRIMES[pl];
        const uint64_t dmod = key.cp.delta % pr;
        auto & b = ct.b[pl];
        parallel_for(t_tok, [&](int64_t t) {
            for (int64_t c = 0; c < k; ++c) {
                const size_t q = (size_t) t * k + c;
                uint64_t acc = 0;
                for (int p = 0; p < 3; ++p) {
                    acc += ct.g[p][pl][q] + dmod * (msh[p][q] % pr) + (uint64_t) (e[p][q] + (int) pr);
                }
                b[q] = (uint8_t) (acc % pr);
            }
        });
    }
    return true;
}

static void hint_partial_mod_q(const uint64_t * a, const int32_t * u_nd, int d, int64_t t_tok, int64_t n, uint64_t Q, uint64_t * out) {
    // Split 56-bit A into two 28-bit int32 limbs when Q < 2^56 (planes <= 7) for SIMD int32->int64 accumulation.
    const bool two_limb = Q < (1ULL << 56);
    std::vector<int32_t> alo, ahi;
    if (two_limb) {
        alo.resize((size_t) t_tok * d);
        ahi.resize((size_t) t_tok * d);
        for (size_t i = 0; i < (size_t) t_tok * d; ++i) {
            alo[i] = (int32_t) (a[i] & 0x0fffffffULL);
            ahi[i] = (int32_t) (a[i] >> 28);
        }
    }
    const int64_t chunk = 64;
    const int64_t nb = (n + chunk - 1) / chunk;
    parallel_for(t_tok * nb, [&](int64_t task) {
        const int64_t t = task / nb;
        const int64_t b = task % nb;
        const int64_t c0 = b * chunk, c1 = std::min(n, c0 + chunk);
        if (two_limb) {
            const int32_t * lr = &alo[(size_t) t * d];
            const int32_t * hr = &ahi[(size_t) t * d];
            int64_t c = c0;
            for (; c + 3 < c1; c += 4) {
                const int32_t * u0 = &u_nd[(size_t) (c + 0) * d];
                const int32_t * u1 = &u_nd[(size_t) (c + 1) * d];
                const int32_t * u2 = &u_nd[(size_t) (c + 2) * d];
                const int32_t * u3 = &u_nd[(size_t) (c + 3) * d];
                int64_t l0 = 0, h0 = 0, l1 = 0, h1 = 0, l2 = 0, h2 = 0, l3 = 0, h3 = 0;
                for (int dd = 0; dd < d; ++dd) {
                    const int64_t al = lr[dd], ah = hr[dd];
                    l0 += al * u0[dd]; h0 += ah * u0[dd];
                    l1 += al * u1[dd]; h1 += ah * u1[dd];
                    l2 += al * u2[dd]; h2 += ah * u2[dd];
                    l3 += al * u3[dd]; h3 += ah * u3[dd];
                }
                const int64_t ls[4] = {l0, l1, l2, l3}, hs[4] = {h0, h1, h2, h3};
                for (int j = 0; j < 4; ++j) {
                    __int128 acc = (__int128) ls[j] + ((__int128) hs[j] << 28);
                    __int128 rem = acc % (__int128) Q;
                    if (rem < 0) rem += (__int128) Q;
                    out[(size_t) t * n + c + j] = (uint64_t) rem;
                }
            }
            for (; c < c1; ++c) {
                const int32_t * urow = &u_nd[(size_t) c * d];
                int64_t l0 = 0, h0 = 0;
                for (int dd = 0; dd < d; ++dd) {
                    l0 += (int64_t) lr[dd] * urow[dd];
                    h0 += (int64_t) hr[dd] * urow[dd];
                }
                __int128 acc = (__int128) l0 + ((__int128) h0 << 28);
                __int128 rem = acc % (__int128) Q;
                if (rem < 0) rem += (__int128) Q;
                out[(size_t) t * n + c] = (uint64_t) rem;
            }
        } else {
            const uint64_t * arow = &a[(size_t) t * d];
            for (int64_t c = c0; c < c1; ++c) {
                const int32_t * urow = &u_nd[(size_t) c * d];
                __int128 acc = 0;
                for (int dd = 0; dd < d; ++dd) {
                    acc += (__int128) arow[dd] * (__int128) urow[dd];
                }
                __int128 rem = acc % (__int128) Q;
                if (rem < 0) rem += (__int128) Q;
                out[(size_t) t * n + c] = (uint64_t) rem;
            }
        }
    });
}

void cmlwe_decrypt(const cmlwe_key & key, const cmlwe_ct & ct, const tern_weight & w, const std::vector<std::vector<uint8_t>> & y,
                   std::vector<int64_t> & z, cmlwe_dec_timing & tm, const int8_t * w_i8, const cmlwe_hints * hints) {
    const int np = key.cp.n_planes;
    const int64_t t_tok = ct.t_tok, k = w.k, n = w.n, t4 = (t_tok + 3) / 4 * 4;
    const uint64_t Q = key.cp.q;
    const int64_t delta = (int64_t) key.cp.delta;
    const bool use_hints = hints && hints->key_gen == key.gen && hints->d == key.d && hints->n == n && ct.a.size() == (size_t) t_tok * key.d;
    double t0 = now_ms();
    if (use_hints) {
        const size_t len = (size_t) t_tok * n;
        std::array<std::vector<uint64_t>, 3> part;
        for (int p = 0; p < 3; ++p) {
            part[p].resize(len);
            hint_partial_mod_q(ct.a.data(), hints->u[p].data(), key.d, t_tok, n, Q, part[p].data());
        }
        tm.custodian_ms = now_ms() - t0;
        t0 = now_ms();
        uint64_t inv[9] = {};
        {
            uint64_t P = 1;
            for (int pl = 0; pl < np; ++pl) {
                const uint32_t pr = PRIMES[pl];
                const uint64_t pm = P % pr;
                uint64_t iv = 1;
                for (uint32_t e = pr - 2, b = (uint32_t) pm; e; e >>= 1, b = (uint32_t) ((uint64_t) b * b % pr)) {
                    if (e & 1) iv = iv * b % pr;
                }
                inv[pl] = iv;
                P *= pr;
            }
        }
        z.resize(len);
        const int64_t chunk = 256;
        const int64_t nb = (n + chunk - 1) / chunk;
        parallel_for(t_tok * nb, [&](int64_t task) {
            const int64_t t = task / nb, b = task % nb;
            const int64_t c0 = b * chunk, c1 = std::min(n, c0 + chunk);
            for (int64_t c = c0; c < c1; ++c) {
                const size_t q = (size_t) t * n + c;
                uint64_t yv = y[0][q], P = PRIMES[0];
                for (int pl = 1; pl < np; ++pl) {
                    const uint32_t pr = PRIMES[pl];
                    const uint64_t diff = (y[pl][q] + pr - yv % pr) % pr;
                    yv += (diff * inv[pl] % pr) * P;
                    P *= pr;
                }
                const unsigned __int128 ps = (unsigned __int128) part[0][q] + part[1][q] + part[2][q];
                const uint64_t pmod = (uint64_t) (ps % Q);
                const uint64_t xv = yv >= pmod ? yv - pmod : yv + Q - pmod;
                const int64_t cv = xv > Q / 2 ? (int64_t) xv - (int64_t) Q : (int64_t) xv;
                z[q] = cv >= 0 ? (cv + delta / 2) / delta : -((-cv + delta / 2) / delta);
            }
        });
        tm.combine_ms = now_ms() - t0;
        return;
    }
    std::vector<int8_t> wdec;
    if (!w_i8) {
        tern_weight_decode_all(w, wdec);
        w_i8 = wdec.data();
    }
    const int8_t * wi_p = w_i8;
    // residue of Y - sum_p G_p W per plane
    std::vector<std::vector<uint8_t>> res(np, std::vector<uint8_t>((size_t) t_tok * n));
    for (int pl = 0; pl < np; ++pl) {
        const uint32_t pr = PRIMES[pl];
        std::vector<int32_t> part((size_t) t_tok * n, 0);
        for (int p = 0; p < 3; ++p) {
            std::vector<int8_t> gc((size_t) t4 * k, 0);
            center_bytes(ct.g[p][pl].data(), gc.data(), (size_t) t_tok * k, pr);
            gemm_modp(gc.data(), k, wi_p, k, t4, n, k, pr, [&](int64_t r, int64_t c, int32_t v) {
                if (r < t_tok) {
                    part[(size_t) r * n + c] += mod_p(v, pr);
                }
            });
        }
        for (size_t q = 0; q < part.size(); ++q) {
            res[pl][q] = mod_p((int64_t) y[pl][q] - part[q], pr);
        }
    }
    tm.custodian_ms = now_ms() - t0;
    t0 = now_ms();
    // Garner CRT -> centered mod Q -> round(./Delta)
    uint64_t inv[9] = {};
    {
        uint64_t P = 1;
        for (int pl = 0; pl < np; ++pl) {
            const uint32_t pr = PRIMES[pl];
            const uint64_t pm = P % pr;
            uint64_t iv = 1;
            for (uint32_t e = pr - 2, b = (uint32_t) pm; e; e >>= 1, b = (uint32_t) ((uint64_t) b * b % pr)) {
                if (e & 1) {
                    iv = iv * b % pr;
                }
            }
            inv[pl] = iv;
            P *= pr;
        }
    }
    z.resize((size_t) t_tok * n);
    parallel_for(t_tok, [&](int64_t t) {
        for (int64_t c = 0; c < n; ++c) {
            const size_t q = (size_t) t * n + c;
            uint64_t xv = res[0][q], P = PRIMES[0];
            for (int pl = 1; pl < np; ++pl) {
                const uint32_t pr = PRIMES[pl];
                const uint64_t diff = (res[pl][q] + pr - xv % pr) % pr;
                xv += (diff * inv[pl] % pr) * P;
                P *= pr;
            }
            const int64_t cv = xv > Q / 2 ? (int64_t) xv - (int64_t) Q : (int64_t) xv;
            z[q] = cv >= 0 ? (cv + delta / 2) / delta : -((-cv + delta / 2) / delta);
        }
    });
    tm.combine_ms = now_ms() - t0;
}

// ---------------------------------------------------------------- 3-party joint rounding

namespace {
inline uint64_t add_p61(uint64_t a, uint64_t b) { const uint64_t s = a + b; return s >= P61_PRIME ? s - P61_PRIME : s; }
inline uint64_t sub_p61(uint64_t a, uint64_t b) { return a >= b ? a - b : a + P61_PRIME - b; }
inline uint64_t mul_p61(uint64_t a, uint64_t b) { return (uint64_t) ((unsigned __int128) a * b % P61_PRIME); }
uint64_t pow_p61(uint64_t b, uint64_t e) {
    uint64_t r = 1;
    for (; e; e >>= 1, b = mul_p61(b, b)) {
        if (e & 1) r = mul_p61(r, b);
    }
    return r;
}
int bit_len(uint64_t x) { int n = 0; while (x) { ++n; x >>= 1; } return n; }
__int128 signed_mask(field_stream & st, uint32_t bits) {
    const unsigned __int128 lo = st.next_u64(), hi = st.next_u64();
    const unsigned __int128 v = ((hi << 64) | lo) & ((((unsigned __int128) 1) << bits) - 1);
    return (__int128) v - (((__int128) 1) << (bits - 1));
}
__int128 rem_euclid(__int128 a, __int128 m) { const __int128 r = a % m; return r < 0 ? r + m : r; }
} // namespace

std::string joint_round::refusal(uint64_t q, uint32_t delta_bits, uint64_t m_bias) {
    if (q % 2 == 0 || q >= (1ULL << 62)) return "Q must be odd and below 2^62";
    if (delta_bits < 2 || delta_bits > 40) return "delta_bits outside 2..40";
    const uint64_t h = (q - 1) / 2, delta = 1ULL << delta_bits;
    if (!(delta < h && (unsigned __int128) m_bias * delta + delta < h)) return "empty message window";
    if (!((JR_BIT_MASK_BITS - 1) + bit_len(h) < 125 && JR_RLO_MASK_BITS < 125 && bit_len(h) + 40 < (int) JR_RLO_MASK_BITS)) return "mask widths";
    return "";
}

joint_round::joint_round(uint64_t q_, uint32_t db, uint64_t mb) : q(q_), h((q_ - 1) / 2), m_bias(mb), delta_bits(db) {
    const std::string why = refusal(q_, db, mb);
    GGML_ASSERT(why.empty());
    inv_delta = pow_p61(1ULL << db, P61_PRIME - 2);
}

void joint_round_streams(const digest & mask_seed, uint64_t blk, field_stream & stq, field_stream & stp) {
    ts hq(ds::NOISE);
    hq.absorb(mask_seed.data(), 32).absorb("cmlwe_dist_qpt6_blk", 19).absorb_u64(blk);
    stq = hq.reader();
    ts hp(ds::NOISE);
    hp.absorb(mask_seed.data(), 32).absorb("cmlwe_dist_po2_blk", 18).absorb_u64(blk);
    stp = hp.reader();
}

std::array<uint64_t, 3> joint_round::round_entry(size_t idx, const uint64_t u[3], field_stream & stq, field_stream & stp) const {
    const uint32_t db = delta_bits;
    const uint64_t lo_mask = (1ULL << (db - 1)) - 1, full_mask = (1ULL << db) - 1;
    const int d = (int) (idx % 3), a = (int) ((idx + 1) % 3), b = (int) ((idx + 2) % 3);
    // dealer's correlated randomness: pad for the opening mod Q and its wrap bit, split over the pair
    const uint64_t r_lo = stq.next_below(h);
    const uint64_t bit = stq.next_u64() & 1;
    const uint64_t pad_q = r_lo + bit * (h + 1);
    const uint64_t pad_d = stq.next_below(q);
    const uint64_t pad_a = stq.next_below(q);
    const uint64_t pad_b = (uint64_t) rem_euclid((__int128) pad_q - pad_d - pad_a, q);
    const __int128 r_lo_a = signed_mask(stq, JR_RLO_MASK_BITS);
    const __int128 r_lo_b = (__int128) r_lo - r_lo_a;
    const __int128 bit_a = signed_mask(stq, JR_BIT_MASK_BITS);
    const __int128 bit_b = (__int128) bit - bit_a;

    const uint64_t z_d = (uint64_t) (((unsigned __int128) u[d] + pad_d) % q);
    const uint64_t z_a = (uint64_t) (((unsigned __int128) u[a] + pad_a) % q);
    const uint64_t z_b = (uint64_t) (((unsigned __int128) u[b] + pad_b) % q);
    const uint64_t z_open = (uint64_t) (((unsigned __int128) z_d + z_a + z_b) % q);
    const __int128 k_coeff = z_open >= h ? -(__int128) (h + 1) : (__int128) h;
    const __int128 x_pos_a = (__int128) z_open - r_lo_a + bit_a * k_coeff;
    const __int128 x_pos_b = -r_lo_b + bit_b * k_coeff;

    // shares of x mod Delta (top bit known to be 0) through a masked opening mod 2^delta_bits
    const uint64_t r_low = stp.next_u64() & lo_mask;
    const uint64_t b_low = stp.next_u64() & 1;
    const uint64_t pad_low = (r_low + (b_low << (db - 1))) & full_mask;
    const uint64_t p_low_a = stp.next_u64() & full_mask;
    const uint64_t p_low_b = (pad_low - p_low_a) & full_mask;
    const __int128 ring = ((__int128) 1) << db;
    const uint64_t z_low = (((uint64_t) rem_euclid(x_pos_a, ring) + p_low_a) + ((uint64_t) rem_euclid(x_pos_b, ring) + p_low_b)) & full_mask;
    const uint64_t u_low = z_low & lo_mask;
    const uint64_t z_top = (z_low >> (db - 1)) & 1;
    const uint64_t r_low_a = stp.next_below(P61_PRIME);
    const uint64_t r_low_b = sub_p61(r_low, r_low_a);
    const uint64_t b_low_a = stp.next_below(P61_PRIME);
    const uint64_t b_low_b = sub_p61(b_low, b_low_a);
    const uint64_t c_a = z_top == 0 ? b_low_a : sub_p61(1, b_low_a);
    const uint64_t c_b = z_top == 0 ? b_low_b : sub_p61(0, b_low_b);
    const uint64_t half = 1ULL << (db - 1);
    const uint64_t e_pos_a = sub_p61(add_p61(u_low, mul_p61(half, c_a)), r_low_a);
    const uint64_t e_pos_b = sub_p61(mul_p61(half, c_b), r_low_b);

    const uint64_t xp_a = (uint64_t) rem_euclid(x_pos_a, P61_PRIME);
    const uint64_t xp_b = (uint64_t) rem_euclid(x_pos_b, P61_PRIME);
    const uint64_t mb_a = mul_p61(sub_p61(xp_a, e_pos_a), inv_delta);
    const uint64_t mb_b = mul_p61(sub_p61(xp_b, e_pos_b), inv_delta);
    const uint64_t zm0 = stp.next_below(P61_PRIME);
    const uint64_t zm1 = stp.next_below(P61_PRIME);
    std::array<uint64_t, 3> out{};
    out[a] = add_p61(sub_p61(mb_a, m_bias), zm0);
    out[b] = add_p61(mb_b, zm1);
    out[d] = sub_p61(0, add_p61(zm0, zm1));
    return out;
}

static cipher_params choose_params_3pc_bounds(int64_t k, double col_l2sq_max, double col_l1_max, int wmax, int x_max, int e_max, int64_t entries) {
    // Bernstein tail for e = e_0 + e_1 + e_2 (Var(e_k) = 3/4, |e_k| <= e_max) targeting fail <= 2^-64 per batch.
    const double t_log = std::log(2.0) * (65.0 + std::log2((double) std::max<int64_t>(entries, 1)));
    const double var = 0.75 * std::max(col_l2sq_max, 1.0);
    const double m_term = (double) e_max * std::max(wmax, 1);
    const double half_b = m_term * t_log / 3.0;
    const double tau = half_b + std::sqrt(half_b * half_b + 2.0 * var * t_log);
    uint32_t db = 2;
    while ((double) (1ULL << db) <= 4.0 * tau) {
        ++db;
    }
    const double cs_bound = (double) x_max * std::sqrt((double) k) * std::sqrt(std::max(col_l2sq_max, 1.0));
    const double l1_bound = (double) x_max * std::max(col_l1_max, 1.0);
    const uint64_t m_bias = std::max<uint64_t>(1, (uint64_t) std::ceil(std::min(l1_bound, cs_bound)));
    uint64_t q = 1;
    for (int n = 1; n <= 9; ++n) {
        q *= PRIMES[n - 1];
        if (joint_round::refusal(q, db, m_bias).empty() && joint_round(q, db, m_bias).msg_max() >= (int64_t) m_bias) {
            return {n, q, 1ULL << db, m_bias};
        }
    }
    GGML_ABORT("dark-pouw: no plane count covers the 3-party combine at K=%lld wmax=%d", (long long) k, wmax);
}

cipher_params choose_params_3pc(int64_t k, int L, int x_max, int e_max) {
    return choose_params_3pc_bounds(k, (double) k * (double) L * (double) L, (double) k * (double) L, L, x_max, e_max, 65536);
}

cipher_params choose_params_3pc_weight(const tern_weight & w, int x_max, int e_max, int64_t entries) {
    const int64_t kt = w.k / R;
    std::vector<double> l2s((size_t) w.n, 0.0), l1s((size_t) w.n, 0.0);
    std::vector<int> wmaxs((size_t) w.n, 1);
    parallel_for(w.n, [&](int64_t col) {
        int8_t tr[R];
        double s2 = 0.0, s1 = 0.0;
        int wm = 1;
        for (int64_t l = 0; l < kt; ++l) {
            const int sc = std::abs((int) w.qs(col, l));
            if (sc == 0) continue;
            wm = std::max(wm, sc);
            ptq1_0_decode_trits(w.blocks + (size_t) (col * kt + l) * PTQ1_BLOCK_BYTES, tr);
            int nnz = 0;
            for (int e = 0; e < R; ++e) nnz += tr[e] != 0;
            s1 += (double) nnz * sc;
            s2 += (double) nnz * sc * sc;
        }
        l2s[(size_t) col] = s2;
        l1s[(size_t) col] = s1;
        wmaxs[(size_t) col] = wm;
    });
    double max_l2 = 1.0, max_l1 = 1.0;
    int wmax = 1;
    for (int64_t c = 0; c < w.n; ++c) {
        max_l2 = std::max(max_l2, l2s[(size_t) c]);
        max_l1 = std::max(max_l1, l1s[(size_t) c]);
        wmax = std::max(wmax, wmaxs[(size_t) c]);
    }
    return choose_params_3pc_bounds(w.k, max_l2, max_l1, wmax, x_max, e_max, entries);
}

// Custodian p's partials G_p W of every plane (T x N residues each), in one pass over W: its n_planes T rows stacked.
static void custodian_partials(const cmlwe_ct & ct, int p, int np, int64_t k, int64_t n, const int8_t * w_i8, std::vector<std::vector<uint8_t>> & out) {
    const int64_t t_tok = ct.t_tok, rows = (int64_t) np * t_tok;
    std::vector<int8_t> gc((size_t) rows * k, 0);
    for (int pl = 0; pl < np; ++pl) center_bytes(ct.g[p][pl].data(), &gc[(size_t) pl * t_tok * k], (size_t) t_tok * k, PRIMES[pl]);
    out.assign((size_t) np, std::vector<uint8_t>((size_t) t_tok * n, 0));
    gemm_modp(gc.data(), k, w_i8, k, rows, n, k, 0, [&](int64_t r, int64_t c, int32_t v) {
        const int64_t pl = r / t_tok;
        out[(size_t) pl][(size_t) (r % t_tok) * n + c] = mod_p(v, PRIMES[pl]);
    });
}

// Garner CRT of per-plane residues into [0, Q).
struct garner {
    int np = 0;
    uint64_t inv[9] = {};
    explicit garner(int n_planes) : np(n_planes) {
        uint64_t P = 1;
        for (int pl = 0; pl < np; ++pl) {
            const uint32_t pr = PRIMES[pl];
            const uint64_t pm = P % pr;
            uint64_t iv = 1;
            for (uint32_t e = pr - 2, b = (uint32_t) pm; e; e >>= 1, b = (uint32_t) ((uint64_t) b * b % pr)) {
                if (e & 1) iv = iv * b % pr;
            }
            inv[pl] = iv;
            P *= pr;
        }
    }
    uint64_t operator()(const std::vector<std::vector<uint8_t>> & res, size_t q) const {
        uint64_t xv = res[0][q], P = PRIMES[0];
        for (int pl = 1; pl < np; ++pl) {
            const uint32_t pr = PRIMES[pl];
            const uint64_t diff = (res[pl][q] + pr - xv % pr) % pr;
            xv += (diff * inv[pl] % pr) * P;
            P *= pr;
        }
        return xv;
    }
};

bool cmlwe_decrypt_3pc(const cmlwe_key & key, const cmlwe_ct & ct, const tern_weight & w, const std::vector<std::vector<uint8_t>> & y,
                       const digest & mask_seed, cmlwe_shares & sh, std::vector<int64_t> & z_client, cmlwe_dec_timing & tm,
                       const int8_t * w_i8, const cmlwe_hints * hints) {
    const int np = key.cp.n_planes;
    const int64_t t_tok = ct.t_tok, k = w.k, n = w.n;
    const uint64_t Q = key.cp.q;
    const size_t len = (size_t) t_tok * n;
    uint32_t db = 0;
    while ((1ULL << db) < key.cp.delta) ++db;
    GGML_ASSERT((1ULL << db) == key.cp.delta);
    const uint64_t m_bias = key.cp.m_bias ? key.cp.m_bias : (uint64_t) k * 127u * 127u;
    const std::string why = joint_round::refusal(Q, db, m_bias);
    if (!why.empty()) {
        GGML_ABORT("dark-pouw: 3-party combine refused for K=%lld (%s); keys must come from choose_params_3pc", (long long) k, why.c_str());
    }
    const joint_round jr(Q, db, m_bias);
    GGML_ASSERT(jr.msg_max() >= (int64_t) m_bias);
    const garner crt(np);
    const bool use_hints = hints && hints->key_gen == key.gen && hints->d == key.d && hints->n == n && ct.a.size() == (size_t) t_tok * key.d;

    double t0 = now_ms();
    std::array<std::vector<uint64_t>, 3> u;
    if (use_hints) {
        for (int p = 0; p < 3; ++p) {
            u[p].resize(len);
            hint_partial_mod_q(ct.a.data(), hints->u[p].data(), key.d, t_tok, n, Q, u[p].data());
            const int64_t chunk = 256;
            const int64_t nb = (n + chunk - 1) / chunk;
            parallel_for(t_tok * nb, [&](int64_t task) {
                const int64_t t = task / nb, b = task % nb;
                const int64_t c0 = b * chunk, c1 = std::min(n, c0 + chunk);
                for (int64_t c = c0; c < c1; ++c) {
                    const size_t q = (size_t) t * n + c;
                    uint64_t v = u[p][q] == 0 ? 0 : Q - u[p][q];
                    if (p == 0) v = (uint64_t) (((unsigned __int128) v + crt(y, q) + jr.offset()) % Q);
                    u[p][q] = v;
                }
            });
        }
    } else {
        std::vector<int8_t> wdec;
        if (!w_i8) {
            tern_weight_decode_all(w, wdec);
            w_i8 = wdec.data();
        }
        for (int p = 0; p < 3; ++p) {
            std::vector<std::vector<uint8_t>> part;
            custodian_partials(ct, p, np, k, n, w_i8, part);
            u[p].resize(len);
            parallel_for(t_tok, [&](int64_t t) {
                for (int64_t c = 0; c < n; ++c) {
                    const size_t q = (size_t) t * n + c;
                    uint64_t v = (Q - crt(part, q)) % Q;
                    if (p == 0) v = (uint64_t) (((unsigned __int128) v + crt(y, q) + jr.offset()) % Q);
                    u[p][q] = v;
                }
            });
        }
    }
    tm.custodian_ms = now_ms() - t0;

    // joint rounding, one dealer stream pair per 64 entries (entry idx has dealer idx mod 3)
    t0 = now_ms();
    for (auto & v : sh.z) v.assign(len, 0);
    parallel_for((int64_t) ((len + 63) / 64), [&](int64_t blk) {
        field_stream stq, stp;
        joint_round_streams(mask_seed, (uint64_t) blk, stq, stp);
        for (size_t idx = (size_t) blk * 64; idx < std::min(len, (size_t) blk * 64 + 64); ++idx) {
            const uint64_t ua[3] = {u[0][idx], u[1][idx], u[2][idx]};
            const auto o = jr.round_entry(idx, ua, stq, stp);
            for (int p = 0; p < 3; ++p) sh.z[p][idx] = o[p];
        }
    });
    // client: sum of the three shares, centered; a value outside the message window is a decryption failure
    z_client.resize(len);
    bool in_window = true;
    for (size_t q = 0; q < len; ++q) {
        const uint64_t s = add_p61(add_p61(sh.z[0][q], sh.z[1][q]), sh.z[2][q]);
        const int64_t v = s > P61_PRIME / 2 ? (int64_t) s - (int64_t) P61_PRIME : (int64_t) s;
        in_window &= v >= -(int64_t) m_bias && v <= (int64_t) m_bias;
        z_client[q] = v;
    }
    tm.combine_ms = now_ms() - t0;
    return in_window;
}

// ---------------------------------------------------------------- threads, misc

namespace {
struct pool {
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv, done_cv;
    const std::function<void(int64_t)> * fn = nullptr;
    std::atomic<int64_t> next{0};
    int64_t total = 0;
    int active = 0;
    uint64_t gen = 0;
    bool stop = false;

    explicit pool(int n) {
        for (int i = 0; i < n - 1; ++i) {
            workers.emplace_back([this] { loop(); });
        }
    }
    ~pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        for (auto & w : workers) {
            w.join();
        }
    }
    void loop() {
        uint64_t seen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return stop || gen != seen; });
            if (stop) {
                return;
            }
            seen = gen;
            const auto * f = fn;
            const int64_t tot = total;
            lk.unlock();
            for (int64_t i; (i = next.fetch_add(1)) < tot;) {
                (*f)(i);
            }
            lk.lock();
            if (--active == 0) {
                done_cv.notify_all();
            }
        }
    }
    void run(int64_t n, const std::function<void(int64_t)> & f) {
        std::unique_lock<std::mutex> lk(mu);
        fn = &f;
        total = n;
        next = 0;
        active = (int) workers.size();
        gen++;
        lk.unlock();
        cv.notify_all();
        for (int64_t i; (i = next.fetch_add(1)) < n;) {
            f(i);
        }
        lk.lock();
        done_cv.wait(lk, [&] { return active == 0; });
    }
};

int g_threads = 0;
pool * g_pool = nullptr;
std::mutex g_pool_mu;
thread_local bool tl_in_pool = false;
}

int n_threads() {
    if (g_threads <= 0) {
        g_threads = (int) std::max(1u, std::thread::hardware_concurrency());
    }
    return g_threads;
}

void set_threads(int n) {
    std::lock_guard<std::mutex> lk(g_pool_mu);
    delete g_pool;
    g_pool = nullptr;
    g_threads = n;
}

void parallel_for(int64_t n, const std::function<void(int64_t)> & fn) {
    if (n <= 0) {
        return;
    }
    if (n == 1 || tl_in_pool || n_threads() == 1) {
        for (int64_t i = 0; i < n; ++i) {
            fn(i);
        }
        return;
    }
    std::lock_guard<std::mutex> lk(g_pool_mu);
    if (!g_pool) {
        g_pool = new pool(n_threads());
    }
    const std::function<void(int64_t)> wrapped = [&](int64_t i) {
        const bool prev = tl_in_pool;
        tl_in_pool = true;
        fn(i);
        tl_in_pool = prev;
    };
    g_pool->run(n, wrapped);
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string hex(const uint8_t * d, size_t n) {
    static const char * hx = "0123456789abcdef";
    std::string s;
    for (size_t i = 0; i < n; ++i) {
        s += hx[d[i] >> 4];
        s += hx[d[i] & 15];
    }
    return s;
}

} // namespace dpw
