// Dark-PoUW fused K-loop miner for PTQ1_0 weights.
// One threadgroup (DPW_NT threads; 512 -> 16 simdgroups of 32 x 32, 256 -> 8 of 32 x 64) owns a 128 x 128 output tile (i, j) of one prime plane.
// Per K-slab l: M = [A'_l | P_l] (128 x 256) * [W_l ; F_R,j] (256 x 128), reduced mod p, hashed per 16 x 16 sub-tile.
// Operands are centered residues in fp16; fp32 accumulation is exact (|sum| < 2^24).

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#endif
#ifndef DPW_TG
#define DPW_TG threadgroup
#endif

#define DPW_R    128
#define DPW_SUB  16
#define DPW_KC   16
#ifndef DPW_NT
#define DPW_NT   512
#endif
#define DPW_NSG  (DPW_NT / 32)
#define DPW_SGC  (DPW_NSG / 4)              // simdgroup columns
#define DPW_AB   (DPW_R / DPW_SGC / 8)      // 8x8 accumulators per simdgroup row band
#define DPW_LPT  (DPW_R * DPW_KC / DPW_NT)  // elements loaded per thread per chunk

#define DPW_F_HASH     1
#define DPW_F_RUNSUM   2
#define DPW_F_Q        4
#define DPW_F_NOWEIGHT 8
#define DPW_F_WONLY    16

struct dpw_args {
    int   M, K, N, n_out;
    uint  p;
    int   t;
    int   flags;
    int   pad;
    ulong target;
};

struct dpw_best {
    ulong best;
    uint  winners;
    uint  subtiles;
    uint  l;
    uint  s;
    uint  pad0;
    uint  pad1;
};

constant ulong DPW_RC[12] = {
    0x000000008000808BUL, 0x800000000000008BUL, 0x8000000000008089UL, 0x8000000000008003UL,
    0x8000000000008002UL, 0x8000000000000080UL, 0x000000000000800AUL, 0x800000008000000AUL,
    0x8000000080008081UL, 0x8000000000008080UL, 0x0000000080000001UL, 0x8000000080008008UL,
};

inline ulong dpw_rotl(ulong x, uint s) { return (x << s) | (x >> (64 - s)); }

inline void dpw_keccak_p12(thread ulong * a) {
    for (int rnd = 0; rnd < 12; ++rnd) {
        const ulong c0 = a[0] ^ a[5] ^ a[10] ^ a[15] ^ a[20];
        const ulong c1 = a[1] ^ a[6] ^ a[11] ^ a[16] ^ a[21];
        const ulong c2 = a[2] ^ a[7] ^ a[12] ^ a[17] ^ a[22];
        const ulong c3 = a[3] ^ a[8] ^ a[13] ^ a[18] ^ a[23];
        const ulong c4 = a[4] ^ a[9] ^ a[14] ^ a[19] ^ a[24];
        const ulong d0 = c4 ^ dpw_rotl(c1, 1);
        const ulong d1 = c0 ^ dpw_rotl(c2, 1);
        const ulong d2 = c1 ^ dpw_rotl(c3, 1);
        const ulong d3 = c2 ^ dpw_rotl(c4, 1);
        const ulong d4 = c3 ^ dpw_rotl(c0, 1);
        a[0] ^= d0; a[5] ^= d0; a[10] ^= d0; a[15] ^= d0; a[20] ^= d0;
        a[1] ^= d1; a[6] ^= d1; a[11] ^= d1; a[16] ^= d1; a[21] ^= d1;
        a[2] ^= d2; a[7] ^= d2; a[12] ^= d2; a[17] ^= d2; a[22] ^= d2;
        a[3] ^= d3; a[8] ^= d3; a[13] ^= d3; a[18] ^= d3; a[23] ^= d3;
        a[4] ^= d4; a[9] ^= d4; a[14] ^= d4; a[19] ^= d4; a[24] ^= d4;
        ulong cur = a[1], tmp;
        tmp = a[10]; a[10] = dpw_rotl(cur, 1); cur = tmp;
        tmp = a[7]; a[7] = dpw_rotl(cur, 3); cur = tmp;
        tmp = a[11]; a[11] = dpw_rotl(cur, 6); cur = tmp;
        tmp = a[17]; a[17] = dpw_rotl(cur, 10); cur = tmp;
        tmp = a[18]; a[18] = dpw_rotl(cur, 15); cur = tmp;
        tmp = a[3]; a[3] = dpw_rotl(cur, 21); cur = tmp;
        tmp = a[5]; a[5] = dpw_rotl(cur, 28); cur = tmp;
        tmp = a[16]; a[16] = dpw_rotl(cur, 36); cur = tmp;
        tmp = a[8]; a[8] = dpw_rotl(cur, 45); cur = tmp;
        tmp = a[21]; a[21] = dpw_rotl(cur, 55); cur = tmp;
        tmp = a[24]; a[24] = dpw_rotl(cur, 2); cur = tmp;
        tmp = a[4]; a[4] = dpw_rotl(cur, 14); cur = tmp;
        tmp = a[15]; a[15] = dpw_rotl(cur, 27); cur = tmp;
        tmp = a[23]; a[23] = dpw_rotl(cur, 41); cur = tmp;
        tmp = a[19]; a[19] = dpw_rotl(cur, 56); cur = tmp;
        tmp = a[13]; a[13] = dpw_rotl(cur, 8); cur = tmp;
        tmp = a[12]; a[12] = dpw_rotl(cur, 25); cur = tmp;
        tmp = a[2]; a[2] = dpw_rotl(cur, 43); cur = tmp;
        tmp = a[20]; a[20] = dpw_rotl(cur, 62); cur = tmp;
        tmp = a[14]; a[14] = dpw_rotl(cur, 18); cur = tmp;
        tmp = a[22]; a[22] = dpw_rotl(cur, 39); cur = tmp;
        tmp = a[9]; a[9] = dpw_rotl(cur, 61); cur = tmp;
        tmp = a[6]; a[6] = dpw_rotl(cur, 20); cur = tmp;
        tmp = a[1]; a[1] = dpw_rotl(cur, 44); cur = tmp;
        { const ulong r0 = a[0], r1 = a[1], r2 = a[2], r3 = a[3], r4 = a[4];
          a[0] = r0 ^ (~r1 & r2); a[1] = r1 ^ (~r2 & r3); a[2] = r2 ^ (~r3 & r4); a[3] = r3 ^ (~r4 & r0); a[4] = r4 ^ (~r0 & r1); }
        { const ulong r0 = a[5], r1 = a[6], r2 = a[7], r3 = a[8], r4 = a[9];
          a[5] = r0 ^ (~r1 & r2); a[6] = r1 ^ (~r2 & r3); a[7] = r2 ^ (~r3 & r4); a[8] = r3 ^ (~r4 & r0); a[9] = r4 ^ (~r0 & r1); }
        { const ulong r0 = a[10], r1 = a[11], r2 = a[12], r3 = a[13], r4 = a[14];
          a[10] = r0 ^ (~r1 & r2); a[11] = r1 ^ (~r2 & r3); a[12] = r2 ^ (~r3 & r4); a[13] = r3 ^ (~r4 & r0); a[14] = r4 ^ (~r0 & r1); }
        { const ulong r0 = a[15], r1 = a[16], r2 = a[17], r3 = a[18], r4 = a[19];
          a[15] = r0 ^ (~r1 & r2); a[16] = r1 ^ (~r2 & r3); a[17] = r2 ^ (~r3 & r4); a[18] = r3 ^ (~r4 & r0); a[19] = r4 ^ (~r0 & r1); }
        { const ulong r0 = a[20], r1 = a[21], r2 = a[22], r3 = a[23], r4 = a[24];
          a[20] = r0 ^ (~r1 & r2); a[21] = r1 ^ (~r2 & r3); a[22] = r2 ^ (~r3 & r4); a[23] = r3 ^ (~r4 & r0); a[24] = r4 ^ (~r0 & r1); }
        a[0] ^= DPW_RC[rnd];
    }
}

// trit of element e (0..127) of a PTQ1_0 block, in {-1, 0, 1}
inline int dpw_trit(device const uchar * blk, int e) {
    uint b, n;
    if (e < 80) {
        b = blk[e & 15]; n = (uint) e >> 4;
    } else if (e < 120) {
        b = blk[16 + ((e - 80) & 7)]; n = (uint) (e - 80) >> 3;
    } else {
        b = blk[24 + ((e - 120) & 1)]; n = (uint) (e - 120) >> 1;
    }
    const uint pw[5] = {1, 3, 9, 27, 81};
    const uint q = (b * pw[n]) & 255;
    return (int) ((q * 3) >> 8) - 1;
}

inline int dpw_center(uint v, uint p) { return v > p / 2 ? (int) v - (int) p : (int) v; }

// byte b (0..265) of the ticket tail (t, i, l, j, su, sv, 16 x 16 sub-tile)
inline uint dpw_tail_byte(threadgroup const uchar * tile, int b, ulong meta0, uint su, uint sv) {
    if (b < 8) {
        return (uint) (meta0 >> (8 * b)) & 255;
    }
    if (b == 8) {
        return su;
    }
    if (b == 9) {
        return sv;
    }
    const int q = b - 10;
    return tile[(su * DPW_SUB + (q >> 4)) * DPW_R + sv * DPW_SUB + (q & 15)];
}

inline ulong dpw_tail_word(threadgroup const uchar * tile, int b0, ulong meta0, uint su, uint sv) {
    ulong w = 0;
    for (int x = 0; x < 8; ++x) {
        w |= (ulong) dpw_tail_byte(tile, b0 + x, meta0, su, sv) << (8 * x);
    }
    return w;
}

inline ulong dpw_ticket(constant ulong * mid, threadgroup const uchar * tile, ulong meta0, uint su, uint sv) {
    ulong a[25];
    for (int q = 0; q < 25; ++q) {
        a[q] = mid[q];
    }
    a[0] ^= meta0;
    ulong carry = (ulong) su | ((ulong) sv << 8);
    const uint base_row = su * DPW_SUB;
    const uint col_off = sv * DPW_SUB;
    for (uint r = 0; r < 8; ++r) {
        threadgroup const uchar * p = tile + (base_row + r) * DPW_R + col_off;
        ulong v0 = 0, v1 = 0;
        for (int b = 0; b < 8; ++b) {
            v0 |= (ulong) p[b] << (8 * b);
            v1 |= (ulong) p[8 + b] << (8 * b);
        }
        a[1 + 2 * r] ^= carry | (v0 << 16);
        carry = v0 >> 48;
        a[2 + 2 * r] ^= carry | (v1 << 16);
        carry = v1 >> 48;
    }
    dpw_keccak_p12(a);
    for (uint r = 0; r < 8; ++r) {
        threadgroup const uchar * p = tile + (base_row + 8 + r) * DPW_R + col_off;
        ulong v0 = 0, v1 = 0;
        for (int b = 0; b < 8; ++b) {
            v0 |= (ulong) p[b] << (8 * b);
            v1 |= (ulong) p[8 + b] << (8 * b);
        }
        a[2 * r] ^= carry | (v0 << 16);
        carry = v0 >> 48;
        a[1 + 2 * r] ^= carry | (v1 << 16);
        carry = v1 >> 48;
    }
    a[16] ^= carry | (0x13UL << 16) | (0x80UL << 56);
    dpw_keccak_p12(a);
    return a[0];
}

#ifndef DPW_PORTABLE

kernel void dpw_mine(
        constant dpw_args & args [[buffer(0)]],
        device const uchar * a1  [[buffer(1)]],
        device const uchar * pl  [[buffer(2)]],
        device const uchar * wb  [[buffer(3)]],
        device const char  * wq  [[buffer(4)]],
        device const uchar * fr  [[buffer(5)]],
        constant ulong     * mid [[buffer(6)]],
        device uchar       * cout [[buffer(7)]],
        device dpw_best    * bout [[buffer(8)]],
        uint2 tg   [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]],
        uint  lane [[thread_index_in_simdgroup]]) {
    DPW_TG half  sa[DPW_R * DPW_KC];
    DPW_TG half  sb[DPW_KC * DPW_R];
    DPW_TG uchar tile[DPW_R * DPW_R];

    const int j  = tg.x;
    const int i  = tg.y;
    const int K  = args.K;
    const int N  = args.N;
    const int kt = K / DPW_R;
    const uint p = args.p;
    const int sg_r = sg / DPW_SGC;
    const int sg_c = sg % DPW_SGC;
    const bool hash   = (args.flags & DPW_F_HASH) != 0;
    const bool runsum = (args.flags & DPW_F_RUNSUM) != 0;
    const bool has_q  = (args.flags & DPW_F_Q) != 0;
    const int  c_beg  = (args.flags & DPW_F_NOWEIGHT) != 0 ? DPW_R / DPW_KC : 0;
    const int  c_end  = (args.flags & DPW_F_WONLY) != 0 ? DPW_R / DPW_KC : 2 * DPW_R / DPW_KC;
    const int  rows_here = args.M - i * DPW_R < DPW_R ? args.M - i * DPW_R : DPW_R;
    const uint n_sub  = (uint) (rows_here / DPW_SUB) * 8u;

    ushort csum[4][DPW_AB][2];
    for (int a = 0; a < 4; ++a) for (int b = 0; b < DPW_AB; ++b) { csum[a][b][0] = 0; csum[a][b][1] = 0; }

    ulong best = 0xFFFFFFFFFFFFFFFFUL;
    uint  best_l = 0, winners = 0;

    const int lu = tid / (DPW_KC / DPW_LPT);           // A row / weight row in the tile
    const int ld = (tid % (DPW_KC / DPW_LPT)) * DPW_LPT; // depth offset in the chunk
    const int fd = tid / (DPW_R / DPW_LPT);            // F_R depth row in the chunk
    const int fv = (tid % (DPW_R / DPW_LPT)) * DPW_LPT; // F_R column in the tile

    for (int l = 0; l < kt; ++l) {
        simdgroup_float8x8 acc[4][DPW_AB];
        for (int a = 0; a < 4; ++a) for (int b = 0; b < DPW_AB; ++b) acc[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        device const uchar * wblk = wb + ((size_t) (j * DPW_R + lu) * kt + l) * 28;
        const int qv = has_q ? (int) wq[(size_t) (j * DPW_R + lu) * kt + l] : 1;

        for (int c = c_beg; c < c_end; ++c) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (c < DPW_R / DPW_KC) {
                if (lu < rows_here) {
                    device const uchar * src = a1 + (size_t) (i * DPW_R + lu) * K + l * DPW_R + c * DPW_KC + ld;
                    for (int x4 = 0; x4 < DPW_LPT; x4 += 4) {
                        const uchar4 v4 = *((device const uchar4 *) (src + x4));
                        for (int x = 0; x < 4; ++x) sa[lu * DPW_KC + ld + x4 + x] = (half) dpw_center(v4[x], p);
                    }
                } else {
                    for (int x = 0; x < DPW_LPT; ++x) sa[lu * DPW_KC + ld + x] = (half) 0;
                }
                for (int x = 0; x < DPW_LPT; ++x) {
                    sb[(ld + x) * DPW_R + lu] = (half) (dpw_trit(wblk, c * DPW_KC + ld + x) * qv);
                }
            } else {
                const int cc = c - DPW_R / DPW_KC;
                device const uchar * fsrc = fr + (size_t) (cc * DPW_KC + fd) * N + j * DPW_R + fv;
                if (lu < rows_here) {
                    device const uchar * src = pl + (size_t) (i * DPW_R + lu) * K + l * DPW_R + cc * DPW_KC + ld;
                    for (int x4 = 0; x4 < DPW_LPT; x4 += 4) {
                        const uchar4 v4 = *((device const uchar4 *) (src + x4));
                        for (int x = 0; x < 4; ++x) sa[lu * DPW_KC + ld + x4 + x] = (half) dpw_center(v4[x], p);
                    }
                } else {
                    for (int x = 0; x < DPW_LPT; ++x) sa[lu * DPW_KC + ld + x] = (half) 0;
                }
                for (int x4 = 0; x4 < DPW_LPT; x4 += 4) {
                    const uchar4 f4 = *((device const uchar4 *) (fsrc + x4));
                    for (int x = 0; x < 4; ++x) sb[fd * DPW_R + fv + x4 + x] = (half) dpw_center(f4[x], p);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_r * 32 < rows_here) {
                for (int kk = 0; kk < DPW_KC; kk += 8) {
                    simdgroup_half8x8 bf[DPW_AB];
                    for (int b = 0; b < DPW_AB; ++b) simdgroup_load(bf[b], sb + kk * DPW_R + sg_c * DPW_AB * 8 + b * 8, DPW_R);
                    for (int a = 0; a < 4; ++a) {
                        if (sg_r * 32 + a * 8 < rows_here) {
                            simdgroup_half8x8 af;
                            simdgroup_load(af, sa + (sg_r * 32 + a * 8) * DPW_KC + kk, DPW_KC);
                            for (int b = 0; b < DPW_AB; ++b) simdgroup_multiply_accumulate(acc[a][b], af, bf[b], acc[a][b]);
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float * scr = ((threadgroup float *) sa) + sg * 64;
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < DPW_AB; ++b) {
                simdgroup_store(acc[a][b], scr, 8);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int e = 0; e < 2; ++e) {
                    const int idx = lane * 2 + e;
                    int m = ((int) scr[idx]) % (int) p;
                    m = m < 0 ? m + (int) p : m;
                    uint s = csum[a][b][e] + (uint) m;
                    s = s >= p ? s - p : s;
                    csum[a][b][e] = (ushort) s;
                    const int u = sg_r * 32 + a * 8 + idx / 8;
                    const int v = sg_c * DPW_AB * 8 + b * 8 + idx % 8;
                    tile[u * DPW_R + v] = (uchar) (runsum ? s : (uint) m);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (hash && tid < n_sub) {
            const uint su = tid / 8, sv = tid % 8;
            const ulong meta0 = (ulong) (uint) args.t | ((ulong) (uint) i << 16) | ((ulong) (uint) l << 32) | ((ulong) (uint) j << 48);
            const ulong z = dpw_ticket(mid, tile, meta0, su, sv);
            winners += z < args.target ? 1 : 0;
            if (z < best) {
                best = z;
                best_l = (uint) l;
            }
        }
    }

    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < DPW_AB; ++b) {
            for (int e = 0; e < 2; ++e) {
                const int idx = lane * 2 + e;
                const int row = i * DPW_R + sg_r * 32 + a * 8 + idx / 8;
                if (row < args.n_out) {
                    cout[(size_t) row * N + j * DPW_R + sg_c * DPW_AB * 8 + b * 8 + idx % 8] = (uchar) csum[a][b][e];
                }
            }
        }
    }

    threadgroup ulong * rb = (threadgroup ulong *) sb;
    threadgroup uint  * rl = (threadgroup uint  *) (rb + 64);
    threadgroup uint  * rw = rl + 64;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < n_sub) {
        rb[tid] = best;
        rl[tid] = best_l;
        rw[tid] = winners;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        dpw_best o;
        o.best = 0xFFFFFFFFFFFFFFFFUL;
        o.winners = 0;
        o.l = 0;
        o.s = 0;
        for (uint s = 0; s < n_sub; ++s) {
            o.winners += rw[s];
            if (rb[s] < o.best || (rb[s] == o.best && rl[s] < o.l)) {
                o.best = rb[s];
                o.l = rl[s];
                o.s = s;
            }
        }
        o.subtiles = hash ? (uint) (n_sub * (uint) kt) : 0;
        o.pad0 = 0;
        o.pad1 = 0;
        bout[tg.y * (N / DPW_R) + tg.x] = o;
    }
}

#ifdef __METAL_VERSION__
struct dpw_lift_args {
    uint rows, K, N, kt, has_q, pad0, pad1, pad2;
};

kernel void dpw_lift(
        constant dpw_lift_args & args [[buffer(0)]],
        device const char  * a   [[buffer(1)]],
        device const uchar * wb  [[buffer(2)]],
        device const char  * wq  [[buffer(3)]],
        device int         * out [[buffer(4)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint  tid [[thread_index_in_threadgroup]]) {
    threadgroup char sa[16 * 32];
    threadgroup char sb[32 * 128];
    const uint j = tg.x, i = tg.y;
    const uint tx = tid & 15u, ty = tid >> 4;
    const uint K = args.K, N = args.N, kt = args.kt;
    const bool has_q = args.has_q != 0u;
    const uint row_base = i * 16u;

    int tot[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint l = 0; l < kt; ++l) {
        int slab[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint c = 0; c < 4u; ++c) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 128u) {
                const uint k4 = tid & 7u, rloc = tid >> 3;
                const uint grow = row_base + rloc;
                for (uint b = 0; b < 4u; ++b) {
                    sa[(c * 0u + k4 * 4u + b) * 16u + rloc] = grow < args.rows ? a[(size_t) grow * K + l * 128u + c * 32u + k4 * 4u + b] : 0;
                }
            }
            const uint col = tid & 127u;
            const uint gcol = j * 128u + col;
            device const uchar * blk = wb + ((size_t) gcol * kt + l) * 28u;
            const uint kk0 = (tid >> 7) * 16u;
            for (uint kk = 0; kk < 16u; ++kk) {
                sb[(kk0 + kk) * 128u + col] = gcol < N ? (char) dpw_trit(blk, (int) (c * 32u + kk0 + kk)) : 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0; kk < 32u; ++kk) {
                const int av = (int) sa[kk * 16u + ty];
                for (int y = 0; y < 8; ++y) {
                    const uint col_loc = 64u * (uint) (y >> 2) + 4u * tx + (uint) (y & 3);
                    slab[y] += av * (int) sb[kk * 128u + col_loc];
                }
            }
        }
        if (has_q) {
            for (int y = 0; y < 8; ++y) {
                const uint gcol = j * 128u + 64u * (uint) (y >> 2) + 4u * tx + (uint) (y & 3);
                if (gcol < N) {
                    tot[y] += slab[y] * (int) wq[(size_t) gcol * kt + l];
                }
            }
        } else {
            for (int y = 0; y < 8; ++y) tot[y] += slab[y];
        }
    }
    const uint grow = row_base + ty;
    if (grow < args.rows) {
        for (int y = 0; y < 8; ++y) {
            const uint gcol = j * 128u + 64u * (uint) (y >> 2) + 4u * tx + (uint) (y & 3);
            if (gcol < N) out[(size_t) grow * N + gcol] = tot[y];
        }
    }
}

struct dpw_settle_args {
    uint K, N, kt, nprobe, has_q, has_m61, chunk_rows, n_chunks;
};

constant ulong MSL_P61 = (1UL << 61) - (1UL << 54) + 1UL;
constant ulong MSL_M61 = (1UL << 61) - 1UL;
inline ulong msl_add_p61(ulong a, ulong b) { ulong s = a + b; return s >= MSL_P61 ? s - MSL_P61 : s; }
inline ulong msl_sub_p61(ulong a, ulong b) { return a >= b ? a - b : a + MSL_P61 - b; }
inline ulong msl_add_m61(ulong a, ulong b) { ulong s = a + b; return s >= MSL_M61 ? s - MSL_M61 : s; }
inline ulong msl_sub_m61(ulong a, ulong b) { return a >= b ? a - b : a + MSL_M61 - b; }
inline ulong msl_mul_p61_small(ulong v, uint qa) {
    const ulong plo = (v & 0xFFFFFFFFUL) * (ulong) qa;
    const ulong phi = (v >> 32) * (ulong) qa + (plo >> 32);
    const ulong top = phi >> 29;
    const ulong low = ((phi & 0x1FFFFFFFUL) << 32) | (plo & 0xFFFFFFFFUL);
    ulong res = low + (top << 54) - top;
    if (res >= MSL_P61) res -= MSL_P61;
    if (res >= MSL_P61) res -= MSL_P61;
    return res;
}
inline ulong msl_mul_m61_small(ulong v, uint qa) {
    const ulong plo = (v & 0xFFFFFFFFUL) * (ulong) qa;
    const ulong phi = (v >> 32) * (ulong) qa + (plo >> 32);
    const ulong top = phi >> 29;
    const ulong low = ((phi & 0x1FFFFFFFUL) << 32) | (plo & 0xFFFFFFFFUL);
    ulong res = low + top;
    if (res >= MSL_M61) res -= MSL_M61;
    if (res >= MSL_M61) res -= MSL_M61;
    return res;
}

kernel void dpw_settle_probe(
        constant dpw_settle_args & args [[buffer(0)]],
        device const uchar * wb    [[buffer(1)]],
        device const char  * wq    [[buffer(2)]],
        device const ulong * vp    [[buffer(3)]],
        device const ulong * vm    [[buffer(4)]],
        device ulong       * out_p [[buffer(5)]],
        device ulong       * out_m [[buffer(6)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint  e   [[thread_index_in_threadgroup]]) {
    threadgroup uchar s_wb[8 * 28];
    threadgroup int   s_sgn[8];
    threadgroup ulong s_vp[8 * 3];
    threadgroup ulong s_vm[8 * 3];
    const uint l = tg.x, chunk = tg.y;
    const uint K = args.K, N = args.N, kt = args.kt, nprobe = args.nprobe;
    const bool has_q = args.has_q != 0u, has_m61 = args.has_m61 != 0u;
    const uint r0 = chunk * args.chunk_rows;
    const uint r1 = min(N, r0 + args.chunk_rows);

    const uint pw_tbl[5] = {1u, 3u, 9u, 27u, 81u};
    uint bo, dig;
    if (e < 80u) { bo = e & 15u; dig = e >> 4; }
    else if (e < 120u) { bo = 16u + ((e - 80u) & 7u); dig = (e - 80u) >> 3; }
    else { bo = 24u + ((e - 120u) & 1u); dig = (e - 120u) >> 1; }
    const uint pw = pw_tbl[dig];

    ulong acc_p[3] = {0, 0, 0}, acc_m[3] = {0, 0, 0};
    for (uint rb = r0; rb < r1; rb += 8u) {
        const uint cnt = min(8u, r1 - rb);
        for (uint b = 0; b < cnt; ++b) {
            if (e < 28u) s_wb[b * 28u + e] = wb[((size_t) (rb + b) * kt + l) * 28u + e];
        }
        if (e < cnt) {
            const uint row = rb + e;
            const int qv = has_q ? (int) wq[(size_t) row * kt + l] : 1;
            s_sgn[e] = qv < 0 ? -1 : (qv > 0 ? 1 : 0);
            const uint qa = (uint) (qv < 0 ? -qv : qv);
            for (uint s = 0; s < nprobe; ++s) {
                s_vp[e * 3u + s] = msl_mul_p61_small(vp[(size_t) row * 4u + s], qa);
                if (has_m61) s_vm[e * 3u + s] = msl_mul_m61_small(vm[(size_t) row * 4u + s], qa);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = 0; b < cnt; ++b) {
            const int sgn = s_sgn[b];
            if (sgn == 0) continue;
            const uint bv = (uint) s_wb[b * 28u + bo];
            const int tr = (int) ((((bv * pw) & 255u) * 3u) >> 8) - 1;
            const int ts = tr * sgn;
            if (ts > 0) {
                for (uint s = 0; s < nprobe; ++s) {
                    acc_p[s] = msl_add_p61(acc_p[s], s_vp[b * 3u + s]);
                    if (has_m61) acc_m[s] = msl_add_m61(acc_m[s], s_vm[b * 3u + s]);
                }
            } else if (ts < 0) {
                for (uint s = 0; s < nprobe; ++s) {
                    acc_p[s] = msl_sub_p61(acc_p[s], s_vp[b * 3u + s]);
                    if (has_m61) acc_m[s] = msl_sub_m61(acc_m[s], s_vm[b * 3u + s]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const size_t oi = ((size_t) chunk * K + (size_t) l * 128u + e) * 4u;
    for (uint s = 0; s < nprobe; ++s) {
        out_p[oi + s] = acc_p[s];
        if (has_m61) out_m[oi + s] = acc_m[s];
    }
}
#endif

#endif
