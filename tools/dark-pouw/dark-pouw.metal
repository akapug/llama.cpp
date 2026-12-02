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

inline uint2 dpw_matrix_lane(uint lane) {
    return uint2(((lane / 4) & 2) * 2 + (lane % 2) * 2, ((lane / 4) & 4) + ((lane / 2) % 4));
}

kernel void dpw_lift(
        constant dpw_lift_args & args [[buffer(0)]],
        device const char  * a   [[buffer(1)]],
        device const uchar * wb  [[buffer(2)]],
        device const char  * wq  [[buffer(3)]],
        device int         * out [[buffer(4)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint  tid [[thread_index_in_threadgroup]]) {
    const uint2 lane = dpw_matrix_lane(tid % 32);
    const uint row = tg.y * 16 + lane.y, col = tg.x * 128 + (tid / 32) * 16 + lane.x;
    int total[2][2][2] = {};
    for (uint l = 0; l < args.kt; ++l) {
        simdgroup_float8x8 acc[2][2];
        for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0);
        // Each 128-wide slab fits exactly in FP32. Accumulate the slabs as signed integers.
        for (uint z = 0; z < 128; z += 8) {
            simdgroup_half8x8 left[2], right[2];
            for (uint i = 0; i < 2; ++i) {
                const uint r = row + 8 * i;
                for (uint e = 0; e < 2; ++e)
                    left[i].thread_elements()[e] = r < args.rows ? half(a[size_t(r) * args.K + l * 128 + z + lane.x + e]) : half(0);
            }
            for (uint j = 0; j < 2; ++j) for (uint e = 0; e < 2; ++e) {
                const uint c = col + 8 * j + e;
                const size_t block = size_t(c) * args.kt + l;
                right[j].thread_elements()[e] = c < args.N ? half(dpw_trit(wb + block * 28, z + lane.y) * (args.has_q ? wq[block] : 1)) : half(0);
            }
            for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 2; ++j)
                simdgroup_multiply_accumulate(acc[i][j], left[i], right[j], acc[i][j]);
        }
        for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 2; ++j) for (uint e = 0; e < 2; ++e)
            total[i][j][e] += int(acc[i][j].thread_elements()[e]);
    }
    for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 2; ++j) for (uint e = 0; e < 2; ++e) {
        const uint r = row + 8 * i, c = col + 8 * j + e;
        if (r < args.rows && c < args.N) out[size_t(r) * args.N + c] = total[i][j][e];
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

#ifdef __METAL_VERSION__
// Exact single-plane M31 (p = 2^31 - 1) LPN-PoUW kernels:
//   - lpn_pouw_t16 / lpn_pouw_t64: tiled 3-limb balanced base-1024 fused miner + Keccak-p12
//   - lpn_m31_gemm: 64x64 exact M31 matrix multiply (with fused +X or in-place C -= A*B)
//   - lpn_sparse_add / lpn_probe_dots / lpn_sparse_corr: GPU LPN mask + sparse-parity correction
//   - lpn_slab_gemm / lpn_sum_slabs / lpn_sub_rows: GPU slab preparation & denoise helpers

inline uint lpn_fold(ulong x) {
    const uint p = 0x7fffffffu;
    x = (x & p) + (x >> 31);
    uint r = uint((x & p) + (x >> 31));
    return r >= p ? r - p : r;
}

inline uint lpn_fold_i64(long x) {
    const ulong u = x < 0L ? ulong(-x) : ulong(x);
    const uint r = lpn_fold(u);
    return (x < 0L && r != 0u) ? (0x7fffffffu - r) : r;
}

inline uint lpn_add31(uint a, uint b) {
    const uint s = a + b;
    return s >= 0x7fffffffu ? s - 0x7fffffffu : s;
}

inline uint lpn_sub31(uint a, uint b) {
    return a >= b ? a - b : 0x7fffffffu - b + a;
}

inline uint lpn_signed31(int x) {
    return x < 0 ? 0x7fffffffu + uint(x) : uint(x);
}

// Balanced (10, 10, 11)-bit split of v in [0, M31):
//   v == d0 + 2^10 d1 + 2^20 d2 (mod M31), d0,d1 in [-512, 511], d2 in [-1024, 1024].
// Every integer in [-2048, 2048] is exact in IEEE-754 half, and every 16-depth diagonal sum
// has sum(|term|) <= 2^24 so FP32 accumulation is bit-exact for any operand ordering.
inline half3 lpn_split3(uint v) {
    const int x = v > 0x3fffffffu ? int(v) - int(0x7fffffffu) : int(v);
    const int d0 = ((x + 512) & 1023) - 512;
    const int r1 = (x - d0) >> 10;
    const int d1 = ((r1 + 512) & 1023) - 512;
    const int d2 = (r1 - d1) >> 10;
    return half3(half(d0), half(d1), half(d2));
}

constant ushort lpn_rho[32] = {0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14};
constant ushort lpn_pi[32] = {0, 6, 12, 18, 24, 3, 9, 10, 16, 22, 1, 7, 13, 19, 20, 4, 5, 11, 17, 23, 2, 8, 14, 15, 21};

// One 32-lane SIMD group holds the 25 Keccak lanes.
inline ulong lpn_shuffle(ulong x, ushort lane) {
    return as_type<ulong>(simd_shuffle(as_type<uint2>(x), lane));
}

inline ulong lpn_ticket_thread(constant ulong * mid, threadgroup const uint * tile, uint sub_row, uint slab, uint sub_col) {
    ulong a[25];
    for (int q = 0; q < 25; ++q) a[q] = mid[q];
    a[0] ^= (ulong(sub_row >> 3) << 16) | (ulong(slab) << 32) | (ulong(sub_col >> 3) << 48);
    ulong carry = ulong(sub_row & 7u) | (ulong(sub_col & 7u) << 8);
    uint idx = 0u;
    for (uint w = 1u; w < 17u; ++w) {
        const uint t0 = tile[idx], t1 = tile[idx + 1u];
        a[w] ^= carry | (ulong(t0) << 16) | (ulong(t1) << 48);
        carry = ulong(t1 >> 16);
        idx += 2u;
    }
    dpw_keccak_p12(a);
    for (uint blk = 1u; blk < 7u; ++blk) {
        for (uint w = 0u; w < 17u; ++w) {
            const uint t0 = tile[idx], t1 = tile[idx + 1u];
            a[w] ^= carry | (ulong(t0) << 16) | (ulong(t1) << 48);
            carry = ulong(t1 >> 16);
            idx += 2u;
        }
        dpw_keccak_p12(a);
    }
    for (uint w = 0u; w < 10u; ++w) {
        const uint t0 = tile[idx], t1 = tile[idx + 1u];
        a[w] ^= carry | (ulong(t0) << 16) | (ulong(t1) << 48);
        carry = ulong(t1 >> 16);
        idx += 2u;
    }
    a[10] ^= carry | (0x13UL << 16);
    a[16] ^= 0x80UL << 56;
    dpw_keccak_p12(a);
    return a[0];
}

// Accumulate 6 exact diagonals of a 16-depth balanced 3-limb M31 product into long total[2][RN][2].
// Loads each A/B limb matrix ONCE per 8-depth step with zero dynamic branches.
template <uint TM, uint RN>
inline void lpn_mma3_chunk(
        threadgroup const half * sa,
        threadgroup const half * sb,
        uint r_base, uint c_base,
        thread long total[2][RN][2]) {
    constexpr uint SA_STRIDE = TM * 16;
    constexpr uint SB_STRIDE = 16 * 64;
    for (uint rm = 0; rm < 2; ++rm) {
        for (uint rn0 = 0; rn0 < RN; rn0 += 2) {
            simdgroup_float8x8 d00[2], d01[2], d02[2], d11[2], d12[2], d22[2];
            for (uint r = 0; r < 2; ++r) {
                d00[r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                d01[r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                d02[r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                d11[r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                d12[r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                d22[r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
            for (uint kk = 0; kk < 16; kk += 8) {
                const uint a_off = (r_base + rm * 8u) * 16u + kk;
                simdgroup_half8x8 af0, af1, af2;
                simdgroup_load(af0, sa + a_off, 16);
                simdgroup_load(af1, sa + SA_STRIDE + a_off, 16);
                simdgroup_load(af2, sa + 2u * SA_STRIDE + a_off, 16);
                for (uint r = 0; r < 2; ++r) {
                    const uint b_off = kk * 64u + c_base + (rn0 + r) * 8u;
                    simdgroup_half8x8 bf0, bf1, bf2;
                    simdgroup_load(bf0, sb + b_off, 64);
                    simdgroup_load(bf1, sb + SB_STRIDE + b_off, 64);
                    simdgroup_load(bf2, sb + 2u * SB_STRIDE + b_off, 64);
                    simdgroup_multiply_accumulate(d00[r], af0, bf0, d00[r]);
                    simdgroup_multiply_accumulate(d01[r], af0, bf1, d01[r]);
                    simdgroup_multiply_accumulate(d01[r], af1, bf0, d01[r]);
                    simdgroup_multiply_accumulate(d02[r], af0, bf2, d02[r]);
                    simdgroup_multiply_accumulate(d02[r], af2, bf0, d02[r]);
                    simdgroup_multiply_accumulate(d11[r], af1, bf1, d11[r]);
                    simdgroup_multiply_accumulate(d12[r], af1, bf2, d12[r]);
                    simdgroup_multiply_accumulate(d12[r], af2, bf1, d12[r]);
                    simdgroup_multiply_accumulate(d22[r], af2, bf2, d22[r]);
                }
            }
            for (uint r = 0; r < 2; ++r) {
                for (uint e = 0; e < 2; ++e) {
                    total[rm][rn0 + r][e] += long(d00[r].thread_elements()[e])
                                           + long(d22[r].thread_elements()[e]) * 512L
                                           + long(d01[r].thread_elements()[e]) * 1024L
                                           + (long(d02[r].thread_elements()[e]) + long(d11[r].thread_elements()[e])) * 1048576L
                                           + long(d12[r].thread_elements()[e]) * 1073741824L;
                }
            }
        }
    }
}

template <uint TM, uint NT, uint SG_R, uint SG_C, uint RN>
inline void lpn_pouw_tiled_impl(
        constant dpw_args & args,
        device const uint * a1,
        device const uint * pl,
        device const uchar * wb,
        device const char * wq,
        device const uint * fr,
        constant ulong * mid,
        device uint * out,
        device dpw_best * stats,
        threadgroup uint * scratch,
        uint origin,
        uint2 group,
        uint tid) {
    // Shared scratch holds either (sa[3][TM*16] + sb[3][16*64]) half or tile[(TM/16)*4*256] uint.
    // TM=64: max(12 KiB, 16 KiB) = 16 KiB; TM=16: max(7.5 KiB, 4 KiB) = 7.5 KiB.
    threadgroup half * sa = (threadgroup half *) scratch;
    threadgroup half * sb = sa + 3 * TM * 16;

    const uint n_col_tiles = uint(args.N) / 64u;
    const uint index = group.x + origin;
    const uint gx = index % n_col_tiles;
    const uint gy = index / n_col_tiles;
    const uint tg_row = gy * TM;
    const uint tg_col = gx * 64u;
    const uint rows_here = min(TM, uint(args.M) - tg_row);
    const uint n_su_here = rows_here / 16u;
    const uint kt = uint(args.K) / 128u;
    const bool wonly = (args.flags & DPW_F_WONLY) != 0;
    const bool do_hash = (args.flags & DPW_F_HASH) != 0;
    const bool has_q = (args.flags & DPW_F_Q) != 0;

    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    const uint sg_r = sg / SG_C;
    const uint sg_c = sg % SG_C;
    const uint r_base = sg_r * 16u;
    const uint c_base = sg_c * (RN * 8u);
    const uint2 coord = dpw_matrix_lane(lane);

    uint csum[2][RN][2];
    for (uint rm = 0; rm < 2; ++rm)
        for (uint rn = 0; rn < RN; ++rn)
            for (uint e = 0; e < 2; ++e)
                csum[rm][rn][e] = 0u;

    constexpr uint NSUBS = (TM / 16u) * 4u;
    ulong best_t = ~0ul;
    uint  best_l_t = 0u;
    uint  win_t = 0u;

    const uint w_col_loc = tid & 63u;
    const uint w_k_grp = tid >> 6; // 0..3 for NT=256, 0..1 for NT=128
    constexpr uint W_K_STEP = 16u / (NT / 64u);

    for (uint l = 0; l < kt; ++l) {
        long total[2][RN][2];
        for (uint rm = 0; rm < 2; ++rm)
            for (uint rn = 0; rn < RN; ++rn)
                for (uint e = 0; e < 2; ++e)
                    total[rm][rn][e] = 0L;

        // Half 1: A'_l * W_l (3 balanced limbs x signed PTQ1_0 trits * q)
        const size_t w_idx = size_t(tg_col + w_col_loc) * kt + l;
        device const uchar * wblk = wb + w_idx * 28;
        const int qv = has_q ? int(wq[w_idx]) : 1;
        for (uint z = 0; z < 128u; z += 16u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < TM * 16u; idx += NT) {
                const uint r_loc = idx >> 4;
                const uint k_loc = idx & 15u;
                const uint v = r_loc < rows_here ? a1[size_t(tg_row + r_loc) * uint(args.K) + l * 128u + z + k_loc] : 0u;
                const half3 h3 = lpn_split3(v);
                sa[idx] = h3.x;
                sa[TM * 16u + idx] = h3.y;
                sa[2u * TM * 16u + idx] = h3.z;
            }
            for (uint kk = 0; kk < W_K_STEP; ++kk) {
                const uint k_loc = w_k_grp * W_K_STEP + kk;
                sb[k_loc * 64u + w_col_loc] = half(dpw_trit(wblk, int(z + k_loc)) * qv);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const long w_sc[3] = {1L, 1024L, 1048576L};
            for (uint limb = 0; limb < 3; ++limb) {
                simdgroup_float8x8 acc[2][RN];
                for (uint rm = 0; rm < 2; ++rm)
                    for (uint rn = 0; rn < RN; ++rn)
                        acc[rm][rn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                threadgroup const half * pa = sa + limb * (TM * 16u);
                for (uint kk = 0; kk < 16u; kk += 8u) {
                    simdgroup_half8x8 bf[RN];
                    for (uint rn = 0; rn < RN; ++rn)
                        simdgroup_load(bf[rn], sb + kk * 64u + c_base + rn * 8u, 64);
                    for (uint rm = 0; rm < 2; ++rm) {
                        simdgroup_half8x8 af;
                        simdgroup_load(af, pa + (r_base + rm * 8u) * 16u + kk, 16);
                        for (uint rn = 0; rn < RN; ++rn)
                            simdgroup_multiply_accumulate(acc[rm][rn], af, bf[rn], acc[rm][rn]);
                    }
                }
                const long sc = w_sc[limb];
                for (uint rm = 0; rm < 2; ++rm)
                    for (uint rn = 0; rn < RN; ++rn)
                        for (uint e = 0; e < 2; ++e)
                            total[rm][rn][e] += long(acc[rm][rn].thread_elements()[e]) * sc;
            }
        }

        // Half 2: P_l * F_{R,j} (3x3 balanced limbs -> 6 exact diagonals)
        if (!wonly) {
            for (uint z = 0; z < 128u; z += 16u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = tid; idx < TM * 16u; idx += NT) {
                    const uint r_loc = idx >> 4;
                    const uint k_loc = idx & 15u;
                    const uint v = r_loc < rows_here ? pl[size_t(tg_row + r_loc) * uint(args.K) + l * 128u + z + k_loc] : 0u;
                    const half3 h3 = lpn_split3(v);
                    sa[idx] = h3.x;
                    sa[TM * 16u + idx] = h3.y;
                    sa[2u * TM * 16u + idx] = h3.z;
                }
                for (uint idx = tid; idx < 16u * 64u; idx += NT) {
                    const uint k_loc = idx >> 6;
                    const uint c_loc = idx & 63u;
                    const uint v = fr[size_t(z + k_loc) * uint(args.N) + tg_col + c_loc];
                    const half3 h3 = lpn_split3(v);
                    sb[idx] = h3.x;
                    sb[16u * 64u + idx] = h3.y;
                    sb[2u * 16u * 64u + idx] = h3.z;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                lpn_mma3_chunk<TM, RN>(sa, sb, r_base, c_base, total);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint rm = 0; rm < 2; ++rm) {
            const uint r_tg = r_base + rm * 8u + coord.y;
            const uint su_loc = r_tg >> 4;
            const uint r_sub = r_tg & 15u;
            for (uint rn = 0; rn < RN; ++rn) {
                for (uint e = 0; e < 2; ++e) {
                    const uint v = lpn_fold_i64(total[rm][rn][e]);
                    csum[rm][rn][e] = lpn_add31(csum[rm][rn][e], v);
                    if (do_hash) {
                        const uint c_tg = c_base + rn * 8u + coord.x + e;
                        const uint sv_loc = c_tg >> 4;
                        const uint c_sub = c_tg & 15u;
                        scratch[(su_loc * 4u + sv_loc) * 256u + r_sub * 16u + c_sub] = v;
                    }
                }
            }
        }
        if (do_hash) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < NSUBS) {
                const uint su_loc = tid >> 2;
                const uint sv_loc = tid & 3u;
                if (su_loc < n_su_here) {
                    const uint sub_row = (tg_row >> 4) + su_loc;
                    const uint sub_col = (tg_col >> 4) + sv_loc;
                    const ulong tk = lpn_ticket_thread(mid, scratch + tid * 256u, sub_row, l, sub_col);
                    win_t += tk < args.target ? 1u : 0u;
                    if (tk < best_t) {
                        best_t = tk;
                        best_l_t = l;
                    }
                }
            }
        }
    }

    for (uint rm = 0; rm < 2; ++rm) {
        const uint row = tg_row + r_base + rm * 8u + coord.y;
        if (row < uint(args.n_out)) {
            for (uint rn = 0; rn < RN; ++rn) {
                const uint col = tg_col + c_base + rn * 8u + coord.x;
                out[size_t(row) * uint(args.N) + col] = csum[rm][rn][0];
                out[size_t(row) * uint(args.N) + col + 1u] = csum[rm][rn][1];
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup ulong * rb = (threadgroup ulong *) scratch;
    threadgroup uint  * rl = (threadgroup uint *) (rb + NSUBS);
    threadgroup uint  * rw = rl + NSUBS;
    if (tid < NSUBS) {
        rb[tid] = best_t;
        rl[tid] = best_l_t;
        rw[tid] = win_t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        dpw_best o;
        o.best = ~0ul;
        o.winners = 0u;
        o.l = 0u;
        o.s = 0u;
        for (uint sub_id = 0; sub_id < NSUBS; ++sub_id) {
            const uint su_loc = sub_id >> 2;
            const uint sv_loc = sub_id & 3u;
            if (su_loc < n_su_here) {
                o.winners += rw[sub_id];
                if (rb[sub_id] < o.best || (rb[sub_id] == o.best && rl[sub_id] < o.l)) {
                    o.best = rb[sub_id];
                    o.l = rl[sub_id];
                    const uint su = ((tg_row >> 4) + su_loc) & 7u;
                    const uint sv = ((tg_col >> 4) + sv_loc) & 7u;
                    o.s = su * 8u + sv;
                }
            }
        }
        o.subtiles = do_hash ? n_su_here * 4u * kt : 0u;
        o.pad0 = tg_row >> 7; // bi
        o.pad1 = tg_col >> 7; // bj
        stats[index] = o;
    }
}

kernel void lpn_pouw_t16(
        constant dpw_args & args [[buffer(0)]], device const uint * a1 [[buffer(1)]],
        device const uint * pl [[buffer(2)]], device const uchar * wb [[buffer(3)]],
        device const char * wq [[buffer(4)]], device const uint * fr [[buffer(5)]],
        constant ulong * mid [[buffer(6)]], device uint * out [[buffer(7)]],
        device dpw_best * stats [[buffer(8)]], constant uint & origin [[buffer(9)]],
        uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint scratch[2048];
    lpn_pouw_tiled_impl<16, 128, 1, 4, 2>(args, a1, pl, wb, wq, fr, mid, out, stats, scratch, origin, group, tid);
}

kernel void lpn_pouw_t64(
        constant dpw_args & args [[buffer(0)]], device const uint * a1 [[buffer(1)]],
        device const uint * pl [[buffer(2)]], device const uchar * wb [[buffer(3)]],
        device const char * wq [[buffer(4)]], device const uint * fr [[buffer(5)]],
        constant ulong * mid [[buffer(6)]], device uint * out [[buffer(7)]],
        device dpw_best * stats [[buffer(8)]], constant uint & origin [[buffer(9)]],
        uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint scratch[4096];
    lpn_pouw_tiled_impl<64, 256, 4, 2, 4>(args, a1, pl, wb, wq, fr, mid, out, stats, scratch, origin, group, tid);
}

// General exact M31 matrix product (64x64 tile, 256 threads):
//   mode 0: C = A * B (mod M31)
//   mode 1: C = A * B + signed31(X_i32) (mod M31)
//   mode 2: C = C - A * B (mod M31)
struct lpn_gemm_args {
    uint M, K, N, mode;
};

kernel void lpn_m31_gemm(
        constant lpn_gemm_args & args [[buffer(0)]],
        device const uint * a [[buffer(1)]],
        device const uint * b [[buffer(2)]],
        device const int  * x [[buffer(3)]],
        device uint       * c [[buffer(4)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint  tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[3 * 64 * 16];
    threadgroup half sb[3 * 16 * 64];
    const uint tg_row = tg.y * 64u;
    const uint tg_col = tg.x * 64u;
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    const uint r_base = (sg / 2u) * 16u;
    const uint c_base = (sg % 2u) * 32u;
    const uint2 coord = dpw_matrix_lane(lane);

    long total[2][4][2];
    for (uint rm = 0; rm < 2; ++rm)
        for (uint rn = 0; rn < 4; ++rn)
            for (uint e = 0; e < 2; ++e)
                total[rm][rn][e] = 0L;

    uint chunk_idx = 0u;
    for (uint k0 = 0; k0 < args.K; k0 += 16u, ++chunk_idx) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 64u * 16u; idx += 256u) {
            const uint r_loc = idx >> 4;
            const uint k_loc = idx & 15u;
            const uint gr = tg_row + r_loc;
            const uint gk = k0 + k_loc;
            const uint v = (gr < args.M && gk < args.K) ? a[size_t(gr) * args.K + gk] : 0u;
            const half3 h3 = lpn_split3(v);
            sa[idx] = h3.x;
            sa[64u * 16u + idx] = h3.y;
            sa[2u * 64u * 16u + idx] = h3.z;
        }
        for (uint idx = tid; idx < 16u * 64u; idx += 256u) {
            const uint k_loc = idx >> 6;
            const uint c_loc = idx & 63u;
            const uint gk = k0 + k_loc;
            const uint gc = tg_col + c_loc;
            const uint v = (gk < args.K && gc < args.N) ? b[size_t(gk) * args.N + gc] : 0u;
            const half3 h3 = lpn_split3(v);
            sb[idx] = h3.x;
            sb[16u * 64u + idx] = h3.y;
            sb[2u * 16u * 64u + idx] = h3.z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        lpn_mma3_chunk<64, 4>(sa, sb, r_base, c_base, total);
        if ((chunk_idx & 63u) == 63u) {
            for (uint rm = 0; rm < 2; ++rm)
                for (uint rn = 0; rn < 4; ++rn)
                    for (uint e = 0; e < 2; ++e)
                        total[rm][rn][e] = long(lpn_fold_i64(total[rm][rn][e]));
        }
    }

    for (uint rm = 0; rm < 2; ++rm) {
        const uint row = tg_row + r_base + rm * 8u + coord.y;
        if (row >= args.M) continue;
        for (uint rn = 0; rn < 4; ++rn) {
            for (uint e = 0; e < 2; ++e) {
                const uint col = tg_col + c_base + rn * 8u + coord.x + e;
                if (col >= args.N) continue;
                const size_t oi = size_t(row) * args.N + col;
                uint v = lpn_fold_i64(total[rm][rn][e]);
                if (args.mode == 1u) {
                    v = lpn_add31(v, lpn_signed31(x[oi]));
                } else if (args.mode == 2u) {
                    v = lpn_sub31(c[oi], v);
                }
                c[oi] = v;
            }
        }
    }
}

// Add custodian c's distinct sparse errors into masked[rows x K] (mod M31).
kernel void lpn_sparse_add(
        constant uint4 & args [[buffer(0)]], // x=rows, y=K, z=t_errors, w=custodian_c
        device const uint * err_pos [[buffer(1)]],
        device const uint * err_val [[buffer(2)]],
        device uint       * masked  [[buffer(3)]],
        uint gid [[thread_position_in_grid]]) {
    const uint total = args.x * args.z;
    if (gid >= total) return;
    const uint row = gid / args.z;
    const size_t eidx = size_t(args.w * args.x + row) * args.z + (gid % args.z);
    const size_t dst = size_t(row) * args.y + err_pos[eidx];
    masked[dst] = lpn_add31(masked[dst], err_val[eidx]);
}

// Compute all 12 settlement probe dot products: out[(p * rows + row) * 4 + z] = dot31(masked[row], wprobe[p, z]).
kernel void lpn_probe_dots(
        constant uint4 & args [[buffer(0)]], // x=rows, y=K, z=n_probes (12), w=0
        device const uint * masked [[buffer(1)]],
        device const uint * wprobe [[buffer(2)]],
        device uint       * out    [[buffer(3)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint  tid [[thread_index_in_threadgroup]]) {
    const uint p_idx = tg.x; // 0..11 (p = p_idx / 4, z = p_idx % 4)
    const uint row = tg.y;
    const uint K = args.y;
    ulong sum = 0ul;
    const size_t m_off = size_t(row) * K;
    const size_t w_off = size_t(p_idx) * K;
    for (uint k = tid; k < K; k += 256u) {
        sum += lpn_fold(ulong(masked[m_off + k]) * ulong(wprobe[w_off + k]));
    }
    uint v = lpn_fold(sum);
    threadgroup uint red[8];
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    // Simd reduction of 32 lanes (max sum < 32 * M31 < 2^36)
    ulong sv = ulong(v);
    for (ushort off = 16; off > 0; off >>= 1) {
        sv += lpn_shuffle(sv, ushort((lane + off) & 31u));
    }
    if (lane == 0) red[sg] = lpn_fold(sv);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        ulong tot = 0ul;
        for (uint s = 0; s < 8; ++s) tot += red[s];
        const uint p = p_idx >> 2;
        const uint z = p_idx & 3u;
        out[(size_t(p) * args.x + row) * 4u + z] = lpn_fold(tot);
    }
}

// Weight-stationary decoded-shared-memory sparse-parity correction:
//   corr[row, col] = add31(corr[row, col], sum_s val_s * trit(W[col, pos_s]) * q[col, pos_s/128]).
// Decodes 4 columns x up to 5120 elements (20 KiB int8) once per r_blk rows -> 3-op inner loop.
struct lpn_sparse_corr_args {
    uint total_rows, K, N, kt, t_errors, has_q, r_blk, pad;
};

kernel void lpn_sparse_corr(
        constant lpn_sparse_corr_args & args [[buffer(0)]],
        device const uchar * wb      [[buffer(1)]],
        device const char  * wq      [[buffer(2)]],
        device const uint  * err_pos [[buffer(3)]],
        device const uint  * err_val [[buffer(4)]],
        device uint        * corr    [[buffer(5)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint  tid [[thread_index_in_threadgroup]]) {
    constexpr uint CHUNK_K = 5120u;
    threadgroup char s_w[4 * CHUNK_K];
    const uint col_base = tg.x * 4u;
    const uint row_base = tg.y * args.r_blk;
    const uint col_l = tid & 3u;
    const uint r_l = tid >> 2; // 0..63
    const uint col = col_base + col_l;
    const uint kt = args.kt;
    const uint t_err = args.t_errors;
    const bool has_q = args.has_q != 0u;

    for (uint k0 = 0u; k0 < args.K; k0 += CHUNK_K) {
        const uint chunk_k = min(CHUNK_K, args.K - k0);
        const uint blk0 = k0 >> 7;
        const uint total_w = 4u * chunk_k;
        for (uint idx = tid; idx < total_w; idx += 256u) {
            const uint c = idx / chunk_k;
            const uint rem = idx - c * chunk_k;
            const uint b = rem >> 7;
            const uint e = rem & 127u;
            const size_t w_idx = size_t(col_base + c) * kt + blk0 + b;
            const int qv = has_q ? int(wq[w_idx]) : 1;
            s_w[idx] = char(dpw_trit(wb + w_idx * 28u, int(e)) * qv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k1 = k0 + chunk_k;
        threadgroup const char * sw_col = s_w + col_l * chunk_k;
        for (uint r_off = 0u; r_off < args.r_blk; r_off += 64u) {
            const uint row = row_base + r_off + r_l;
            if (row >= args.total_rows) continue;
            const size_t ebase = size_t(row) * t_err;
            long total = 0L;
            int sum_lo = 0, sum_hi = 0;
            uint count = 0u;
            if (k0 == 0u && k1 == args.K) {
                for (uint s = 0u; s < t_err; ++s) {
                    const int wv = int(sw_col[err_pos[ebase + s]]);
                    const uint val = err_val[ebase + s];
                    sum_lo += int(val & 0x7fffu) * wv;
                    sum_hi += int(val >> 15) * wv;
                    if (++count == 256u) {
                        total += long(sum_lo) + long(sum_hi) * 32768L;
                        sum_lo = 0;
                        sum_hi = 0;
                        count = 0u;
                    }
                }
            } else {
                uint lo = 0u, hi = t_err;
                if (k0 > 0u) {
                    while (lo < hi) {
                        const uint mid = (lo + hi) >> 1;
                        if (err_pos[ebase + mid] < k0) lo = mid + 1u;
                        else hi = mid;
                    }
                }
                for (uint s = lo; s < t_err; ++s) {
                    const uint pos = err_pos[ebase + s];
                    if (pos >= k1) break;
                    const int wv = int(sw_col[pos - k0]);
                    const uint val = err_val[ebase + s];
                    sum_lo += int(val & 0x7fffu) * wv;
                    sum_hi += int(val >> 15) * wv;
                    if (++count == 256u) {
                        total += long(sum_lo) + long(sum_hi) * 32768L;
                        sum_lo = 0;
                        sum_hi = 0;
                        count = 0u;
                    }
                }
            }
            if (count > 0u) {
                total += long(sum_lo) + long(sum_hi) * 32768L;
            }
            const size_t oi = size_t(row) * args.N + col;
            corr[oi] = lpn_add31(corr[oi], lpn_fold_i64(total));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Batched 128-wide slab GEMM for lpn_prepare:
//   add_src == 1: out[row, l*128 + col] = add31(src[row, l*128 + col], (el[row, :] * er_blocks[l, :, col]))
//   add_src == 0: out[row, l*128 + col] = (a1[row, l*128..] * fl_blocks[l, :, col])
struct lpn_slab_args {
    uint M, K, kt, add_src;
};

kernel void lpn_slab_gemm(
        constant lpn_slab_args & args [[buffer(0)]],
        device const uint * left   [[buffer(1)]], // el (M x 128) if add_src else a1 (M x K)
        device const uint * right  [[buffer(2)]], // kt blocks of 128 x 128
        device const uint * src    [[buffer(3)]], // a (M x K) if add_src
        device uint       * out    [[buffer(4)]], // M x K
        uint2 tg  [[threadgroup_position_in_grid]],
        uint  tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[3 * 64 * 16];
    threadgroup half sb[3 * 16 * 64];
    const uint l = tg.x >> 1;
    const uint c_half = (tg.x & 1u) * 64u;
    const uint tg_row = tg.y * 64u;
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    const uint r_base = (sg / 2u) * 16u;
    const uint c_base = (sg % 2u) * 32u;
    const uint2 coord = dpw_matrix_lane(lane);
    const bool add_src = args.add_src != 0u;
    const size_t r_blk_off = size_t(l) * 128u * 128u;

    long total[2][4][2];
    for (uint rm = 0; rm < 2; ++rm)
        for (uint rn = 0; rn < 4; ++rn)
            for (uint e = 0; e < 2; ++e)
                total[rm][rn][e] = 0L;

    for (uint k0 = 0; k0 < 128u; k0 += 16u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 64u * 16u; idx += 256u) {
            const uint r_loc = idx >> 4;
            const uint k_loc = idx & 15u;
            const uint gr = tg_row + r_loc;
            uint v = 0u;
            if (gr < args.M) {
                v = add_src ? left[size_t(gr) * 128u + k0 + k_loc]
                            : left[size_t(gr) * args.K + l * 128u + k0 + k_loc];
            }
            const half3 h3 = lpn_split3(v);
            sa[idx] = h3.x;
            sa[64u * 16u + idx] = h3.y;
            sa[2u * 64u * 16u + idx] = h3.z;
        }
        for (uint idx = tid; idx < 16u * 64u; idx += 256u) {
            const uint k_loc = idx >> 6;
            const uint c_loc = idx & 63u;
            const uint v = right[r_blk_off + size_t(k0 + k_loc) * 128u + c_half + c_loc];
            const half3 h3 = lpn_split3(v);
            sb[idx] = h3.x;
            sb[16u * 64u + idx] = h3.y;
            sb[2u * 16u * 64u + idx] = h3.z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        lpn_mma3_chunk<64, 4>(sa, sb, r_base, c_base, total);
    }

    for (uint rm = 0; rm < 2; ++rm) {
        const uint row = tg_row + r_base + rm * 8u + coord.y;
        if (row >= args.M) continue;
        for (uint rn = 0; rn < 4; ++rn) {
            for (uint e = 0; e < 2; ++e) {
                const uint col = c_half + c_base + rn * 8u + coord.x + e;
                const size_t oi = size_t(row) * args.K + l * 128u + col;
                uint v = lpn_fold_i64(total[rm][rn][e]);
                if (add_src) v = lpn_add31(v, src[oi]);
                out[oi] = v;
            }
        }
    }
}

// Sum K/128 slabs of pl[rows x K] into sp[rows x 128] (mod M31).
kernel void lpn_sum_slabs(
        constant uint4 & args [[buffer(0)]], // x=rows, y=K, z=kt, w=0
        device const uint * pl [[buffer(1)]],
        device uint       * sp [[buffer(2)]],
        uint gid [[thread_position_in_grid]]) {
    const uint total = args.x * 128u;
    if (gid >= total) return;
    const uint row = gid >> 7;
    const uint z = gid & 127u;
    const size_t base = size_t(row) * args.y + z;
    ulong acc = 0ul;
    for (uint l = 0; l < args.z; ++l) {
        acc += pl[base + size_t(l) * 128u];
    }
    sp[gid] = lpn_fold(acc);
}

// Elementwise modular subtraction: out[i] = sub31(a[i], b[i]) (mod M31).
kernel void lpn_sub_rows(
        constant uint4 & args [[buffer(0)]], // x=count, y=0, z=0, w=0
        device const uint * a   [[buffer(1)]],
        device const uint * b   [[buffer(2)]],
        device uint       * out [[buffer(3)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.x) return;
    out[gid] = lpn_sub31(a[gid], b[gid]);
}
#endif
