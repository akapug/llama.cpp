// Compiles the portable part of dark-pouw.metal as C++ and checks it against the CPU reference.
#include "dark-pouw.h"
#include "ggml.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace msl {
typedef uint64_t ulong;
typedef uint32_t uint;
typedef uint8_t  uchar;
typedef uint16_t ushort;
#define DPW_PORTABLE
#define constant const
#define device
#define threadgroup
#define thread
#include "dark-pouw.metal"
#undef constant
#undef device
#undef threadgroup
#undef thread
}

int main() {
    using namespace dpw;
    int fails = 0;
    // trits: random PTQ1_0 blocks
    std::vector<float> src(64 * R);
    uint64_t s = 12345;
    for (auto & v : src) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; v = (float) ((int) (s % 3) - 1); }
    std::vector<uint8_t> blk(64 * PTQ1_BLOCK_BYTES);
    ggml_quantize_chunk(GGML_TYPE_PTQ1_0, src.data(), blk.data(), 0, 64, R, nullptr);
    for (int b = 0; b < 64; ++b) {
        int8_t ref[R];
        ptq1_0_decode_trits(&blk[b * PTQ1_BLOCK_BYTES], ref);
        for (int e = 0; e < R; ++e) {
            if (msl::dpw_trit(&blk[b * PTQ1_BLOCK_BYTES], e) != ref[e] || ref[e] != (int) src[b * R + e]) { fails++; }
        }
    }
    printf("[%s] dpw_trit == reference decode\n", fails ? "FAIL" : "ok");

    // tickets
    header h;
    for (int q = 0; q < 32; ++q) { h.sigma[q] = (uint8_t) (q * 7 + 1); h.root[q] = (uint8_t) (255 - q); }
    h.eta = 0x0123456789ULL;
    uint64_t mid[25];
    h.ticket_midstate(mid);
    std::vector<uint8_t> tile(R * R);
    for (auto & v : tile) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; v = (uint8_t) (s % 251); }
    int tf = 0;
    for (int su = 0; su < 8; ++su) for (int sv = 0; sv < 8; ++sv) {
        const int t = 3, i = 7, l = 135, j = 1000;
        uint8_t sub[256];
        for (int r = 0; r < SUB; ++r) memcpy(sub + r * SUB, &tile[(su * SUB + r) * R + sv * SUB], SUB);
        const uint64_t ref = single_ticket(h, t, i, l, j, su, sv, sub);
        const uint64_t meta0 = (uint64_t) t | ((uint64_t) i << 16) | ((uint64_t) l << 32) | ((uint64_t) j << 48);
        const uint64_t got = msl::dpw_ticket(mid, tile.data(), meta0, su, sv);
        tf += ref != got;
    }
    printf("[%s] dpw_ticket == single_ticket (64 sub-tiles)\n", tf ? "FAIL" : "ok");
    fails += tf;
    return fails ? 1 : 0;
}
