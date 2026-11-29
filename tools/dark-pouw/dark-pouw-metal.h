// Metal host driver for the dpw_mine kernel (dark-pouw.metal)
#pragma once

#include "dark-pouw.h"

#include <string>
#include <vector>

namespace dpw {

struct gpu_ctx;
struct gpu_weight;

// nullptr when Metal or the kernel library is not available; err says why
gpu_ctx * gpu_init(std::string & err);
void gpu_free(gpu_ctx * ctx);
std::string gpu_desc(const gpu_ctx * ctx);

gpu_weight * gpu_weight_upload(gpu_ctx * ctx, const tern_weight & w);
void gpu_weight_free(gpu_weight * gw);

enum gpu_flags { GPU_HASH = 1, GPU_RUNSUM = 2, GPU_NOWEIGHT = 8 };

struct gpu_run {
    double gpu_ms  = 0; // kernel time from the command buffer
    double wall_ms = 0; // upload + kernel + readback
};

// One plane: a1, pl are M x K, fr is R x N. With GPU_NOWEIGHT only pl * F_R is mined (stacked-H cheater, pl = H stack).
bool gpu_mine_plane(gpu_ctx * ctx, gpu_weight * gw, int64_t m, int64_t k, int64_t n, int t, const header & h,
                    const uint8_t * a1, const uint8_t * pl, const uint8_t * fr, uint64_t target, int flags, int64_t n_out,
                    std::vector<uint8_t> & c_prime, mine_stats & st, std::vector<mine_stats> * per_tile, gpu_run & run, std::string & err);

} // namespace dpw
