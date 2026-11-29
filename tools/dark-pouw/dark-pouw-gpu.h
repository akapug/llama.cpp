// GPU host driver for the dpw_mine kernel: Metal (dark-pouw-metal.mm, dark-pouw.metal) or Vulkan
// (dark-pouw-vulkan.cpp, dpw_mine.comp). One backend is compiled in; DPW_HAVE_GPU is set when one is.
#pragma once

#include "dark-pouw.h"

#include <string>
#include <vector>

namespace dpw {

struct gpu_ctx;
struct gpu_weight;

// nullptr when the GPU or the kernel is not available; err says why
gpu_ctx * gpu_init(std::string & err);
void gpu_free(gpu_ctx * ctx);
std::string gpu_desc(const gpu_ctx * ctx);
// Job row counts the kernel accepts are multiples of this: R for the Metal kernel (full row tiles only), SUB for the
// Vulkan kernel (short last row tile, TM = 16 / 32 / 64 variants).
int gpu_row_multiple(const gpu_ctx * ctx);

gpu_weight * gpu_weight_upload(gpu_ctx * ctx, const tern_weight & w);
void gpu_weight_free(gpu_weight * gw);

// GPU_WONLY: the plain product a1 W mod p (W half of every slab only, no hashing; pl and fr are not read) for the
// miner's denoise term (A' - A) W.
enum gpu_flags { GPU_HASH = 1, GPU_RUNSUM = 2, GPU_NOWEIGHT = 8, GPU_WONLY = 16 };

struct gpu_run {
    double gpu_ms  = 0; // kernel time from the command buffer
    double wall_ms = 0; // upload + kernel + readback
};

// One plane: a1, pl are M x K, fr is R x N. With GPU_NOWEIGHT only pl * F_R is mined (stacked-H cheater, pl = H stack).
bool gpu_mine_plane(gpu_ctx * ctx, gpu_weight * gw, int64_t m, int64_t k, int64_t n, int t, const header & h,
                    const uint8_t * a1, const uint8_t * pl, const uint8_t * fr, uint64_t target, int flags, int64_t n_out,
                    std::vector<uint8_t> & c_prime, mine_stats & st, std::vector<mine_stats> * per_tile, gpu_run & run, std::string & err);

// Asynchronous form (gpu_async true): begin uploads and submits plane t on slot 0 or 1 and returns; end waits for that
// slot and returns what gpu_mine_plane would. Lets the host prepare the next plane while one mines. Metal: synchronous
// only (gpu_async false; begin/end refuse).
bool gpu_async(const gpu_ctx * ctx);
bool gpu_mine_plane_begin(gpu_ctx * ctx, int slot, gpu_weight * gw, int64_t m, int64_t k, int64_t n, int t, const header & h,
                          const uint8_t * a1, const uint8_t * pl, const uint8_t * fr, uint64_t target, int flags, int64_t n_out, std::string & err);
bool gpu_mine_plane_end(gpu_ctx * ctx, int slot, std::vector<uint8_t> & c_prime, mine_stats & st, std::vector<mine_stats> * per_tile, gpu_run & run,
                        std::string & err);

} // namespace dpw
