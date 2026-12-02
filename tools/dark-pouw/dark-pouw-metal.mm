#include "dark-pouw-gpu.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstring>

#include "dark-pouw-metal-src.h"

namespace dpw {

struct gpu_best {
    uint64_t best;
    uint32_t winners;
    uint32_t subtiles;
    uint32_t l;
    uint32_t s;
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(gpu_best) == 32, "gpu_best layout");

struct gpu_args {
    int32_t  M, K, N, n_out;
    uint32_t p;
    int32_t  t;
    int32_t  flags;
    int32_t  pad;
    uint64_t target;
};

struct gpu_ctx {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pso;
    int nt = 0;
    std::string desc;
};

struct gpu_weight {
    id<MTLBuffer> blocks;
    id<MTLBuffer> q;
    bool has_q = false;
    int64_t n = 0, k = 0;
};

static id<MTLComputePipelineState> build_pso(id<MTLDevice> dev, int nt, std::string & err) {
    NSError * e = nil;
    MTLCompileOptions * opt = [MTLCompileOptions new];
    opt.preprocessorMacros = @{@"DPW_NT" : @(nt)};
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:DPW_METAL_SRC] options:opt error:&e];
    if (!lib) {
        err = std::string("library: ") + [[e description] UTF8String];
        return nil;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:@"dpw_mine"];
    if (!fn) {
        err = "no dpw_mine function";
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&e];
    if (!pso) {
        err = std::string("pipeline: ") + [[e description] UTF8String];
        return nil;
    }
    if ((int) pso.maxTotalThreadsPerThreadgroup < nt) {
        err = "pipeline allows only " + std::to_string((int) pso.maxTotalThreadsPerThreadgroup) + " threads per threadgroup";
        return nil;
    }
    return pso;
}

gpu_ctx * gpu_init(std::string & err) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            err = "no Metal device";
            return nullptr;
        }
        gpu_ctx * ctx = new gpu_ctx();
        ctx->dev = dev;
        ctx->queue = [dev newCommandQueue];
        std::string e512, e256;
        ctx->pso = build_pso(dev, 512, e512);
        ctx->nt = 512;
        if (!ctx->pso) {
            ctx->pso = build_pso(dev, 256, e256);
            ctx->nt = 256;
        }
        if (!ctx->pso) {
            err = "512: " + e512 + " | 256: " + e256;
            delete ctx;
            return nullptr;
        }
        ctx->desc = std::string([[dev name] UTF8String]) + ", dpw_mine " + std::to_string(ctx->nt) + " threads/threadgroup";
        return ctx;
    }
}

void gpu_free(gpu_ctx * ctx) { delete ctx; }

std::string gpu_desc(const gpu_ctx * ctx) { return ctx ? ctx->desc : "none"; }

int gpu_row_multiple(const gpu_ctx *) { return SUB; }

bool gpu_async(const gpu_ctx *) { return false; }

bool gpu_mine_plane_begin(gpu_ctx *, int, gpu_weight *, int64_t, int64_t, int64_t, int, const header &, const uint8_t *, const uint8_t *, const uint8_t *,
                          uint64_t, int, int64_t, std::string & err) {
    err = "the Metal driver is synchronous (gpu_async is false)";
    return false;
}

bool gpu_mine_plane_end(gpu_ctx *, int, std::vector<uint8_t> &, mine_stats &, std::vector<mine_stats> *, gpu_run &, std::string & err) {
    err = "the Metal driver is synchronous (gpu_async is false)";
    return false;
}

gpu_weight * gpu_weight_upload(gpu_ctx * ctx, const tern_weight & w) {
    gpu_weight * gw = new gpu_weight();
    gw->n = w.n;
    gw->k = w.k;
    const size_t nb = (size_t) w.n * (w.k / R);
    gw->blocks = [ctx->dev newBufferWithBytes:w.blocks length:nb * PTQ1_BLOCK_BYTES options:MTLResourceStorageModeShared];
    gw->has_q = !w.q.empty();
    if (gw->has_q) {
        gw->q = [ctx->dev newBufferWithBytes:w.q.data() length:nb options:MTLResourceStorageModeShared];
    } else {
        gw->q = [ctx->dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    }
    return gw;
}

void gpu_weight_free(gpu_weight * gw) { delete gw; }

bool gpu_mine_plane(gpu_ctx * ctx, gpu_weight * gw, int64_t m, int64_t k, int64_t n, int t, const header & h,
                    const uint8_t * a1, const uint8_t * pl, const uint8_t * fr, uint64_t target, int flags, int64_t n_out,
                    std::vector<uint8_t> & c_prime, mine_stats & st, std::vector<mine_stats> * per_tile, gpu_run & run, std::string & err) {
    @autoreleasepool {
        const double t0 = now_ms();
        if (m <= 0 || m % SUB || k % R || n % R || (gw && (gw->n != n || gw->k != k))) {
            err = "bad shape";
            return false;
        }
        const int64_t mt = row_tiles(m), nt = n / R;
        id<MTLDevice> dev = ctx->dev;
        const MTLResourceOptions sh = MTLResourceStorageModeShared;
        id<MTLBuffer> b_a1 = [dev newBufferWithBytes:(a1 ? a1 : pl) length:(size_t) (m * k) options:sh];
        id<MTLBuffer> b_pl = pl ? [dev newBufferWithBytes:pl length:(size_t) (m * k) options:sh] : b_a1;
        id<MTLBuffer> b_fr = fr ? [dev newBufferWithBytes:fr length:(size_t) (R * n) options:sh] : [dev newBufferWithLength:16 options:sh];
        uint64_t mid[25];
        h.ticket_midstate(mid);
        id<MTLBuffer> b_mid = [dev newBufferWithBytes:mid length:sizeof(mid) options:sh];
        const int64_t n_out_buf = std::max<int64_t>(n_out, 1);
        id<MTLBuffer> b_c = [dev newBufferWithLength:(size_t) (n_out_buf * n) options:sh];
        id<MTLBuffer> b_best = [dev newBufferWithLength:(size_t) (mt * nt) * sizeof(gpu_best) options:sh];
        id<MTLBuffer> b_wdummy = nil;
        if (!gw) {
            b_wdummy = [dev newBufferWithLength:16 options:sh];
        }

        gpu_args args = {};
        args.M = (int32_t) m; args.K = (int32_t) k; args.N = (int32_t) n; args.n_out = (int32_t) n_out;
        args.p = PRIMES[t];
        args.t = t;
        args.flags = flags | (gw && gw->has_q ? 4 : 0);
        args.target = target;

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:b_a1 offset:0 atIndex:1];
        [enc setBuffer:b_pl offset:0 atIndex:2];
        [enc setBuffer:(gw ? gw->blocks : b_wdummy) offset:0 atIndex:3];
        [enc setBuffer:(gw ? gw->q : b_wdummy) offset:0 atIndex:4];
        [enc setBuffer:b_fr offset:0 atIndex:5];
        [enc setBuffer:b_mid offset:0 atIndex:6];
        [enc setBuffer:b_c offset:0 atIndex:7];
        [enc setBuffer:b_best offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) nt, (NSUInteger) mt, 1) threadsPerThreadgroup:MTLSizeMake((NSUInteger) ctx->nt, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            err = std::string("command buffer failed: ") + (cb.error ? [[cb.error description] UTF8String] : "?");
            return false;
        }
        run.gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;

        c_prime.assign((const uint8_t *) b_c.contents, (const uint8_t *) b_c.contents + n_out_buf * n);
        const gpu_best * gb = (const gpu_best *) b_best.contents;
        st = mine_stats();
        if (per_tile) {
            per_tile->assign((size_t) (mt * nt), mine_stats());
        }
        for (int64_t q = 0; q < mt * nt; ++q) {
            mine_stats s;
            s.subtiles = gb[q].subtiles;
            s.winners = gb[q].winners;
            s.best = gb[q].best;
            s.bi = (uint16_t) (q / nt);
            s.bj = (uint16_t) (q % nt);
            s.bl = (uint16_t) gb[q].l;
            s.su = (uint8_t) (gb[q].s / 8);
            s.sv = (uint8_t) (gb[q].s % 8);
            st.merge(s);
            if (per_tile) {
                (*per_tile)[(size_t) q] = s;
            }
        }
        run.wall_ms = now_ms() - t0;
        return true;
    }
}

} // namespace dpw
