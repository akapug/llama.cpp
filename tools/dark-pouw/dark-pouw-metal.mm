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

struct gpu_lift_args {
    uint32_t rows, K, N, kt, has_q, pad0, pad1, pad2;
};

struct gpu_settle_args {
    uint32_t K, N, kt, nprobe, has_q, has_m61, chunk_rows, n_chunks;
};

struct gpu_ctx {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pso;
    id<MTLComputePipelineState> pso_lpn;
    id<MTLComputePipelineState> pso_lift;
    id<MTLComputePipelineState> pso_settle;
    int nt = 0;
    int dev_index = 0;
    std::string desc;
};

struct gpu_weight {
    id<MTLBuffer> blocks;
    id<MTLBuffer> q;
    bool has_q = false;
    int64_t n = 0, k = 0;
};

static id<MTLComputePipelineState> build_pso(id<MTLDevice> dev, int nt, std::string & err, NSString * fn_name = @"dpw_mine") {
    NSError * e = nil;
    MTLCompileOptions * opt = [MTLCompileOptions new];
    opt.preprocessorMacros = @{@"DPW_NT" : @(nt)};
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:DPW_METAL_SRC] options:opt error:&e];
    if (!lib) {
        err = std::string("library: ") + [[e description] UTF8String];
        return nil;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (!fn) {
        err = std::string("no ") + [fn_name UTF8String] + " function";
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&e];
    if (!pso) {
        err = std::string("pipeline: ") + [[e description] UTF8String];
        return nil;
    }
    if ([fn_name isEqualToString:@"dpw_mine"] && (int) pso.maxTotalThreadsPerThreadgroup < nt) {
        err = "pipeline allows only " + std::to_string((int) pso.maxTotalThreadsPerThreadgroup) + " threads per threadgroup";
        return nil;
    }
    return pso;
}

std::vector<gpu_device_info> gpu_list_devices(std::string & err) {
    @autoreleasepool {
        std::vector<gpu_device_info> out;
        NSArray<id<MTLDevice>> * devs = MTLCopyAllDevices();
        if (!devs || devs.count == 0) {
            id<MTLDevice> def = MTLCreateSystemDefaultDevice();
            if (def) {
                devs = @[def];
            }
        }
        if (!devs || devs.count == 0) {
            err = "no Metal device";
            return out;
        }
        for (NSUInteger i = 0; i < devs.count; ++i) {
            id<MTLDevice> d = devs[i];
            gpu_device_info info;
            info.index = (int) i;
            info.name = [[d name] UTF8String];
            info.vendor = "Apple";
            info.type = d.hasUnifiedMemory ? "INTEGRATED" : "DISCRETE";
            info.vram_mb = (uint64_t) (d.recommendedMaxWorkingSetSize / (1024ULL * 1024ULL));
            info.shader_int64 = true;
            info.shader_dot4 = true;
            info.supported = true;
            info.note = "Metal";
            out.push_back(std::move(info));
        }
        return out;
    }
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
        std::string e512, e256, el, es;
        ctx->pso = build_pso(dev, 512, e512, @"dpw_mine");
        ctx->nt = 512;
        if (!ctx->pso) {
            ctx->pso = build_pso(dev, 256, e256, @"dpw_mine");
            ctx->nt = 256;
        }
        if (!ctx->pso) {
            err = "512: " + e512 + " | 256: " + e256;
            delete ctx;
            return nullptr;
        }
        ctx->pso_lift = build_pso(dev, 256, el, @"dpw_lift");
        ctx->pso_settle = build_pso(dev, 256, es, @"dpw_settle_probe");
        ctx->desc = std::string([[dev name] UTF8String]) + ", dpw_mine " + std::to_string(ctx->nt) + " threads/threadgroup";
        return ctx;
    }
}

void gpu_free(gpu_ctx * ctx) { delete ctx; }

std::string gpu_desc(const gpu_ctx * ctx) { return ctx ? ctx->desc : "none"; }

int gpu_device_index(const gpu_ctx * ctx) { return ctx ? ctx->dev_index : -1; }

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

template<class F>
static bool mine_plane(gpu_ctx * ctx, gpu_weight * gw, int64_t m, int64_t k, int64_t n, int t, const header & h,
                    const F * a1, const F * pl, const F * fr, uint64_t target, int flags, int64_t n_out,
                    std::vector<F> & c_prime, mine_stats & st, std::vector<mine_stats> * per_tile, gpu_run & run, std::string & err) {
    @autoreleasepool {
        const double t0 = now_ms();
        if (!ctx || m <= 0 || k <= 0 || n <= 0 || m % SUB || k % R || n % R || (gw && (gw->n != n || gw->k != k))) {
            err = "bad shape";
            return false;
        }
        constexpr bool lpn = sizeof(F) == 4;
        if (lpn && !ctx->pso_lpn) {
            ctx->pso_lpn = build_pso(ctx->dev, 256, err, @"lpn_pouw");
            if (!ctx->pso_lpn) return false;
        }
        const int edge = lpn ? SUB : R;
        const int64_t mt = (m + edge - 1) / edge, nt = n / edge;
        id<MTLDevice> dev = ctx->dev;
        const MTLResourceOptions sh = MTLResourceStorageModeShared;
        id<MTLBuffer> b_a1 = [dev newBufferWithBytes:(a1 ? a1 : pl) length:(size_t) (m * k) * sizeof(F) options:sh];
        id<MTLBuffer> b_pl = pl ? [dev newBufferWithBytes:pl length:(size_t) (m * k) * sizeof(F) options:sh] : b_a1;
        id<MTLBuffer> b_fr = fr ? [dev newBufferWithBytes:fr length:(size_t) (R * n) * sizeof(F) options:sh] : [dev newBufferWithLength:16 options:sh];
        uint64_t mid[25];
        if (lpn) lpn_midstate(h, mid); else h.ticket_midstate(mid);
        id<MTLBuffer> b_mid = [dev newBufferWithBytes:mid length:sizeof(mid) options:sh];
        const int64_t n_out_buf = std::max<int64_t>(n_out, 1);
        id<MTLBuffer> b_c = [dev newBufferWithLength:(size_t) (n_out_buf * n) * sizeof(F) options:sh];
        id<MTLBuffer> b_best = [dev newBufferWithLength:(size_t) (mt * nt) * sizeof(gpu_best) options:sh];
        id<MTLBuffer> b_wdummy = nil;
        if (!gw) {
            b_wdummy = [dev newBufferWithLength:16 options:sh];
        }

        if (!b_a1 || !b_pl || !b_fr || !b_mid || !b_c || !b_best || (gw && (!gw->blocks || !gw->q))) {
            err = "Metal buffer allocation failed";
            return false;
        }
        gpu_args args = {};
        args.M = (int32_t) m; args.K = (int32_t) k; args.N = (int32_t) n; args.n_out = (int32_t) n_out;
        args.p = PRIMES[t];
        args.t = t;
        args.flags = flags | (gw && gw->has_q ? 4 : 0);
        args.target = target;

        // Bound each submission on display GPUs while retaining global ticket coordinates.
        const int64_t minimum = std::max<int64_t>(1, (1 << 14) / (k / R));
        int64_t limit = lpn ? std::max<int64_t>(1, (1 << 18) / (k / R)) : mt * nt;
        run.gpu_ms = 0;
        for (int64_t base = 0; base < mt * nt;) {
            const int64_t count = std::min(mt * nt - base, limit);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:(lpn ? ctx->pso_lpn : ctx->pso)];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:b_a1 offset:0 atIndex:1];
            [enc setBuffer:b_pl offset:0 atIndex:2];
            [enc setBuffer:(gw ? gw->blocks : b_wdummy) offset:0 atIndex:3];
            [enc setBuffer:(gw ? gw->q : b_wdummy) offset:0 atIndex:4];
            [enc setBuffer:b_fr offset:0 atIndex:5];
            [enc setBuffer:b_mid offset:0 atIndex:6];
            [enc setBuffer:b_c offset:0 atIndex:7];
            [enc setBuffer:b_best offset:0 atIndex:8];
            if (lpn) {
                const uint32_t origin = (uint32_t) base;
                [enc setBytes:&origin length:sizeof(origin) atIndex:9];
            }
            const MTLSize grid = lpn ? MTLSizeMake(count, 1, 1) : MTLSizeMake(nt, mt, 1);
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(lpn ? 128 : ctx->nt, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                if (lpn && limit > minimum && (cb.error.code == MTLCommandBufferErrorInternal || cb.error.code == MTLCommandBufferErrorTimeout)) {
                    limit = std::max(minimum, limit / 4);
                    continue;
                }
                err = std::string(flags & GPU_WONLY ? "denoise command buffer failed: " : "mining command buffer failed: ") + (cb.error ? [[cb.error description] UTF8String] : "?");
                return false;
            }
            run.gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
            base += count;
        }

        c_prime.assign((const F *) b_c.contents, (const F *) b_c.contents + n_out_buf * n);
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
            s.bi = (uint16_t) ((q / nt) * edge / R);
            s.bj = (uint16_t) ((q % nt) * edge / R);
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

bool gpu_mine_plane(gpu_ctx * ctx, gpu_weight * gw, int64_t m, int64_t k, int64_t n, int t, const header & h,
                    const uint8_t * a1, const uint8_t * pl, const uint8_t * fr, uint64_t target, int flags, int64_t n_out,
                    std::vector<uint8_t> & c_prime, mine_stats & st, std::vector<mine_stats> * per_tile, gpu_run & run, std::string & err) {
    return mine_plane(ctx, gw, m, k, n, t, h, a1, pl, fr, target, flags, n_out, c_prime, st, per_tile, run, err);
}

bool gpu_lpn_mine(gpu_ctx * ctx, gpu_weight * gw, int64_t m, int64_t k, int64_t n, const header & h,
                  const uint32_t * a1, const uint32_t * pl, const uint32_t * fr, uint64_t target, int flags, int64_t n_out,
                  std::vector<uint32_t> & c, mine_stats & st, gpu_run & run, std::string & err) {
    if (!ctx || !gw || !lpn_shape(m, k, n) || !a1 || n_out <= 0 || n_out > m || (flags & ~(GPU_HASH | GPU_WONLY)) || (!(flags & GPU_WONLY) && (!pl || !fr))) {
        err = "invalid LPN operands";
        return false;
    }
    return mine_plane(ctx, gw, m, k, n, 0, h, a1, pl, fr, target, flags, n_out, c, st, nullptr, run, err);
}

bool gpu_mine_batch_begin(gpu_ctx *, gpu_weight *, int64_t, int64_t, int64_t, const header &,
                          const std::vector<gpu_batch_plane> &, uint64_t, int, int64_t,
                          const int8_t *, int64_t, std::string & err) {
    err = "the Metal driver is synchronous (gpu_async is false)";
    return false;
}

bool gpu_mine_batch_end(gpu_ctx *, gpu_batch_out &, std::string & err) {
    err = "the Metal driver is synchronous (gpu_async is false)";
    return false;
}

bool gpu_mine_batch(gpu_ctx * ctx, gpu_weight * gw, int64_t m, int64_t k, int64_t n, const header & h,
                    const std::vector<gpu_batch_plane> & planes, uint64_t target, int flags, int64_t n_out,
                    const int8_t * lift_limbs, int64_t lift_rows, gpu_batch_out & out, std::string & err) {
    @autoreleasepool {
        const double t0 = now_ms();
        const int np = (int) planes.size();
        if (!ctx || !gw || np <= 0 || m <= 0 || m % SUB || k % R || n % R || gw->n != n || gw->k != k) {
            err = "bad Metal batch shape";
            return false;
        }
        const int64_t mt = row_tiles(m), nt = n / R, kt = k / R;
        const int64_t n_out_buf = std::max<int64_t>(n_out, 1);
        const MTLResourceOptions sh = MTLResourceStorageModeShared;
        id<MTLDevice> dev = ctx->dev;

        uint64_t mid[25];
        h.ticket_midstate(mid);
        id<MTLBuffer> b_mid = [dev newBufferWithBytes:mid length:sizeof(mid) options:sh];
        std::vector<id<MTLBuffer>> b_c((size_t) np), b_best((size_t) np), b_dw((size_t) np), b_dbest((size_t) np);

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso];
        for (int pi = 0; pi < np; ++pi) {
            const auto & bp = planes[(size_t) pi];
            id<MTLBuffer> b_a1 = [dev newBufferWithBytes:bp.a1 length:(size_t) (m * k) options:sh];
            id<MTLBuffer> b_pl = [dev newBufferWithBytes:bp.pl length:(size_t) (m * k) options:sh];
            id<MTLBuffer> b_fr = [dev newBufferWithBytes:bp.fr length:(size_t) (R * n) options:sh];
            b_c[(size_t) pi] = [dev newBufferWithLength:(size_t) (n_out_buf * n) options:sh];
            b_best[(size_t) pi] = [dev newBufferWithLength:(size_t) (mt * nt) * sizeof(gpu_best) options:sh];
            gpu_args args = {};
            args.M = (int32_t) m; args.K = (int32_t) k; args.N = (int32_t) n; args.n_out = (int32_t) n_out;
            args.p = PRIMES[bp.t]; args.t = bp.t;
            args.flags = flags | (gw->has_q ? 4 : 0);
            args.target = target;
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:b_a1 offset:0 atIndex:1];
            [enc setBuffer:b_pl offset:0 atIndex:2];
            [enc setBuffer:gw->blocks offset:0 atIndex:3];
            [enc setBuffer:gw->q offset:0 atIndex:4];
            [enc setBuffer:b_fr offset:0 atIndex:5];
            [enc setBuffer:b_mid offset:0 atIndex:6];
            [enc setBuffer:b_c[(size_t) pi] offset:0 atIndex:7];
            [enc setBuffer:b_best[(size_t) pi] offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) nt, (NSUInteger) mt, 1) threadsPerThreadgroup:MTLSizeMake((NSUInteger) ctx->nt, 1, 1)];
            if (bp.d_rows) {
                id<MTLBuffer> b_d = [dev newBufferWithBytes:bp.d_rows length:(size_t) (m * k) options:sh];
                b_dw[(size_t) pi] = [dev newBufferWithLength:(size_t) (n_out_buf * n) options:sh];
                b_dbest[(size_t) pi] = [dev newBufferWithLength:(size_t) (mt * nt) * sizeof(gpu_best) options:sh];
                args.flags = gw->has_q ? 4 : 0;
                args.target = 0;
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:b_d offset:0 atIndex:1];
                [enc setBuffer:b_pl offset:0 atIndex:2];
                [enc setBuffer:b_dw[(size_t) pi] offset:0 atIndex:7];
                [enc setBuffer:b_dbest[(size_t) pi] offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) nt, (NSUInteger) mt, 1) threadsPerThreadgroup:MTLSizeMake((NSUInteger) ctx->nt, 1, 1)];
            }
        }
        id<MTLBuffer> b_lout = nil;
        const bool do_lift = lift_limbs != nullptr && lift_rows > 0 && ctx->pso_lift != nil;
        if (do_lift) {
            id<MTLBuffer> b_lin = [dev newBufferWithBytes:lift_limbs length:(size_t) (lift_rows * k) options:sh];
            b_lout = [dev newBufferWithLength:(size_t) (lift_rows * n) * sizeof(int32_t) options:sh];
            gpu_lift_args la = {(uint32_t) lift_rows, (uint32_t) k, (uint32_t) n, (uint32_t) kt, gw->has_q ? 1u : 0u, 0, 0, 0};
            [enc setComputePipelineState:ctx->pso_lift];
            [enc setBytes:&la length:sizeof(la) atIndex:0];
            [enc setBuffer:b_lin offset:0 atIndex:1];
            [enc setBuffer:gw->blocks offset:0 atIndex:2];
            [enc setBuffer:gw->q offset:0 atIndex:3];
            [enc setBuffer:b_lout offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) ((n + R - 1) / R), (NSUInteger) ((lift_rows + 15) / 16), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            err = std::string("Metal batch failed: ") + (cb.error ? [[cb.error description] UTF8String] : "?");
            return false;
        }
        out.gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        out.c_primes.resize((size_t) np);
        out.dw.resize((size_t) np);
        out.stats.assign((size_t) np, mine_stats());
        out.per_tile.assign((size_t) np, std::vector<mine_stats>((size_t) (mt * nt)));
        for (int pi = 0; pi < np; ++pi) {
            out.c_primes[(size_t) pi].assign((const uint8_t *) b_c[(size_t) pi].contents, (const uint8_t *) b_c[(size_t) pi].contents + n_out_buf * n);
            if (planes[(size_t) pi].d_rows) {
                out.dw[(size_t) pi].assign((const uint8_t *) b_dw[(size_t) pi].contents, (const uint8_t *) b_dw[(size_t) pi].contents + n_out_buf * n);
            } else {
                out.dw[(size_t) pi].clear();
            }
            const gpu_best * gb = (const gpu_best *) b_best[(size_t) pi].contents;
            for (int64_t q = 0; q < mt * nt; ++q) {
                mine_stats s;
                s.subtiles = gb[q].subtiles; s.winners = gb[q].winners; s.best = gb[q].best;
                s.bi = (uint16_t) (q / nt); s.bj = (uint16_t) (q % nt);
                s.bl = (uint16_t) gb[q].l; s.su = (uint8_t) (gb[q].s / 8); s.sv = (uint8_t) (gb[q].s % 8);
                out.stats[(size_t) pi].merge(s);
                out.per_tile[(size_t) pi][(size_t) q] = s;
            }
        }
        if (do_lift) {
            out.lift_acc.resize((size_t) (lift_rows * n));
            memcpy(out.lift_acc.data(), b_lout.contents, out.lift_acc.size() * sizeof(int32_t));
        } else {
            out.lift_acc.clear();
        }
        out.wall_ms = now_ms() - t0;
        return true;
    }
}

bool gpu_weight_probe_products(gpu_ctx * ctx, gpu_weight * gw, int nprobe, const uint64_t * vp, const uint64_t * vm,
                               std::vector<uint64_t> & wv_p, std::vector<uint64_t> & wv_m,
                               double * gpu_ms, std::string & err) {
    @autoreleasepool {
        if (!ctx || !gw || !ctx->pso_settle || nprobe < 1 || nprobe > 3 || !vp) {
            err = "bad Metal settle probe args";
            return false;
        }
        const int64_t k = gw->k, n = gw->n, kt = k / R;
        const bool do_m61 = vm != nullptr;
        const int64_t n_chunks = std::min<int64_t>(32, std::max<int64_t>(1, (n + 255) / 256));
        const int64_t chunk_rows = (n + n_chunks - 1) / n_chunks;
        const MTLResourceOptions sh = MTLResourceStorageModeShared;
        id<MTLDevice> dev = ctx->dev;

        id<MTLBuffer> b_vp = [dev newBufferWithLength:(size_t) n * 4 * sizeof(uint64_t) options:sh];
        id<MTLBuffer> b_vm = [dev newBufferWithLength:(do_m61 ? (size_t) n * 4 * sizeof(uint64_t) : 32) options:sh];
        uint64_t * pp = (uint64_t *) b_vp.contents;
        for (int64_t r = 0; r < n; ++r) {
            for (int s = 0; s < nprobe; ++s) pp[r * 4 + s] = vp[(size_t) r * (size_t) nprobe + (size_t) s];
        }
        if (do_m61) {
            uint64_t * pm = (uint64_t *) b_vm.contents;
            for (int64_t r = 0; r < n; ++r) {
                for (int s = 0; s < nprobe; ++s) pm[r * 4 + s] = vm[(size_t) r * (size_t) nprobe + (size_t) s];
            }
        }
        id<MTLBuffer> b_op = [dev newBufferWithLength:(size_t) n_chunks * (size_t) k * 4 * sizeof(uint64_t) options:sh];
        id<MTLBuffer> b_om = [dev newBufferWithLength:(do_m61 ? (size_t) n_chunks * (size_t) k * 4 * sizeof(uint64_t) : 32) options:sh];

        gpu_settle_args sa = {(uint32_t) k, (uint32_t) n, (uint32_t) kt, (uint32_t) nprobe,
                              gw->has_q ? 1u : 0u, do_m61 ? 1u : 0u, (uint32_t) chunk_rows, (uint32_t) n_chunks};
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_settle];
        [enc setBytes:&sa length:sizeof(sa) atIndex:0];
        [enc setBuffer:gw->blocks offset:0 atIndex:1];
        [enc setBuffer:gw->q offset:0 atIndex:2];
        [enc setBuffer:b_vp offset:0 atIndex:3];
        [enc setBuffer:b_vm offset:0 atIndex:4];
        [enc setBuffer:b_op offset:0 atIndex:5];
        [enc setBuffer:b_om offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) kt, (NSUInteger) n_chunks, 1) threadsPerThreadgroup:MTLSizeMake(R, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            err = std::string("Metal settle probe failed: ") + (cb.error ? [[cb.error description] UTF8String] : "?");
            return false;
        }
        if (gpu_ms) *gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;

        constexpr uint64_t MP61 = (1ULL << 61) - (1ULL << 54) + 1ULL;
        constexpr uint64_t MM61 = (1ULL << 61) - 1ULL;
        const uint64_t * op = (const uint64_t *) b_op.contents;
        const uint64_t * om = do_m61 ? (const uint64_t *) b_om.contents : nullptr;
        wv_p.assign((size_t) k * (size_t) nprobe, 0);
        wv_m.assign(do_m61 ? (size_t) k * (size_t) nprobe : 0, 0);
        for (int64_t ch = 0; ch < n_chunks; ++ch) {
            const uint64_t * cp = op + ch * k * 4;
            for (int64_t e = 0; e < k; ++e) {
                for (int s = 0; s < nprobe; ++s) {
                    uint64_t sum = wv_p[(size_t) e * (size_t) nprobe + (size_t) s] + cp[e * 4 + s];
                    wv_p[(size_t) e * (size_t) nprobe + (size_t) s] = sum >= MP61 ? sum - MP61 : sum;
                }
            }
            if (do_m61) {
                const uint64_t * cm = om + ch * k * 4;
                for (int64_t e = 0; e < k; ++e) {
                    for (int s = 0; s < nprobe; ++s) {
                        uint64_t sum = wv_m[(size_t) e * (size_t) nprobe + (size_t) s] + cm[e * 4 + s];
                        wv_m[(size_t) e * (size_t) nprobe + (size_t) s] = sum >= MM61 ? sum - MM61 : sum;
                    }
                }
            }
        }
        return true;
    }
}

bool gpu_int8_gemm(gpu_ctx * ctx, gpu_weight * gw, const int8_t * a, int64_t rows,
                   std::vector<int32_t> & out, double * gpu_ms, std::string & err) {
    @autoreleasepool {
        if (!ctx || !gw || !ctx->pso_lift || !a || rows <= 0) {
            err = "bad Metal int8 gemm args";
            return false;
        }
        const int64_t k = gw->k, n = gw->n, kt = k / R;
        const MTLResourceOptions sh = MTLResourceStorageModeShared;
        id<MTLDevice> dev = ctx->dev;
        id<MTLBuffer> b_in = [dev newBufferWithBytes:a length:(size_t) rows * (size_t) k options:sh];
        id<MTLBuffer> b_out = [dev newBufferWithLength:(size_t) rows * (size_t) n * sizeof(int32_t) options:sh];
        gpu_lift_args la = {(uint32_t) rows, (uint32_t) k, (uint32_t) n, (uint32_t) kt, gw->has_q ? 1u : 0u, 0, 0, 0};

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_lift];
        [enc setBytes:&la length:sizeof(la) atIndex:0];
        [enc setBuffer:b_in offset:0 atIndex:1];
        [enc setBuffer:gw->blocks offset:0 atIndex:2];
        [enc setBuffer:gw->q offset:0 atIndex:3];
        [enc setBuffer:b_out offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) ((n + R - 1) / R), (NSUInteger) ((rows + 15) / 16), 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            err = std::string("Metal int8 gemm failed: ") + (cb.error ? [[cb.error description] UTF8String] : "?");
            return false;
        }
        if (gpu_ms) *gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        out.resize((size_t) rows * (size_t) n);
        memcpy(out.data(), b_out.contents, out.size() * sizeof(int32_t));
        return true;
    }
}

} // namespace dpw
