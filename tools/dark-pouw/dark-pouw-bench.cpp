// Dark-PoUW miner benchmark on real PTQ1_0 weights from a GGUF file.
// Compares the fused miner (CPU, Metal or Vulkan) against stock ggml PTQ1_0 GEMMs and the stacked-H cheater.
#include "dark-pouw.h"
#ifdef DPW_HAVE_GPU
#include "dark-pouw-gpu.h"
#endif
#ifdef DPW_HAVE_METAL
#include "ggml-metal.h"
#endif
#ifdef DPW_HAVE_VULKAN
#include "ggml-vulkan.h"
#endif
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace dpw;

struct loaded_weight {
    std::string name;
    std::vector<uint8_t> data;
    tern_weight w;
};

static bool make_synthetic_ptq1_0(const std::string & spec, loaded_weight & out) {
    long long k = 0, n = 0;
    if (sscanf(spec.c_str(), "%lldx%lld", &k, &n) != 2 || k <= 0 || n <= 0 || k % R != 0 || n % R != 0) {
        fprintf(stderr, "bad synthetic shape %s (want KxN multiples of %d)\n", spec.c_str(), R);
        return false;
    }
    out.name = "synthetic:" + spec;
    std::vector<float> wf((size_t) n * (size_t) k);
    std::mt19937_64 rng(0x5A1700ULL ^ (uint64_t) k ^ ((uint64_t) n << 16));
    for (int64_t r = 0; r < n; ++r) {
        for (int64_t b = 0; b < k / R; ++b) {
            const float sc = 0.4f + (float) (rng() % 100) / 150.0f;
            for (int e = 0; e < R; ++e) {
                wf[(size_t) r * (size_t) k + (size_t) b * R + e] = (float) ((int) (rng() % 3) - 1) * sc;
            }
        }
    }
    out.data.resize((size_t) n * (size_t) (k / R) * PTQ1_BLOCK_BYTES);
    ggml_quantize_chunk(GGML_TYPE_PTQ1_0, wf.data(), out.data.data(), 0, n, k, nullptr);
    out.w.k = k;
    out.w.n = n;
    out.w.blocks = out.data.data();
    return true;
}

static bool load_ptq1_0(const std::string & path, const std::string & name, loaded_weight & out) {
    if (path == "synthetic") {
        return make_synthetic_ptq1_0(name, out);
    }
    ggml_context * meta = nullptr;
    gguf_init_params gp = {true, &meta};
    gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (!g) {
        return false;
    }
    const int64_t id = gguf_find_tensor(g, name.c_str());
    if (id < 0) {
        fprintf(stderr, "tensor %s not found\n", name.c_str());
        return false;
    }
    ggml_tensor * t = ggml_get_tensor(meta, name.c_str());
    if (t->type != GGML_TYPE_PTQ1_0) {
        fprintf(stderr, "tensor %s is %s, not ptq1_0\n", name.c_str(), ggml_type_name(t->type));
        return false;
    }
    const size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id);
    const size_t sz = ggml_nbytes(t);
    out.name = name;
    out.data.resize(sz);
    std::ifstream f(path, std::ios::binary);
    f.seekg((std::streamoff) off);
    f.read((char *) out.data.data(), (std::streamsize) sz);
    out.w.k = t->ne[0];
    out.w.n = t->ne[1];
    out.w.blocks = out.data.data();
    gguf_free(g);
    ggml_free(meta);
    return true;
}

// stock ggml mul_mat(W, X) with X = T x K f32; returns ms per call (median of reps)
static double bare_gemm_ms(ggml_backend_t be, const loaded_weight & lw, int64_t T, int reps) {
    const int64_t K = lw.w.k, N = lw.w.n;
    ggml_init_params ip = {ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true};
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * W = ggml_new_tensor_2d(ctx, GGML_TYPE_PTQ1_0, K, N);
    ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
    ggml_tensor * Y = ggml_mul_mat(ctx, W, X);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, Y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_tensor_set(W, lw.data.data(), 0, lw.data.size());
    std::vector<float> x((size_t) (K * T));
    std::mt19937 rng(1);
    std::normal_distribution<float> nd;
    for (auto & v : x) v = nd(rng);
    ggml_backend_tensor_set(X, x.data(), 0, x.size() * sizeof(float));
    ggml_backend_graph_compute(be, gf);
    std::vector<double> ts;
    for (int r = 0; r < reps; ++r) {
        const double t0 = now_ms();
        ggml_backend_graph_compute(be, gf);
        ggml_backend_synchronize(be);
        ts.push_back(now_ms() - t0);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}

static std::vector<int64_t> parse_list(const char * s) {
    std::vector<int64_t> out;
    std::stringstream ss(s);
    std::string it;
    while (std::getline(ss, it, ',')) out.push_back(atoll(it.c_str()));
    return out;
}

static std::vector<std::string> parse_names(const char * s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string it;
    while (std::getline(ss, it, ',')) out.push_back(it);
    return out;
}

static bool same_tiles(const std::vector<mine_stats> & a, const std::vector<mine_stats> & b) {
    if (a.size() != b.size()) return false;
    for (size_t q = 0; q < a.size(); ++q) {
        if (a[q].best != b[q].best || a[q].winners != b[q].winners || a[q].subtiles != b[q].subtiles ||
            a[q].bl != b[q].bl || a[q].su != b[q].su || a[q].sv != b[q].sv) {
            return false;
        }
    }
    return true;
}

int main(int argc, char ** argv) {
    std::string model, out_json = "results_dark_pouw_bench.json";
    std::vector<std::string> names = {"blk.0.ffn_gate.weight", "blk.0.ffn_down.weight"};
    std::vector<int64_t> Ts = {16, 64, 512, 2048};
    int L = 127, threads = 0, planes_measured = 1, reps = 3, sec_bits = 128;
    bool cpu = true, gpu = true, cpu_nohash = true;
    int64_t pad = SUB; // job rows = T rounded up to pad (16: sub-tile edge; 128: full row tile)
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&] { return argv[++i]; };
        if (a == "-m") model = next();
        else if (a == "--tensors") names = parse_names(next());
        else if (a == "-T") Ts = parse_list(next());
        else if (a == "-L") L = atoi(next());
        else if (a == "--security") sec_bits = atoi(next());
        else if (a == "-t") threads = atoi(next());
        else if (a == "--planes") planes_measured = atoi(next());
        else if (a == "--reps") reps = atoi(next());
        else if (a == "--no-cpu") cpu = false;
        else if (a == "--pad") pad = atoi(next());
        else if (a == "--no-gpu") gpu = false;
        else if (a == "--no-cpu-nohash") cpu_nohash = false;
        else if (a == "-o") out_json = next();
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    const security_level sec = sec_bits == 80 ? security_level::everyday_80 : security_level::standard_128;
    if (model.empty()) {
        fprintf(stderr, "usage: %s -m model.gguf [--tensors a,b] [-T 16,64] [-L 127] [-t threads] [--planes n] [--pad 16|128] [--no-cpu] [--no-gpu] [-o out.json]\n", argv[0]);
        return 2;
    }
    if (threads > 0) set_threads(threads);

    std::string gpu_err = "built without a GPU miner";
#ifdef DPW_HAVE_GPU
    gpu_ctx * g = gpu ? gpu_init(gpu_err) : nullptr;
#if defined(DPW_HAVE_METAL)
    ggml_backend_t be_gpu = gpu ? ggml_backend_metal_init() : nullptr;
#elif defined(DPW_HAVE_VULKAN)
    ggml_backend_t be_gpu = gpu ? ggml_backend_vk_init(0) : nullptr; // stock ggml GPU backend for the bare GEMM column
#else
    ggml_backend_t be_gpu = nullptr;
#endif
#else
    void * g = nullptr;
    ggml_backend_t be_gpu = nullptr;
#endif
    ggml_backend_t be_cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be_cpu, n_threads());
    printf("threads %d; dark-pouw gpu: %s\n", n_threads(), g ? "available" : ("unavailable (" + gpu_err + ")").c_str());

    std::ostringstream js;
    js << "{\n  \"tool\": \"llama-dark-pouw-bench\",\n  \"threads\": " << n_threads() << ",\n  \"L\": " << L << ",\n";
#ifdef DPW_HAVE_GPU
    js << "  \"gpu\": \"" << (g ? gpu_desc(g) : "unavailable: " + gpu_err) << "\",\n";
#else
    js << "  \"gpu\": \"unavailable: " << gpu_err << "\",\n";
#endif
    js << "  \"stock_gpu_backend\": " << (be_gpu ? "true" : "false") << ",\n  \"runs\": [\n";
    bool first = true;

    for (const auto & name : names) {
        loaded_weight lw;
        if (!load_ptq1_0(model, name, lw)) return 1;
        const int64_t K = lw.w.k, N = lw.w.n;
        double t0 = now_ms();
        if (L > 1) {
            tern_weight_set_scales(lw.w, L);
        } else {
            const int64_t nb = K / R;
            lw.w.q.assign((size_t) N * nb, 1);
            lw.w.row_scale.assign((size_t) N, 1.0f);
            parallel_for(N, [&](int64_t r) {
                double sum = 0.0;
                for (int64_t b = 0; b < nb; ++b) {
                    const float d = ptq1_0_scale(lw.w.blocks + (size_t) (r * nb + b) * PTQ1_BLOCK_BYTES);
                    sum += std::fabs((double) d);
                    lw.w.q[(size_t) (r * nb + b)] = d < 0.0f ? (int8_t) -1 : (int8_t) 1;
                }
                lw.w.row_scale[(size_t) r] = (float) (sum / (double) nb);
            });
        }
        const double t_scales = now_ms() - t0;
        const cipher_params cp = choose_params_3pc_weight(lw.w, 127, 3, 65536, sec);
        t0 = now_ms();
        const std::vector<digest> wl = weight_leaves(lw.w, cp.n_planes);
        merkle_suffix wtree;
        wtree.build(wl, 3);
        std::vector<int8_t> wi8;
        tern_weight_decode_all(lw.w, wi8);
        const double t_wleaves = now_ms() - t0;
        printf("\n%s  K=%lld N=%lld  L=%d -> %d planes (Q=%llu, delta=%llu)  weight leaves %.0f ms (cached per weight)\n", name.c_str(), (long long) K,
               (long long) N, L, cp.n_planes, (unsigned long long) cp.q, (unsigned long long) cp.delta, t_wleaves);
#ifdef DPW_HAVE_GPU
        gpu_weight * gw = g ? gpu_weight_upload(g, lw.w) : nullptr;
#endif
        for (const int64_t T : Ts) {
            const int64_t M = (T + pad - 1) / pad * pad;
            const int np = std::min(planes_measured, cp.n_planes);
            std::mt19937_64 rng(1234 + T);
            job jb;
            jb.m = M; jb.k = K; jb.n = N; jb.n_planes = cp.n_planes; jb.w = &lw.w; jb.w_i8 = wi8.data();
            jb.a.assign(cp.n_planes, std::vector<uint8_t>((size_t) (M * K), 0));
            for (int t = 0; t < cp.n_planes; ++t) {
                for (int64_t q = 0; q < T * K; ++q) jb.a[t][q] = (uint8_t) (rng() % PRIMES[t]);
            }
            t0 = now_ms();
            jb.commit(&wl);
            const double t_commit_full = now_ms() - t0;
            const digest root_full = jb.tree.root();
            t0 = now_ms();
            jb.commit_cached(wtree);
            const double t_commit = now_ms() - t0;
            if (jb.tree.root() != root_full) {
                fprintf(stderr, "cached-suffix Merkle root differs from the full build\n");
                return 1;
            }
            header h;
            h.sigma.fill(0x5a);
            h.eta = (uint64_t) T;
            h.root = jb.tree.root();
            const uint64_t target = UINT64_MAX >> 20;

            const double kernel_macs = (double) M * K * N * 2; // depth-256 slab product
            const double useful_ops = 2.0 * T * K * N;
            const double wbytes = (double) N * (K / R) * PTQ1_BLOCK_BYTES;

            double s_prep = 0, s_cpu = 0, s_cpu_nh = 0, s_gpu = 0, s_gpu_nh = 0, s_gpu_wall = 0, s_den = 0;
            double s_cheat_cpu = 0, s_cheat_gpu = 0, s_den_rank = 0, s_den_rows = 0, s_noise = 0;
            bool denoise_paths_agree = false, cheat_gpu_ran = false, wonly_match = false, gden_match = false;
            double s_wonly = 0, s_gden = 0;
            bool gpu_match = true, cheat_match = true;
            int gpu_planes = 0;
            mine_stats st0;
            size_t proof_bytes = 0;
            bool proof_ok = false;
            for (int t = 0; t < np; ++t) {
                t0 = now_ms();
                plane_prep pp = prepare_plane(jb, h, t);
                s_prep += now_ms() - t0;
                s_noise += pp.noise_ms;
                std::vector<uint8_t> c_cpu;
                mine_stats st_cpu;
                std::vector<mine_stats> tiles_cpu;
                if (cpu) {
                    t0 = now_ms();
                    mine_plane_cpu(jb, h, t, pp, target, transcript::product_tile, true, T, c_cpu, st_cpu, &tiles_cpu);
                    s_cpu += now_ms() - t0;
                    if (cpu_nohash && t == 0) {
                        std::vector<uint8_t> c2;
                        mine_stats s2;
                        t0 = now_ms();
                        mine_plane_cpu(jb, h, t, pp, target, transcript::product_tile, false, T, c2, s2);
                        s_cpu_nh += now_ms() - t0;
                    }
                }
#ifdef DPW_HAVE_GPU
                if (g) {
                    std::vector<uint8_t> c_gpu;
                    mine_stats st_gpu;
                    std::vector<mine_stats> tiles_gpu;
                    gpu_run run;
                    std::string err;
                    double best_ms = 1e30, best_wall = 1e30;
                    for (int r = 0; r < reps; ++r) {
                        if (!gpu_mine_plane(g, gw, M, K, N, t, h, pp.a1.data(), pp.pl.data(), pp.nz.fr.data(), target, GPU_HASH, T, c_gpu, st_gpu, &tiles_gpu, run, err)) {
                            fprintf(stderr, "gpu: %s\n", err.c_str());
                            return 1;
                        }
                        best_ms = std::min(best_ms, run.gpu_ms);
                        best_wall = std::min(best_wall, run.wall_ms);
                    }
                    s_gpu += best_ms;
                    s_gpu_wall += best_wall;
                    gpu_planes++;
                    if (cpu) {
                        gpu_match = gpu_match && c_gpu == c_cpu && same_tiles(tiles_gpu, tiles_cpu);
                    }
                    if (t == 0) {
                        std::vector<uint8_t> c2;
                        mine_stats s2;
                        best_ms = 1e30;
                        for (int r = 0; r < reps; ++r) {
                            gpu_mine_plane(g, gw, M, K, N, t, h, pp.a1.data(), pp.pl.data(), pp.nz.fr.data(), target, 0, T, c2, s2, nullptr, run, err);
                            best_ms = std::min(best_ms, run.gpu_ms);
                        }
                        s_gpu_nh += best_ms;
                        if (cpu) gpu_match = gpu_match && c2 == c_cpu;
                    }
                    if (!cpu) {
                        c_cpu = c_gpu;
                        st_cpu = st_gpu;
                    }
                }
#endif
                if (!cpu && !g) {
                    mine_plane_cpu(jb, h, t, pp, target, transcript::product_tile, true, T, c_cpu, st_cpu, &tiles_cpu);
                }
                std::vector<uint8_t> c;
                t0 = now_ms();
                denoise_plane(jb, t, pp, c_cpu, T, c);
                s_den += now_ms() - t0;
                if (t == 0) {
                    // both denoise paths compute A W mod p exactly: they must agree byte for byte
                    std::vector<uint8_t> c_rank, c_rows;
                    t0 = now_ms();
                    denoise_plane(jb, t, pp, c_cpu, T, c_rank, denoise_path::rank);
                    s_den_rank = now_ms() - t0;
                    t0 = now_ms();
                    denoise_plane(jb, t, pp, c_cpu, T, c_rows, denoise_path::rows);
                    s_den_rows = now_ms() - t0;
                    std::vector<std::vector<uint8_t>> c_fused;
                    if (jb.w_i8) {
                        denoise_planes_rows(jb, std::vector<plane_prep>{pp}, std::vector<std::vector<uint8_t>>{c_cpu}, T, c_fused);
                    }
                    denoise_paths_agree = c_rank == c_rows && c_rank == c && (!jb.w_i8 || c_fused[0] == c_rows);
#ifdef DPW_HAVE_GPU
                    if (g) {
                        // the miner's (A' - A) W on the GPU (W-only product) against the CPU int8 GEMM
                        const int64_t md2 = (T + gpu_row_multiple(g) - 1) / gpu_row_multiple(g) * gpu_row_multiple(g);
                        std::vector<uint8_t> dbuf((size_t) md2 * K, 0), dwg;
                        denoise_d_rows(jb, pp, t, T, dbuf.data());
                        mine_stats su;
                        gpu_run run;
                        std::string err;
                        double best_ms = 1e30;
                        for (int r = 0; r < reps; ++r) {
                            const bool ok_w = gpu_async(g)
                                ? (gpu_mine_plane_begin(g, 0, gw, md2, K, N, t, h, dbuf.data(), dbuf.data(), pp.nz.fr.data(), 0, GPU_WONLY, T, err) &&
                                   gpu_mine_plane_end(g, 0, dwg, su, nullptr, run, err))
                                : gpu_mine_plane(g, gw, md2, K, N, t, h, dbuf.data(), dbuf.data(), pp.nz.fr.data(), 0, GPU_WONLY, T, dwg, su, nullptr, run, err);
                            if (!ok_w) {
                                fprintf(stderr, "gpu W-only: %s\n", err.c_str());
                                return 1;
                            }
                            best_ms = std::min(best_ms, run.gpu_ms);
                        }
                        std::vector<int8_t> dc((size_t) T * K);
                        for (size_t q = 0; q < dc.size(); ++q) dc[q] = (int8_t) (dbuf[q] > PRIMES[t] / 2 ? (int) dbuf[q] - (int) PRIMES[t] : (int) dbuf[q]);
                        std::vector<int32_t> ref((size_t) T * N);
                        gemm_i8_tn(dc.data(), K, wi8.data(), K, T, N, K, ref.data(), N);
                        wonly_match = true;
                        for (size_t q = 0; wonly_match && q < ref.size(); ++q) wonly_match = dwg[q] == mod_p(ref[q], PRIMES[t]);
                        s_wonly = best_ms;
                        // whole correction: unhashed product with A' -> A' - A gives (A' - A) W + (sum P) F_R
                        std::vector<uint8_t> corr;
                        best_ms = 1e30;
                        for (int r = 0; r < reps; ++r) {
                            const bool ok_d = gpu_async(g)
                                ? (gpu_mine_plane_begin(g, 0, gw, md2, K, N, t, h, dbuf.data(), pp.pl.data(), pp.nz.fr.data(), 0, 0, T, err) &&
                                   gpu_mine_plane_end(g, 0, corr, su, nullptr, run, err))
                                : gpu_mine_plane(g, gw, md2, K, N, t, h, dbuf.data(), pp.pl.data(), pp.nz.fr.data(), 0, 0, T, corr, su, nullptr, run, err);
                            if (!ok_d) {
                                fprintf(stderr, "gpu denoise: %s\n", err.c_str());
                                return 1;
                            }
                            best_ms = std::min(best_ms, run.gpu_ms);
                        }
                        gden_match = true;
                        for (size_t q = 0; gden_match && q < c.size(); ++q) {
                            const uint32_t pr = PRIMES[t];
                            gden_match = c[q] == (uint8_t) (((uint32_t) c_cpu[q] + pr - corr[q]) % pr);
                        }
                        s_gden = best_ms;
                    }
#endif
                }
                if (t == 0) {
                    st0 = st_cpu;
                    // At the target fixed before mining: a nonce without a winner has no valid proof.
                    tile_proof pf = prove_tile(jb, h, t, st_cpu);
                    proof_ok = verify_tile(h, M, K, N, cp.n_planes, pf, target) == (st_cpu.winners > 0) &&
                               verify_tile(h, M, K, N, cp.n_planes, pf, UINT64_MAX);
                    proof_bytes = pf.bytes();
                    // stacked-H cheater on the same header
                    std::vector<uint8_t> hs;
                    noise nzc;
                    cheater_operands(M, K, N, h, t, hs, nzc);
                    mine_stats cz;
                    if (cpu) {
                        t0 = now_ms();
                        cz = mine_cheater_cpu(M, K, N, h, t, hs, nzc, target);
                        s_cheat_cpu = now_ms() - t0;
                    }
#ifdef DPW_HAVE_GPU
                    if (g) {
                        std::vector<uint8_t> c3;
                        mine_stats s3;
                        gpu_run run;
                        std::string err;
                        double best_ms = 1e30;
                        bool ran = true;
                        for (int r = 0; r < reps && ran; ++r) {
                            ran = gpu_mine_plane(g, nullptr, M, K, N, t, h, nullptr, hs.data(), nzc.fr.data(), target, GPU_HASH | GPU_NOWEIGHT, 0, c3, s3, nullptr, run, err);
                            best_ms = std::min(best_ms, run.gpu_ms);
                        }
                        cheat_gpu_ran = ran;
                        s_cheat_gpu = ran ? best_ms : 0.0;
                        if (cpu && ran) cheat_match = s3.best == cz.best && s3.winners == cz.winners;
                    }
#endif
                }
            }
            const double bare_cpu = bare_gemm_ms(be_cpu, lw, T, reps);
            const double bare_gpu = be_gpu ? bare_gemm_ms(be_gpu, lw, T, reps) : 0.0;

            auto tops = [&](double ops, double ms) { return ms > 0 ? ops / (ms * 1e9) : 0.0; };
            printf("  T=%5lld M=%5lld | commit %.1f ms (uncached %.1f) | per plane: prep %.1f  cpu mine %.1f (nohash %.1f)  gpu mine %s  denoise %.1f ms | bare ggml cpu %.2f ms%s\n",
                   (long long) T, (long long) M, t_commit, t_commit_full, s_prep / np, cpu ? s_cpu / np : 0.0, s_cpu_nh,
                   gpu_planes ? (std::to_string(s_gpu / gpu_planes) + " (nohash " + std::to_string(s_gpu_nh) + ")" + (gpu_match ? " MATCH" : " MISMATCH")).c_str() : "n/a",
                   s_den / np, bare_cpu, be_gpu ? (", stock gpu " + std::to_string(bare_gpu) + " ms").c_str() : "");
            if (cpu) {
                printf("           cpu kernel %.2f TOPS (int8 MACs x2), hash overhead %.0f%%, cheater %.1f ms -> honest/cheater mine %.2fx\n",
                       tops(2 * kernel_macs, s_cpu / np), s_cpu_nh > 0 ? 100.0 * (s_cpu / np - s_cpu_nh) / s_cpu_nh : 0.0, s_cheat_cpu,
                       s_cheat_cpu > 0 ? (s_cpu / np) / s_cheat_cpu : 0.0);
            }
            printf("           prep: header noise %.1f ms of %.1f per plane\n", s_noise / np, s_prep / np);
            printf("           denoise rank-2R path %.1f ms, n_out-row path %.1f ms, %s; GPU (A'-A) W %.2f ms %s; GPU whole correction %.2f ms %s\n", s_den_rank, s_den_rows,
                   denoise_paths_agree ? "identical" : "DIFFER", s_wonly, s_wonly > 0 ? (wonly_match ? "MATCH" : "MISMATCH") : "n/a", s_gden,
                   s_gden > 0 ? (gden_match ? "MATCH" : "MISMATCH") : "n/a");
            printf("           best ticket %llu at (%u,%u,%u,%u,%u) winners %llu / %llu sub-tiles; proof %zu B %s\n", (unsigned long long) st0.best, st0.bi,
                   st0.bl, st0.bj, st0.su, st0.sv, (unsigned long long) st0.winners, (unsigned long long) st0.subtiles, proof_bytes, proof_ok ? "verifies" : "FAILS");

            js << (first ? "" : ",\n") << "    {\"tensor\": \"" << name << "\", \"K\": " << K << ", \"N\": " << N << ", \"T\": " << T << ", \"M_pad\": " << M
               << ", \"n_planes\": " << cp.n_planes << ", \"planes_measured\": " << np << ", \"Q\": " << cp.q << ", \"delta\": " << cp.delta
               << ",\n     \"weight_bytes\": " << (size_t) wbytes << ", \"useful_ops_per_plane\": " << useful_ops << ", \"kernel_int_macs_per_plane\": " << kernel_macs
               << ",\n     \"ms\": {\"scales\": " << t_scales << ", \"weight_leaves_once\": " << t_wleaves << ", \"commit\": " << t_commit << ", \"commit_uncached\": " << t_commit_full
               << ", \"prep_per_plane\": " << s_prep / np << ", \"prep_noise_per_plane\": " << s_noise / np << ", \"cpu_mine_per_plane\": " << (cpu ? s_cpu / np : 0.0) << ", \"cpu_mine_nohash\": " << s_cpu_nh
               << ", \"gpu_mine_per_plane\": " << (gpu_planes ? s_gpu / gpu_planes : 0.0) << ", \"gpu_mine_wall_per_plane\": " << (gpu_planes ? s_gpu_wall / gpu_planes : 0.0)
               << ", \"gpu_mine_nohash\": " << s_gpu_nh << ", \"denoise_per_plane\": " << s_den / np << ", \"cheater_cpu\": " << s_cheat_cpu
               << ", \"cheater_gpu\": " << s_cheat_gpu << ", \"bare_ggml_cpu\": " << bare_cpu << ", \"bare_ggml_gpu\": " << bare_gpu << "}"
               << ",\n     \"cpu_kernel_tops\": " << (cpu ? tops(2 * kernel_macs, s_cpu / np) : 0.0) << ", \"gpu_kernel_tops\": " << (gpu_planes ? tops(2 * kernel_macs, s_gpu / gpu_planes) : 0.0)
               << ", \"bare_cpu_useful_tops\": " << tops(useful_ops, bare_cpu) << ", \"bare_gpu_useful_tops\": " << tops(useful_ops, bare_gpu)
               << ", \"gpu_weight_gbps\": " << (gpu_planes ? (wbytes * (double) row_tiles(M)) / (s_gpu / gpu_planes * 1e6) : 0.0)
               << ",\n     \"cpu_hash_overhead_pct\": " << (s_cpu_nh > 0 ? 100.0 * (s_cpu / np - s_cpu_nh) / s_cpu_nh : 0.0)
               << ", \"gpu_hash_overhead_pct\": " << (s_gpu_nh > 0 ? 100.0 * (s_gpu / gpu_planes - s_gpu_nh) / s_gpu_nh : 0.0)
               << ", \"cheater_ratio_cpu\": " << (s_cheat_cpu > 0 ? (s_cpu / np) / s_cheat_cpu : 0.0)
               << ", \"cheater_ratio_gpu\": " << (s_cheat_gpu > 0 && gpu_planes ? (s_gpu / gpu_planes) / s_cheat_gpu : 0.0)
               << ",\n     \"gpu_bit_exact_vs_cpu\": " << (gpu_planes && cpu ? (gpu_match ? "true" : "false") : "null")
               << ", \"gpu_cheater_matches_cpu\": " << (gpu_planes && cpu && cheat_gpu_ran ? (cheat_match ? "true" : "false") : "null")
               << ", \"denoise_rank_ms\": " << s_den_rank << ", \"denoise_rows_ms\": " << s_den_rows << ", \"denoise_paths_agree\": " << (denoise_paths_agree ? "true" : "false")
               << ", \"gpu_wonly_denoise_ms\": " << s_wonly << ", \"gpu_wonly_matches_cpu\": " << (s_wonly > 0 ? (wonly_match ? "true" : "false") : "null")
               << ", \"gpu_denoise_ms\": " << s_gden << ", \"gpu_denoise_matches_cpu\": " << (s_gden > 0 ? (gden_match ? "true" : "false") : "null")
               << ", \"best_ticket\": " << st0.best << ", \"winners\": " << st0.winners << ", \"subtiles\": " << st0.subtiles
               << ", \"proof_bytes\": " << proof_bytes << ", \"proof_verifies\": " << (proof_ok ? "true" : "false") << "}";
            first = false;
            fflush(stdout);
        }
#ifdef DPW_HAVE_GPU
        if (gw) gpu_weight_free(gw);
#endif
    }
    js << "\n  ]\n}\n";
    std::ofstream(out_json) << js.str();
    printf("\nwrote %s\n", out_json.c_str());
    return 0;
}
