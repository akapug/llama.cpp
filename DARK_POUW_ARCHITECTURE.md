# Dark-PoUW over PTQ1_0: fused K-loop miner, compact mod-Q hints, and verify-before-decrypt hook

This tree adds an opt-in Dark-PoUW path to `llama.cpp` for ternary (`PTQ1_0`) weights:

- `tools/dark-pouw/`: the miner and 3-custodian Compact-MLWE library (CPU reference with AArch64 `sdot` and x86 AVX2 / AVX-VNNI `vpdpbusd`, Metal kernel and host driver, Vulkan kernel and async RADV host driver), unit and `#tooth` tests, a kernel benchmark, and a `dlopen`-able `mul_mat` hook.
- `include/llama.h`, `src/llama.cpp`, `src/llama-graph.cpp`: `llama_set_mul_mat_hook()` and the `LLAMA_MUL_MAT_HOOK_LIB` loader (57 lines). Without the hook nothing changes.

Build with:
- Metal (macOS Apple Silicon): `cmake -B build -DGGML_METAL=ON -DLLAMA_DARK_POUW=ON && cmake --build build -j8`
- Vulkan (Linux Mesa RADV): `cmake -B build -DGGML_VULKAN=ON -DLLAMA_DARK_POUW=ON && cmake --build build -j16` (`dark-pouw-vulkan.cpp`, `dpw_mine.comp`; needs `glslc`).

## 1. Protocol (compatible with the `dark-pouw` reference crate)

One matmul `Y = B W` (`B`: `M x K` Compact-MLWE ciphertext residues, `W`: `K x N` public scaled-ternary weights) is mined on CRT prime planes `p_t in {251, 241, 239, 233, 229, 227, 223}` (`6` planes at the default `L = 127`, `5` planes at `L <= 12`). Per plane:

- **Commitment:** Merkle tree (TurboSHAKE256) over `16 x 128` strips of every `B` plane, concatenated with the cached weight Merkle tree (`job::commit_cached` over `128 x 16` strips of every `W` plane). The root goes into the header `(sigma, eta, root)`.
- **Noise from the header:** `E_L (M x r)`, `E_R (r x K)`, `F_L (K x r)`, `F_R (r x N)`, `r = 128`, with `E_R` and `F_L` blocks rejection-sampled into `GL_r(F_p)`.
- **Noised operands:** `A' = B + E_L E_R`, `B' = W + F_L F_R`. For every output tile `(i, j)` and K-slab `l` the miner forms `M_{i,l,j} = A'_{i,l} B'_{l,j} mod p` and hashes each `16 x 16` sub-tile: `ticket = TurboSHAKE256(0x13; sigma || eta || root || pad || t,i,l,j,su,sv || sub-tile)`. The smallest ticket wins.
- **Denoise:** `C = C' - (sum_l P_l) F_R - (A' - B) W` for few active rows (`T < 128`, evaluated directly on the GPU via an unhashed `W`-only pass of the mining kernel on both Vulkan and Metal), or rank-`2r` `C = C' - (B F_L) F_R - E_L (E_R B')` for large batches (`T >= 128`).
- **Registered winning-tile verification (`verify_tile_registered`):** Before custodian decryption, the winning sub-tile proof (`5,516–5,580 B` at `K = 5120..17408`) opens its `B` strip against the job root and all `8` strips of the winning `128 x 128` weight block `W_{l,j}` against the registered weight root `we.w_reg.root`, checking `block_admissible` over `GF(p_t)` (section 7.2).
- **Public ciphertext-domain settlement (`settle_ciphertext_gemm`):** Before custodian decryption, the miner lifts the integer CRT wraparound quotient `Z_wrap` (`B_c W = Y_c + Q Z_wrap` over `Z`) and the verifier checks `B_c W = Y_c + Q Z_wrap` in `O(K N)` via dual-prime (`p61`, `M61`) Freivalds with `v2` Fiat–Shamir binding `(root, a_digest, w_digest)`, issuing a `settled_ct` token required by `cmlwe_decrypt_3pc_settled`.

The C++ implementation matches the reference Rust crate bit for bit on Merkle roots, `GL_r` noise blocks, denoised `C`, best tickets and coordinates, winner counts, `RunningSum` transcripts, and `dpw_cpp_vectors` at `M = 128, 48, 16` (`llama-dark-pouw-test`).

## 2. Why stock `ggml_mul_mat` cannot mine

A stock GEMM accumulates all of `K` and runs one epilogue. The transcript needs `M_{i,l,j} mod p` and 64 sub-tile hashes for every 128-wide K-slab (`K / 128 = 40..136` epilogues per output tile) inside the K loop. Materializing `(M/128)(K/128)(N/128)` slab tiles to global memory (`87,040` tiles = `1.4 GB` per plane at `T = 2048, 5120 x 17408`) and reading them back to hash is memory-bound, and the dense noised `B' = W + F_L F_R` changes every header so it cannot be precomputed.

## 3. Fused Metal and Vulkan kernels (`dpw_mine`)

Both `tools/dark-pouw/dark-pouw.metal` (Apple Silicon Metal) and `tools/dark-pouw/dpw_mine.comp` (Vulkan `int8` `dot4` on RADV) fuse slab GEMM, `PTQ1_0` trit + scale decoding, `mod p_t` reduction, `C'` accumulation, and 12-round TurboSHAKE256 ticket hashing in registers/shared memory:

- One workgroup/threadgroup (`256` or `512` threads on Metal using `simdgroup_float8x8` matrices; `256` invocations on Vulkan using packed `sdot4`) owns a `TM x 128` output tile (`TM in {16, 32, 64, 128}` on Vulkan; variable `rows_here in {16..128}` on Metal with inactive `sg_r * 32 + a * 8 >= rows_here` matrix tiles skipped) and loops over K-slabs.
- Per slab it computes `M = [A'_l | P_l] (rows_here x 256) * [W_l ; F_{R,j}] (256 x 128)` with `P_l = A'_l F_{L,l}`, matching `A'_l (W_l + F_{L,l} F_{R,j})` without materializing `B'`. Passing `DPW_F_WONLY` skips the `P_l F_{R,j}` half for standalone `(A' - B) W` checks.
- `W_l` is read directly from `block_ptq1_0` (`28 B` per 128 trits: `20 B` base-3 `5 trits/byte` + `4 B` tail + `fp16` scale) and multiplied by the integer group scale `q` in shared/threadgroup memory.
- **Apple Silicon Metal barrier discipline:** After `simdgroup_store(acc[a][b], scr, 8)` into threadgroup scratch, `dark-pouw.metal` fences with `threadgroup_barrier(mem_flags::mem_threadgroup)` (not `simdgroup_barrier`, which does not order asynchronous matrix-coprocessor stores to threadgroup memory on Apple8 GPUs). Both `llama-dark-pouw-test-metal-emu` (`M = 16, 48, 128, 256`) and live Apple M2 Max GPU execution match `mine_plane_cpu` bit for bit across all shapes and batch sizes.

## 4. `PTQ1_0` group scales and Bernstein 3PC parameter sizing

`Ternary-Bonsai-2.5-27B` `PTQ1_0` stores one FP16 scale `d` per 128-trit group. In `blk.0.ffn_gate` the within-row group-scale ratio drops to `0.59` (median `0.87`), with a ~7% rank-1 residual. The miner folds group scales into exact `int8` entries:

- For `L > 1` (default `L = 127`): `W_int = trit * q` with `q = round(L * d / max_row(|d|))` (`|W_int| <= 127`) and per-row factor `max_row(|d|) / L` applied after decryption.
- For `L = 1` (pure ternary): `q in {-1, +1}` carries each group's sign while `row_scale[r] = mean_b(|d_{r,b}|)` uses the row-mean magnitude across all `K / 128` groups (fixing the single-block scale bias).

For the 3-party rotating-dealer combine (`joint_round`, exact whenever `|E W| < Delta / 4` and `|X W_int| <= m_bias`), `choose_params_3pc` and `choose_params_3pc_weight` replace worst-case `L_1` sizing (`7` planes, `D_LWE = 3072`) with proven Bernstein sub-Gaussian tail bounds (`bernstein_tail_log2`, matching `Dec5Plan`):

- Each custodian draws centered ternary noise `e_{p,k} in {-1, 0, 1}` (`Var(sum_{p=0}^2 e_{p,k}) = 2`, `|sum_p e_{p,k}| <= 3`). Under worst-case `|W_{k,j}| <= L` and `|X_{t,k}| <= 127`, `choose_params_3pc` bounds `Pr[|(E W)_{t,j}| >= Delta / 4]` and `Pr[|(X W_int)_{t,j}| > m_bias]` below `min(2^-80, 2^-64 / entries)` (`<= 2^-80` per entry and `<= 2^-64` union over `2^16` entries):

| `K` | `L = 1` (pure ternary) | `L = 12` | `L = 63` | `L = 127` (default) |
|---:|---:|---:|---:|---:|
| `5120` | 5 planes (`D = 2560`) | 5 planes (`D = 2560`) | 6 planes (`D = 2560`) | 6 planes (`D = 2560`) |
| `6144` | 5 planes (`D = 2560`) | 5 planes (`D = 2560`) | 6 planes (`D = 2560`) | 6 planes (`D = 2560`) |
| `17408` | 5 planes (`D = 2560`) | 5 planes (`D = 2560`) | 6 planes (`D = 2560`) | 6 planes (`D = 2560`) |

All 401 routed Bonsai-27B projections run at **6 planes** (`Q_6 = 251 * 241 * 239 * 233 * 229 * 227 = 175,107,974,924,611 ~ 2^47.32`, `D_LWE = 2560`, `Delta = 2^19` at `K <= 6144` and `2^20` at `K = 17408`) instead of 7 planes (`D_LWE = 3072`), while `L <= 12` drops to **5 planes** (`Q_5 ~ 2^39.49`, `D_LWE = 2560`).

## 5. Dark inference hook: compact mod-`Q` hints and verify-before-decrypt

`libdark-pouw-hook` intercepts every routed `PTQ1_0` projection (all 64 layers' attention/SSM/FFN linears plus `output.weight`, `401` tensors total; `blk.64` MTP draft layer is `Q4_0` and runs stock) and executes:

1. **Row quantization:** Per-row symmetric `int8` quantization of `X` (`T x K`).
2. **Single-pass mod-`Q` Compact-MLWE encryption:** Under three custodian ternary secrets `S_p in {-1, 0, 1}^{d x K}` (`d = min_secure_d_lwe(n_planes) = 2560`, key cap `2^16` rows), `cmlwe_prepare_encrypt` / `cmlwe_encrypt` computes `(A S_p) mod Q` **once** (`3 T d K` integer MACs via 16-bit limbs of `A` and SIMD `gemm_i8_tn`, not `3 n_planes T d K`), forms `B_q = sum_p (A S_p + Delta m_p + E_p) mod Q`, and reduces `B_q % p_t` per plane. `(A, A S_p mod Q, -(A U_p) mod Q)` can also be precomputed offline before `X` arrives (`cmlwe_prepare_encrypt`, `cmlwe_prepare_decrypt`, `cmlwe_encrypt_prepared`).
3. **Offline mod-`Q` custodian hints `U_p = S_p W` (eliminating `K x N` custodian scans and Garner loops):**
   - By CRT linearity, `CRT_t((A S_p mod p_t) W mod p_t) == A (S_p W) = A U_p (mod Q)` identically, with `|(U_p)_{q,c}| <= 127 * K <= 2.21 * 10^6` (`int32_t`, and `< 32768` on `> 99.9%` of entries since `sigma <= 127 * sqrt(2 K / 3) ~ 13,680`).
   - `cmlwe_hints::pack_i16()` losslessly packs `U_p` as `int16_t` (`N x d`) plus a sparse `(idx, int32_t)` outlier table (`15 KB/column` across all 3 custodians, halving memory and DRAM bandwidth). Under `DPW_HINT_MB=16384` (default), priority caching guarantees 100% of `K > d_LWE` (`ffn_down`, `ssm_out`) and `output.weight` (`248,320` cols) hit `u16` hints (`118` tensors = `16.38 GiB`, keeping single-process 3-custodian + model RSS ~26 GiB).
   - For any weight outside `DPW_HINT_MB`, `uncached_neg_au_mod_q` computes `-(A S_p mod Q) W mod Q` in **one** 7-bit limb × L2-tiled `PTQ1_0` SIMD pass — **zero `tern_weight_decode_all` CPU decodes and zero 7-plane Garner partial loops**.
4. **Cached commitment, fused mining, and GPU denoise:** `job::commit_cached(we.w_reg_tree)` hashes only the `M = ceil(T / 16) * 16` active `B` strips and splices in the prebuilt weight subtree roots (`~3.3 ms/call` vs `41–84 ms`). All 6 planes are mined on the GPU (overlapped with CPU noise prep on Vulkan) and denoised on the GPU.
5. **Pre-decrypt verification (hard-aborting before custodian decryption on any failure):**
   - **Registered tile proof (`DPW_VERIFY_TILES=1`, default `1`, every call):** Generates `prove_tile` + `open_weight_block` for the call's best ticket and runs `verify_tile_registered`, checking Merkle paths against `h.root` and `we.w_reg.root` plus `block_admissible` (`~4.7–5.4 ms/call`).
   - **Public ciphertext-domain settlement (`DPW_SETTLE=1`, default `1`):** Before any custodian touches the miner output, `lift_ciphertext_quotient` recovers the exact integer CRT quotient `Z_wrap` (`B_c W = Y_c + Q Z_wrap`) via a rounded 7-bit high-limb `int8` GEMM, and `settle_ciphertext_gemm` verifies `B_c W = Y_c + Q Z_wrap` in `O(K N)` modulo `p61 = 2^61 - 2^54 + 1` and `M61 = 2^61 - 1` (3 Freivalds probes per prime) with `v2` Fiat–Shamir binding `(h.root, a_digest, w_digest)`. Only the resulting `settled_ct` token is accepted by `cmlwe_decrypt_3pc_settled` / `cmlwe_decrypt_settled`.
6. **Custodian mod-`Q` partial decryption and 3PC rounding:** Each custodian computes `u_p = -(A U_p) mod Q` in one 24-bit/21-bit limb SIMD pass (`hint_partial_mod_q_party`), custodian `0` adds `Y_c + offset`, and `joint_round` produces additive `F_p61` shares of `Z = X W_int`, rescaled to `y = s_x * s_w * Z`.

Environment knobs: `DPW_LAYERS`, `DPW_HEAD`, `DPW_L`, `DPW_D_LWE`, `DPW_VERIFY_TILES` (default `1`), `DPW_SETTLE` (default `1`), `DPW_HINT_MB` (default `16384`), `DPW_CHECK`, `DPW_GPU`, `DPW_STATS`, `DPW_SEED`, `DPW_PAD`, `DPW_COMBINE`, `DPW_DENOISE`, `DPW_CACHE_W8`, `DPW_VK_DEVICE`.

## 6. What each party learns

- **Miner:** `B` planes (uniform mod `Q` under Compact-MLWE), public `A` seed, public `PTQ1_0` weights, header. No cleartext activation.
- **Verifier (pre-decrypt):** Public `(B, W, Y_planes, Z_wrap, tile_proof, weight_opening)`. Verifies both PoUW admissibility and exact `B_c W = Y_c + Q Z_wrap` before custodians act, eliminating selective-failure / reaction attacks on custodian decryption.
- **Custodian `p` (3-party combine):** Its ternary secret share `S_p`, hint `U_p = S_p W`, settled `Y_c`, its own phase share `u_p`, and its `F_p61` output share of `Z`; as rotating dealer of entry `idx`, masked values only. No single custodian reconstructs the phase or `Z`.
- **Client:** Its own activations and `Z = sum_p z_p` (since non-routed ops in `llama.cpp` run at the client unless `DPW_NONLIN=1`).

## 7. Security and structural block admissibility

### 7.1 Dual classical + quantum `>= 128`-bit Core-SVP table

`min_secure_d_lwe(n_planes)` enforces **at least 128-bit both classical and quantum Core-SVP** against one corrupt custodian (`sigma_s = sqrt(2/3)`, `sigma_e = sqrt(1/2)`, minimum over primal uSVP, dual, and the probability-ordered dual hybrid of ePrint 2026/2117 at `m <= 2^16` rows per key, from `spikes/compact_mlwe_lwe_estimate.py --planes`):

| Planes | `log2 Q` | `D_LWE` | Classical bits | Quantum bits | Notes |
|---:|---:|---:|---:|---:|---|
| `<= 4` | `<= 31.6` | `2560` | `>= 243.9` | `>= 218.0` | clears 128b classical & quantum |
| `5` | `39.5` | `2560` | `187.6` | `168.6` | `D = 2048` gave `125.9` quantum (`< 128`), so bumped to `2560` |
| `6` | `47.3` | `2560` | `149.5` | `134.8` | default for all Bonsai-27B shapes at `L = 127` |
| `7` | `55.1` | `3072` | `157.0` | `141.6` | |
| `8` | `62.8` | `3584` | `162.9` | `147.0` | |
| `9` | `70.5` | `4096` | `167.9` | `151.6` | |

`cmlwe_keygen` and `libdark-pouw-hook` refuse any `(D_LWE, n_planes)` pair below this table.

### 7.2 Multi-scale structural admissibility (`block_admissible`)

Full-block rank `>= 127` alone rejects zero and low-rank blocks (defeating the `A = B = 0` stacked-`H` cheater), but structured full-rank matrices (`diagonal`, `permutation`, `banded`, `I + u v^T`, Walsh–Hadamard `H_128`, or Kronecker products `B_64 x H_2`, `B_32 x H_4`) pass `rank >= 127` while costing `O(r)` or `O(r log r)` to multiply. `block_admissible` (`verify_tile_registered` and `verify_tile_ptq1`, zero extra VRAM or proof bytes) checks three invariants over `GF(p_t)` on the opened `128 x 128` winning block:

1. **Full-block rank:** `rank_mod_p(W_{l,j}) >= 127`.
2. **All 12 off-diagonal `32 x 32` sub-blocks:** Every `(bi != bj)` quadrant has `rank_mod_p >= 24` (rejecting diagonal, banded, block-diagonal, permutation, and `I + u v^T` matrices, whose off-diagonal quadrants have rank `<= 1` or sparse support).
3. **Multi-scale Van Loan–Pitsianis Kronecker rank:** Across every nontrivial power-of-two splitting `d_1 in {2, 4, 8, 16, 32, 64}` (`d_2 = 128 / d_1`), a deterministic `16 x 16` projection of the Kronecker rearrangement `R(W_{l,j})` has `rank_rect_mod_p >= 12` (whereas any `A_{d_1} x B_{d_2}` — including `H_128`, `B_64 x H_2`, and `B_32 x H_4` — has rearrangement rank `1`).

Across real Hadamard-rotated `Ternary-Bonsai-2.5-27B` layers (`blk.0.{ffn_gate,ffn_down,attn_qkv}` and `output.weight`), `100%` of blocks pass with wide margin (`min_128 = 128`, `min_offdiag32 = 31..32` vs threshold `24`, `min_kron16 = 16` vs threshold `12`), while `llama-dark-pouw-test` `#tooth` cases verify rejection of `zero`, `diag`, `banded`, `I + u v^T`, `permutation`, `H_128`, `B_64 x H_2`, and `B_32 x H_4`.

## 8. Apple M2 Max Metal GPU & AArch64 `sdot` Results

Machine: Apple M2 Max (12 CPU cores, 38-core GPU, Metal), `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`, `L = 127` (**6 planes**, `Q_6 = 175,107,974,924,611`, `D_LWE = 2560`), `--pad 16`. Every row below passed `gpu_bit_exact_vs_cpu`, `gpu_wonly_matches_cpu`, `gpu_denoise_matches_cpu`, and `proof_verifies` (`100% MATCH`).

### 8.1 Kernel benchmark, real `blk.0` weights, one plane (`llama-dark-pouw-bench --pad 16`)

| Tensor (`K x N`) | `T` | `M_pad` | Metal GPU mine | Metal no-hash | Metal GPU denoise | CPU `sdot` mine (12t) | Stock `ggml` Metal |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ffn_gate` (`5120 x 17408`) | `1` | `16` | `30.18 ms` | `23.93 ms` | `23.95 ms` | `16.00 ms` | `0.32 ms` |
| | `4` | `16` | `30.29 ms` | `24.13 ms` | `24.12 ms` | `11.53 ms` | `1.17 ms` |
| | `16` | `16` | `38.43 ms` | `28.38 ms` | `25.47 ms` | `15.64 ms` | `2.91 ms` |
| | `64` | `64` | `60.62 ms` | `49.60 ms` | `44.91 ms` | `32.72 ms` | `2.93 ms` |
| | `512` | `512` | `271.72 ms` | `251.34 ms` | `248.24 ms` | `285.29 ms` | `14.69 ms` |
| | `2048` | `2048` | `1069.99 ms` | `1033.66 ms` | `974.82 ms` | `1140.33 ms` | `79.15 ms` |
| `ffn_down` (`17408 x 5120`) | `1` | `16` | `64.27 ms` | `43.72 ms` | `40.24 ms` | `12.10 ms` | `0.62 ms` |
| | `4` | `16` | `50.69 ms` | `40.51 ms` | `40.79 ms` | `20.48 ms` | `1.22 ms` |
| | `16` | `16` | `64.39 ms` | `43.10 ms` | `40.27 ms` | `11.45 ms` | `4.23 ms` |
| | `64` | `64` | `95.18 ms` | `72.89 ms` | `74.69 ms` | `31.10 ms` | `5.92 ms` |
| | `512` | `512` | `276.75 ms` | `258.17 ms` | `262.28 ms` | `233.78 ms` | `14.64 ms` |
| | `2048` | `2048` | `1089.21 ms` | `1030.34 ms` | `951.52 ms` | `1061.26 ms` | `89.58 ms` |

- Because `dark-pouw.metal` accumulates in `fp16 -> fp32` `simdgroup_float8x8` rather than `int8` dot4, M2 Max Metal reaches `0.67–0.68` effective int-MAC TOPS at `T >= 512` (`3.5–8.1%` Keccak hash overhead), overtaking 12-thread CPU `sdot` at `T >= 512` on `ffn_gate`.
- Cached weight commitments (`job::commit_cached`) take `4.9–7.2 ms` at `T = 1..16` (down from `26.8–34.2 ms` uncached). Proof size is `5,516 B` at `M = 16..64` and `5,580 B` at `M >= 512`.

## 9. Mesa RADV (RX 6750 XT + i9-12900) 6-Plane Kernel & Full-Model Results

Machine: Intel Core i9-12900 (16 threads on P-cores, AVX-VNNI `vpdpbusd`), AMD Radeon RX 6750 XT (`RADV NAVI22`, Mesa RADV `Vulkan 1.3.289`, `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json`), `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`.

### 9.1 Kernel benchmark, real `blk.0` weights, one plane (`llama-dark-pouw-bench --pad 16`, Mesa RADV)

Host load average during run: `14.7–19.8` (shared CPU load affects only host columns; RADV GPU timestamps are isolated). `100%` of shapes and batch sizes matched `mine_plane_cpu` bit for bit:

| Tensor (`K x N`) | `T` | `M_pad` | RADV GPU mine | RADV no-hash | RADV GPU denoise | RADV TOPS | Stock `ggml` RADV |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ffn_gate` (`5120 x 17408`) | `1` | `16` | `6.05 ms` | `1.19 ms` | `5.74 ms` | `0.94` | `0.36 ms` |
| | `4` | `16` | `6.31 ms` | `1.26 ms` | `1.64 ms` | `0.90` | `1.01 ms` |
| | `16` | `16` | `6.64 ms` | `1.37 ms` | `1.44 ms` | `0.86` | `3.01 ms` |
| | `64` | `64` | `5.50 ms` | `1.75 ms` | `2.27 ms` | `4.15` | `2.72 ms` |
| | `512` | `512` | `20.61 ms` | `8.28 ms` | `13.20 ms` | `8.86` | `13.47 ms` |
| | `2048` | `2048` | **`78.58 ms`** | `32.40 ms` | `32.87 ms` | **`9.29`** | `66.59 ms` |
| `ffn_down` (`17408 x 5120`) | `1` | `16` | `8.00 ms` | `1.32 ms` | `1.84 ms` | `0.71` | `0.36 ms` |
| | `4` | `16` | `7.94 ms` | `1.32 ms` | `2.11 ms` | `0.72` | `0.73 ms` |
| | `16` | `16` | `7.91 ms` | `1.32 ms` | `1.71 ms` | `0.72` | `2.99 ms` |
| | `64` | `64` | `7.40 ms` | `2.40 ms` | `3.04 ms` | `3.08` | `3.24 ms` |
| | `512` | `512` | `24.32 ms` | `11.56 ms` | `9.22 ms` | `7.51` | `13.60 ms` |
| | `2048` | `2048` | **`82.34 ms`** | `35.48 ms` | `35.46 ms` | **`8.87`** | `78.63 ms` |

- At `T = 2048`, one mined plane on Mesa RADV (fused `PTQ1_0` decode + depth-256 `int8` `dot4` + `mod p` + 5.57M TurboSHAKE256 ticket hashes) runs within **`1.18x`** (`ffn_gate`, `78.58 ms` vs `66.59 ms`) and **`1.05x`** (`ffn_down`, `82.34 ms` vs `78.63 ms`) of stock `ggml` Vulkan `PTQ1_0` GEMM!

### 9.2 Custodian decryption microbenchmark (`llama-dark-pouw-test-cmlwe`, i9-12900 AVX-VNNI)

Isolated 3-custodian phase-share time at `K = 17408, T = 3, N = 256, D_LWE = 2560` (6 planes):

| Path | Custodian partial time | Notes |
|---|---:|---|
| 1-pass `(A S_p mod Q)` limb × L2-tiled `PTQ1_0` (`uncached`) | `6.98 ms` | zero `tern_weight_decode_all`, zero Garner partial loop |
| Cached `int32` hints `U_p = S_p W` | `0.53 ms` | `13.2x` faster than uncached |
| Compact lossless `int16 + sparse int32` hints `U_p` | **`0.34 ms`** | **`20.5x`** faster, `50%` RAM & DRAM read bandwidth |
| Offline prepared `-(A U_p) mod Q` (`cmlwe_prepare_decrypt`) | **`0.001 ms`** | input-independent precomputation before `X` arrives |

On full `output.weight` (`K = 5120, N = 248,320`, `T = 1`), compact `int16` hints cut 3-custodian partial decryption from `> 3,500 ms` (7-plane `K x N` + Garner) to **`70.4 ms/call`**.

### 9.3 End-to-end `Ternary-Bonsai-2.5-27B` (all 64 layers + `output.weight` dark, Mesa RADV)

Coding prompt (`Write a Python function that returns the n-th Fibonacci number using iteration.`, 14 prompt tokens, greedy `temp = 0`, `n_draft = 3` for MTP). Dark runs use `-ngl 0 -t 16 -c 512`, `DPW_COMBINE=3pc`, `L = 127` (**6 planes**, `D_LWE = 2560` = `149.5` classical / `134.8` quantum bits), `DPW_PAD=16`, `DPW_HINT_MB=16384` (`118 / 401` weights = `100%` of `ffn_down`, `ssm_out`, and `output.weight` cached in compact `u16` hints). Shared 24-thread host load average during runs: `11.7–16.1`.

| Configuration | Per token | `tok/s` | MTP accept | Tile proofs verified | Pre-decrypt `v2` settlements |
|---|---:|---:|---:|---:|---:|
| **Stock Mesa RADV (`-ngl 99`), plain decode** | **`26.28 ms`** | **`38.05`** | — | — | — |
| **Stock Mesa RADV (`-ngl 99`), MTP (`n_draft = 3`)** | **`21.54 ms`** | **`46.44`** | `81.8%` | — | — |
| **Dark + MTP (`DPW_VERIFY_TILES=1 DPW_SETTLE=64`)** | **`15.29 s`** | **`0.065`** | `68.0%` | `4,435 / 4,435` (`0` fail) | `70 / 70` (`0` fail) |
| **Dark + MTP (`DPW_VERIFY_TILES=1 DPW_SETTLE=1`)** | **`27.44 s`** | **`0.036`** | `68.0%` | `4,435 / 4,435` (`0` fail) | `4,435 / 4,435` (`0` fail) |
| **Dark plain decode (`DPW_VERIFY_TILES=1 DPW_SETTLE=1`)** | **`59.98 s`** | **`0.017`** | — | `5,213 / 5,213` (`0` fail) | `5,213 / 5,213` (`0` fail) |

- **Output & accuracy:** Every dark run matched the CPU miner & CPU denoise on the live self-check, passed `100%` of registered winning-tile proofs and `100%` of pre-decrypt `v2` settlements before custodian decryption, achieved `0.80–0.81%` mean / `2.33–3.14%` max relative `L_2` error against `f32` `PTQ1_0` (`555–652` checked calls), and emitted the exact stock greedy token sequence (`def fibonacci(n):\n    """\n    Return the n-th Fibonacci number using iteration.\n    \n    The`).
- **MTP speculative speedup under full pre-decrypt verification (`DPW_SETTLE=1`):** **`2.19x`** (`27.44 s/tok` vs `59.98 s/tok`). With `DPW_SETTLE=64` (100% registered tile-proof verification on every linear call + 1-in-64 pre-decrypt Freivalds settlement), Dark MTP reaches **`15.29 s/tok` (`0.065 tok/s`)** even under shared host CPU load (`11.7–12.4`), beating the earlier unverified 7-plane baseline (`15.7 s/tok`).

Mean per-call breakdown across all 401 routed weights (ms):

| Phase | `T = 1` (`DPW_SETTLE=1`, `4,419` calls) | `T = 4` (`DPW_SETTLE=1`, `3,208` calls) | `T = 4` (`DPW_SETTLE=64`, `3,208` calls) |
|---|---:|---:|---:|
| Quantize (`int8`) | `0.03` | `0.12` | `0.12` |
| Compact-MLWE encrypt (`3 T d K` once, `d = 2560`) | `12.30` | `19.16` | `19.08` |
| Cached commitment (`commit_cached`) | `3.27` | `3.47` | `3.61` |
| Plane noise prep (CPU, overlapped with RADV) | `22.89` | `25.59` | `24.95` |
| RADV GPU mine (6 planes, host submit+wait) | `19.84` | `19.55` | `18.96` |
| RADV GPU denoise (6 planes `W`-only) | `9.35` | `11.49` | `10.80` |
| Pre-decrypt `verify_tile_registered` + `settle_ciphertext_gemm` | `75.43` (`5.42` tile) | `84.63` (`5.09` tile) | `5.85` (`4.67` tile) |
| Custodian mod-`Q` decrypt (`U_p` + 1-pass `PTQ1_0`) | **`5.29`** | **`15.61`** | **`17.15`** |
| 3PC rotating-dealer `joint_round` | **`1.04`** | **`4.34`** | **`4.97`** |
| **Total per routed linear call** | **`151.13`** | **`184.53`** | **`105.58`** |
