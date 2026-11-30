# Dark-PoUW over PTQ1_0: fused K-loop miner and dark inference hook

This tree adds an opt-in Dark-PoUW path to llama.cpp for ternary (PTQ1_0) weights:

- `tools/dark-pouw/`: the miner library (CPU reference with NEON int8 `sdot`, Metal kernel and host driver), tests, a benchmark, and a dlopen-able mul_mat hook.
- `include/llama.h`, `src/llama.cpp`, `src/llama-graph.cpp`: `llama_set_mul_mat_hook()` and the `LLAMA_MUL_MAT_HOOK_LIB` loader (57 lines). Without the hook nothing changes.

Build with `cmake -B build -DGGML_METAL=ON -DLLAMA_DARK_POUW=ON && cmake --build build -j8` (Metal), or
`-DGGML_VULKAN=ON -DLLAMA_DARK_POUW=ON` for the Vulkan miner (`dark-pouw-vulkan.cpp`, `dpw_mine.comp`; needs `glslc`).

Measured numbers are in `results_dark_pouw_metal.json` and in section 8.

## 1. Protocol (compatible with the dark-pouw reference crate)

One matmul `Y = A W` (A: `M x K` ciphertext residues, W: `K x N` public ternary weights) is mined on prime planes `p_t in {251, 241, 239, 233, 229, 227, 223}`. Per plane:

- Commitment: Merkle tree (TurboSHAKE256) over `16 x 128` strips of every A plane, then `128 x 16` strips of every W plane. The root goes into the header `(sigma, eta, root)`.
- Noise from the header: `E_L (M x r)`, `E_R (r x K)`, `F_L (K x r)`, `F_R (r x N)`, `r = 128`, with the `E_R` and `F_L` blocks rejection-sampled into `GL_r(F_p)`.
- Noised operands `A' = A + E_L E_R`, `B' = W + F_L F_R`. For every output tile `(i, j)` and K-slab `l` the miner forms `M_{i,l,j} = A'_{i,l} B'_{l,j} mod p` and hashes each `16 x 16` sub-tile: `ticket = TurboSHAKE256(0x13; sigma || eta || root || pad || t,i,l,j,su,sv || sub-tile)`. The smallest ticket wins.
- Denoise: `C = C' - (A F_L) F_R - E_L (E_R B')`, rank-2r, only for the `T` active rows.
- `WinningTileProof`: the A and W strips, their Merkle paths and the `16 x 16` sub-tile (5,580 bytes at `K = 5120..17408`). The verifier recomputes the noised strips in `O(r^2)`.

The C++ implementation matches the crate bit for bit: Merkle root, `GL_r` noise blocks, denoised C, best ticket and its coordinates, winner count, RunningSum transcript, stacked-H cheater, proof verify and reject (`llama-dark-pouw-test`, two shapes, two primes, vectors produced by the crate itself).

## 2. Why stock `ggml_mul_mat` cannot mine

A stock GEMM accumulates all of K and runs one epilogue. The transcript needs `M_{i,l,j} mod p` and a hash for every 128-wide K-slab, i.e. `K/128 = 40..136` epilogues per output tile, inside the K loop. Doing it with stock kernels means writing `(M/128)(K/128)(N/128)` partial tiles to memory (for `T = 2048`, `5120 x 17408`: 87,040 tiles, 1.4 GB per plane) and reading them back to hash. The noised `B' = W + F_L F_R` is dense and changes with every header, so it cannot be precomputed either.

## 3. The fused kernel

`dpw_mine` (`tools/dark-pouw/dark-pouw.metal`; the CPU miner `mine_plane_cpu` has the same structure):

- One threadgroup (512 threads, 16 simdgroups of 32 x 32; 256-thread variant as fallback) owns a `128 x 128` output tile of one plane and loops over the K-slabs.
- Per slab it computes `M = [A'_l | P_l] (128 x 256) * [W_l ; F_{R,j}] (256 x 128)` with `P_l = A'_l F_{L,l}`. This equals `A'_l B'_l` because `A'_l (W_l + F_{L,l} F_{R,j}) = A'_l W_l + (A'_l F_{L,l}) F_{R,j}`, so `B'` is never formed.
- The `W_l` half is read straight from the `block_ptq1_0` bytes (28 B per 128 trits; slab l of weight row n is exactly block `(n, l)`) and decoded into threadgroup memory. Integer group scales `q` multiply the trits in the same step.
- Operands are centered residues (`|v| <= 125`, `|w| <= 127`), held as fp16, accumulated in fp32 by `simdgroup_multiply_accumulate`. The sum is bounded by `128*125*127 + 128*125*125 < 2^22`, so it is exact.
- After each slab: `mod p` of all 16,384 entries into a threadgroup byte tile, `C' += M mod p` kept in registers, 64 TurboSHAKE256 tickets (2 Keccak-p[1600,12] each, from the prefix midstate), best `(ticket, l, sub-tile)` and winner count kept in registers. Nothing per slab goes to device memory.
- Threadgroup memory: `sa` 4 KB + `sb` 4 KB + byte tile 16 KB = 24 KB.

Verification without a GPU in this session:

- `llama-dark-pouw-test-metal-helpers` compiles the shader's Keccak, ticket tail and trit decoder as C++ and checks them against the reference.
- `llama-dark-pouw-test-metal-emu` / `-256` compile the real `dpw_mine` source as C++. Simdgroup matrices and barriers are shimmed, and every GPU thread runs as an OS thread (512 or 256 per threadgroup). C' and every per-tile result match `mine_plane_cpu` (product-tile, running-sum, integer scales).
- On a Metal machine, `llama-dark-pouw-bench` and the hook compare the GPU transcript with the CPU reference and report GPU numbers only when they match.

## 4. Real Bonsai weights are not pure ternary

`Ternary-Bonsai-2.5-27B` PTQ1_0 has one FP16 scale per 128-group. In `blk.0.ffn_gate` the within-row ratio of group scales goes down to 0.59 (median 0.87). The scale matrix is close to rank 1 (`sigma_2 / sigma_1 = 0.012`), but the rank-1 residual is about 7%. A pure ternary GEMM drops these scales and computes a different model.

The miner folds them in as integers: `W_int = trit * q`, `q = round(L * d / max_row(d))`, with the per-row `max_row(d) / L` applied after decryption. Plane count follows from the worst-case decryption bound `Q > 2 (Delta K x_max L + 3 K L)`, `Delta > 6 K L`, `x_max = 127`:

| K | L = 1 (pure ternary) | L = 15 | L = 63 | L = 127 |
|---|---|---|---|---|
| 5120 | 5 | 6 | 6 | 7 |
| 6144 | 5 | 6 | 7 | 7 |
| 17408 | 5 | 6 | 7 | 7 |

So the 5-plane `Q5 = 251*241*239*233*229` setting holds for |W| <= 1 only. The default here is L = 127 (7 planes, `Q7 = 2^55.1`); it keeps `|W_int| <= 127`, which the integer settlement assumes. Measured end to end, the error of a dark matmul vs the f32 PTQ1_0 product is 0.77% mean and 2.3% max per call (int8 activations and 7-bit group scales together).

## 5. Dark inference hook

`llama_set_mul_mat_hook()` takes `{want, compute, user_data}`. At graph build `build_lora_mm` asks `want(w)` for each PTQ1_0 weight and emits a `GGML_OP_CUSTOM` node instead of `ggml_mul_mat`. `llama_backend_init()` loads a hook from `LLAMA_MUL_MAT_HOOK_LIB`, so the stock tools (`llama-completion`, `llama-batched-bench`, `llama-speculative-simple`, `llama-server`) run the dark path unchanged.

`libdark-pouw-hook` does, per routed matmul (all 64 layers' PTQ1_0 projections and `output.weight`; the MTP block `blk.64` is Q4_0 and stays stock):

1. int8 quantization of each activation row.
2. Compact Matrix-LWE encryption, `D_LWE = min_secure_d_lwe(n_planes)` (3072 at the default 7 planes, see section 7), under three custodian key shares: `B = sum_p (A S_p + Delta m_p + E_p) mod Q` with additive message shares `m_p` and `e_p in {-1,0,1}`. A key encrypts at most 2^16 rows, then the custodians make a fresh one.
3. The miner sees only `B` (uniform residues), commits, derives the header, mines every plane, denoises the `T` active rows. The job has `M = ceil(T / 16) 16` rows (section 9.2).
4. Custodian p computes its partial `G_p W` from its own `G_p = A S_p` and reduces it by CRT to a share of the phase mod `Q` (custodian 0 also adds the miner's output and the public rounding offset). The rotating-dealer joint rounding of the reference crate turns the three shares into `F_p61` shares of `Z = X W_int` (section 9.3). The client adds the three shares (`DPW_COMBINE=client`: the client subtracts the partials, runs CRT and rounds, as before).
5. Optional Freivalds settlement of `Z = X W_int` over the integers, modulo `p61 = 2^61 - 2^54 + 1` and `M61 = 2^61 - 1` (3 probes each, hashed from the claim and the header root).
6. `y = s_x * s_w * Z`.

Environment knobs: `DPW_LAYERS`, `DPW_HEAD`, `DPW_L`, `DPW_D_LWE`, `DPW_SETTLE`, `DPW_CHECK`, `DPW_GPU`, `DPW_STATS`, `DPW_SEED`, `DPW_PAD`, `DPW_COMBINE`, `DPW_DENOISE`, `DPW_CACHE_W8`, `DPW_VK_DEVICE` (see the header of `dark-pouw-hook.cpp`).

## 6. What each party learns

- Miner: `B` planes, public `A` seed, weights, header. No activation in the clear.
- Custodian p: its key share `S_p`, `G_p`, the miner output. Its partial alone does not decrypt.
- Custodian p (3-party combine): its own phase share and its `F_p61` share of `Z`; as dealer of an entry, masked values only. No custodian reconstructs the phase `Delta Z + E W` or `Z`.
- Client: everything about its own activations, and `Z` (the sum of the three shares), because the rest of the llama.cpp forward is cleartext at the client. With `DPW_COMBINE=client` it also sees the phase.

## 7. Caveats

- `D_LWE` follows the plane count. A fixed `D_LWE = 2048` gives 110 bits at 6 planes and 90 bits at 7 planes against one corrupt custodian. `min_secure_d_lwe(n_planes)` is the smallest dimension with at least 128-bit classical core-SVP against one corrupt custodian (it strips its own share and faces two: `sigma_s = sqrt(2/3)`, `sigma_e = sqrt(1/2)`), minimum over primal uSVP, dual and the probability-ordered dual hybrid of ePrint 2026/2117, `m <= 2^16` samples per key. Classical bits from the reference crate's `spikes/compact_mlwe_lwe_estimate.py --planes`:

  | planes | `log2 Q` | `D_LWE` | classical | quantum | at `D_LWE - 512` |
  |---|---|---|---|---|---|
  | <= 4 | <= 31.6 | 2048 | >= 183.6 | >= 164.7 | |
  | 5 | 39.5 | 2048 | 139.7 | 125.9 | 94.2 |
  | 6 | 47.3 | 2560 | 149.5 | 134.8 | 110.4 |
  | 7 | 55.1 | 3072 | 157.0 | 141.6 | 122.7 |
  | 8 | 62.8 | 3584 | 162.9 | 147.0 | 132.1 |
  | 9 | 70.5 | 4096 | 167.9 | 151.6 | 140.2 |

  Keygen refuses any `(D_LWE, n_planes)` below the table. `DPW_D_LWE=0` (the default) takes the table value per weight; a positive `DPW_D_LWE` is used for every weight and aborts at weight load if it is below the table for that weight's plane count; larger values are allowed. Encryption cost grows linearly in D; mining does not change. The 5-plane row is 125.9 bits quantum (0.265 beta).
- Padding: before section 9.2 the miner worked on `M = ceil(T / 128) * 128` rows, so a `T = 1` decode step cost the same as `T = 128`. Jobs now have `M = ceil(T / 16) 16` rows. At small `T` the denoise of the rank-`M` noise costs about as much as the useful product (`(A' - A) W` is `T x K x N`), so a dark matmul still has a large per-call cost and MTP verification keeps most of its gain (section 9.4).
- Stacked-H cheater: on a job of its own with `A = B = 0`, a miner can mine `H_{i,l} F_{R,j}` (depth 128, no weights, no denoise). On such unbound jobs honest/cheater mining time measured 1.346-1.670 on CPU (the eight `cheater_ratio_cpu` values behind the `cheater` column of 8.1). `verify_tile_registered` now requires the proof to open the whole winning weight block `W_{l,j}` (all 8 strips of plane `t`) against the registered weight's root (`register_weight`, the same root as the reference crate's `weight_binding::WeightTree`), and computes that block's rank mod `p_t` itself: below `128 - 1` the proof is rejected (every block of Bonsai 27B layer 0 has rank at least 127). `test-dark-pouw` checks that the cheater's zero-job proof passes `verify_tile` and fails `verify_tile_registered`, including with the cheater's own record and opening (an earlier version trusted a rank integer stored in the record, which the cheater could set; the test replicates that check and shows it accepting). This is a filter: it rejects zero blocks, where the stacked factorization is exact, and blocks of rank below 127. A structured block that passes it (a permutation, a diagonal with up to 8 zeros) is still nearly free to multiply, for every miner of that weight; it is not a lower bound on computing the tiles.
- Metal: written and emulator-checked, not executed on GPU hardware in this session (see section 8).

## 8. Results

Machine: Apple M2 Max (12 CPU cores), `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`, L = 127 (7 planes), `D_LWE = 2048`. Raw data: `results_dark_pouw_metal.json`.

**Metal GPU numbers: none.** The session that produced these results ran in a process context that cannot reach `MTLCompilerService` (XPC lookup error 141). No Metal library can be built there; stock llama.cpp also fails to start its Metal backend there. All numbers below are CPU. `tools/dark-pouw/run-metal.sh model.gguf` produces the GPU set from a normal Terminal session. It reports GPU numbers only when the GPU transcript equals the CPU reference.

### 8.1 Kernel, real `blk.0` weights, one plane (CPU, NEON `sdot`, 12 threads)

`cheater` is the stacked-H miner on its own `A = B = 0` job, measured before weight binding; under `verify_tile_registered` its tickets are not valid.

| tensor (K x N) | T | fused mine | no hash | hash overhead | stock ggml PTQ1_0 GEMM | cheater | honest/cheater |
|---|---|---|---|---|---|---|---|
| ffn_gate 5120 x 17408 | 16 | 38.5 ms | 32.8 ms | 17% | 20.1 ms | 28.6 ms | 1.35x |
| | 64 | 42.5 | 31.1 | 37% | 64.2 | 31.6 | 1.35x |
| | 512 | 159.2 | 116.4 | 37% | 195.0 | 108.2 | 1.47x |
| | 2048 | 650.1 | 466.8 | 39% | 801.0 | 403.0 | 1.61x |
| ffn_down 17408 x 5120 | 16 | 46.5 | 36.4 | 28% | 40.8 | 28.5 | 1.63x |
| | 64 | 45.8 | 33.7 | 36% | 52.6 | 32.5 | 1.41x |
| | 512 | 179.3 | 143.9 | 25% | 227.9 | 116.9 | 1.53x |
| | 2048 | 790.6 | 534.7 | 48% | 728.1 | 473.4 | 1.67x |

- The fused miner runs 0.9-1.2 int8 TOPS (both halves of the depth-256 slab product, mod p and hashing included).
- At T >= 64 one mined plane costs about the same as stock ggml's f32-activation PTQ1_0 GEMM on the same cores. A full dark matmul needs 7 planes plus per-plane prep (4-44 ms) and denoise (18-38 ms), plus a 43-84 ms commitment.
- Proof: 5,580 bytes; it verifies, and a tampered strip is rejected.

### 8.2 Full model, all 64 layers + LM head dark (CPU)

`llama-batched-bench`, one pass per row, dark vs stock on the same build:

| pass | dark | stock | ratio |
|---|---|---|---|
| prefill T = 16 | 293.0 s | 4.65 s | 63x |
| prefill T = 128 | 511.1 s | 11.19 s | 46x |
| prefill T = 256 | 735.7 s | 12.03 s | 61x |
| decode T = 1 | 254-274 s | 0.21-0.39 s | ~1000x |

Per dark call (mean over 2,803 calls, ms): T = 1: total 690 (mine 323, denoise 152, prep 94, commit 41, encrypt 22, custodians 38). T = 128: total 1,243 (mine 319, custodians 355, encrypt 232). T = 256: total 1,802 (mine 499). Mining cost is flat up to T = 128, because every call is padded to 128 rows. Encryption and custodian decryption grow with T.

Checks during the run: 44/44 Freivalds settlements accepted, relative error vs f32 PTQ1_0 0.83% mean / 1.6% max over 351 sampled calls, 1 automatic rekey at the 2^16-row sample cap, 60 s one-time weight setup (scales + Merkle leaves for every weight).

### 8.3 MTP speculative decoding under the dark path

`llama-speculative-simple --spec-type draft-mtp --spec-draft-n-max 3`, coding prompt:

| | tokens | time | tok/s | accept |
|---|---|---|---|---|
| dark (64 layers + head) | 28 | 2,972 s | 0.0094 | 76% |
| stock | 52 | 8.9 s | 5.88 | 86% |

Dark MTP costs 106 s per token. Dark plain decode costs 254-274 s per token (8.2), so MTP gives 2.4-2.6x under the dark path, vs 2.3x stock (5.88 / 2.5 tok/s). The verify passes (T = 4) cost about the same as a T = 1 pass. The draft head (`output.weight`, PTQ1_0, 248,320 rows) is routed too: 29 draft-head calls at 11 s each.

Fidelity: the dark output equals the stock greedy output for the first ~20 tokens (code fence, signature, docstring line), then takes a different valid branch at a near-tie ("Args:" vs "The Fibonacci sequence is defined as:"). The separate plain-decode fidelity run was stopped by the 2-hour job limit before it finished. Its per-token cost is covered by 8.2.

### 8.4 Not measured here

- Metal GPU timings, TFLOPS and GB/s (see the note above).
- x86 AVX2: the path builds for x86_64 with `-mavx2`, but this Mac has no Rosetta, so it has not been run.

## 9. Vulkan miner, batch-aware tiles, 3-party combine (i9-12900 + RX 6750 XT)

Machine: Intel Core i9-12900 (16 threads on the P-cores), AMD Radeon RX 6750 XT, Mesa RADV, Vulkan 1.4.313. Raw data and
the run-by-run tables: the reference crate's `validation/results/bonsai27b_mtp_dark_gpu.json` and
`notes/bonsai27b-mtp-dark-gpu.md`.

### 9.1 Vulkan miner

`dark-pouw-vulkan.cpp` drives `dpw_mine.comp` (the reference crate's shader, with row-tile variants added): weights
resident in device memory, operands through a staging buffer, two submission slots so the CPU prepares plane `t + 1`
while plane `t` mines. The hook compares the GPU transcript with `mine_plane_cpu` at the first plane of every job row
count and aborts on a difference. `blk.0.ffn_gate` (5120 x 17408), one plane: 5.3 ms at `M = 128`, 3.1 ms at `M = 16`
(CPU miner on the same box: 191 ms and 21 ms).

### 9.2 Batch-aware row tiles

`M = ceil(T / 16) 16` (`DPW_PAD=16`, default; `DPW_PAD=128` restores full row tiles). The last row tile may be short:
its `E_L` block is the row-major prefix of the full block, only its rows are mined, hashed and committed, and the A-strip
leaf index counts that tile's strips (`row_tiles`, `rows_in_tile`, `act_leaf_index`); for `M % 128 == 0` every formula is
the old one. The reference crate has the same rule, and `llama-dark-pouw-test` matches the crate's vectors
(`dpw_cpp_vectors`) at `M = 128, 48, 16`. Kernel variants `TM = 16, 32, 64, 128`. For few active rows the denoise is
`C = C' - (sum_l P_l) F_R - (A' - A) W` (`n_out (R + K) N`), run for all planes in one pass over `W`, with
`(A' - A) W` on the GPU as a W-only product of the same kernel.

### 9.3 Three-party final combine

`cmlwe_decrypt_3pc`: custodian shares of the phase mod `Q`, then the rotating-dealer joint rounding
(`joint_round::round_entry`, a port of the crate's `JointRoundParams::round_entry` with the same dealer streams; equal on
the crate's vectors) into `F_p61` shares of `Z`. Exact for `|e W| < Delta / 4`, so `choose_params_3pc` takes
`Delta > 12 K L`; every Bonsai `K` stays at 7 planes (`Q = 2^55.1`, `D_LWE = 3072`, 157.0 / 141.6 bits). `test-cmlwe`:
round trips at `K = 512, 5120, 17408`; #tooth: about half the entries wrong at `|e| = Delta / 2 - 1`; a corrupted
custodian partial is rejected by the window check or the Freivalds settlement.

### 9.4 Results, all 64 layers + head dark, Vulkan miner

Prompt as in 8.3 (14 tokens), greedy. Dark: `-ngl 0 -t 16 -c 512` (the hook's custom op needs host-resident weights),
`DPW_COMBINE=3pc`, `L = 127`, 7 planes, `D_LWE = 3072`. Stock: the same build without the hook.

| Run | Per token | tok/s | MTP acceptance |
|---|---:|---:|---:|
| Stock Vulkan (`-ngl 99`), plain / MTP | 69.7 ms / 62.6 ms | 14.35 / 15.98 | 79.7% |
| Stock CPU (`-ngl 0 -t 16`), plain / MTP | 400 ms / 374 ms | 2.50 / 2.68 | 77.4% |
| Dark, 16-row jobs, GPU denoise, plain / MTP | 32.8 s / 15.7 s | 0.031 / 0.064 | 68.0% |
| Dark, 16-row jobs, CPU denoise, plain / MTP | 42.7 s / 20.3 s | 0.023 / 0.049 | 68.0% |
| Dark, 128-row jobs (`DPW_PAD=128 DPW_DENOISE=rank`), plain / MTP | 168.4 s / 71.5 s | 0.0059 / 0.014 | 60.0% |

- The 128-row padding tax: 3.9x on plain decode and 3.5x with MTP (same binary).
- MTP under the dark path: 2.09x. A `T = 4` verify call costs 106.9 ms against 83.4 ms for `T = 1`.
- Every run: GPU transcript equal to the CPU miner, every settlement accepted, 0.80% mean / 3.1% max relative error
  against the `f32` `PTQ1_0` product on the checked calls. The dark outputs are the stock greedy tokens.
- Per call at `T = 4`: custodian encryption 21.8 ms, partials 19.6 ms, rounding 4.8 ms, miner prep 25.9 ms (CPU,
  overlapped with mining), GPU wait 11.0 ms, denoise 12.8 ms, commitment 4.3 ms.

The Metal numbers of section 8 are unchanged: the Metal kernel still mines full row tiles (`gpu_row_multiple` = 128, so
the hook pads to 128 rows there), and it was not run on hardware.
