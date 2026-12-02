#!/bin/sh
# Metal run of the Dark-PoUW checks and benchmarks. Needs a process that can reach MTLCompilerService
# (a normal Terminal session; a detached daemon context cannot compile Metal shaders).
#   tools/dark-pouw/run-metal.sh model.gguf [build-dir] [out-dir]
set -eu
M=${1:?usage: run-metal.sh model.gguf [build-dir] [out-dir]}
B=${2:-build}
O=${3:-dark-pouw-metal-run}
mkdir -p "$O"
"$B/bin/llama-dark-pouw-test-metal-helpers"
"$B/bin/llama-dark-pouw-test-metal-emu"
"$B/bin/llama-dark-pouw-test-cmlwe"
# kernel benchmark: GPU numbers are reported only when the GPU transcript equals the CPU reference
"$B/bin/llama-dark-pouw-bench" -m "$M" -T 1,4,16,64,512,2048 --pad 16 --planes 1 -o "$O/bench.json" | tee "$O/bench.log"
# dark inference with the Metal miner (16-row tiles, 100% tile proof verification, pre-decrypt ciphertext settlement)
export LLAMA_MUL_MAT_HOOK_LIB="$B/bin/libdark-pouw-hook.so" DPW_GPU=1 DPW_VERIFY_TILES=1 DPW_SETTLE="${DPW_SETTLE:-1}" DPW_CHECK=8
DPW_STATS="$O/bb_stats.json" "$B/bin/llama-batched-bench" -m "$M" -ngl 99 -c 1024 -b 256 -ub 256 -npp 16,128,256 -ntg 1 -npl 1 --output-format jsonl > "$O/bb.log" 2>&1
DPW_STATS="$O/mtp_stats.json" "$B/bin/llama-speculative-simple" -m "$M" -ngl 99 --spec-type draft-mtp --spec-draft-n-max 3 \
    -p "Write a Python function that returns the n-th Fibonacci number using iteration." -n 24 --temp 0 > "$O/mtp.log" 2>&1
DPW_STATS="$O/ar_stats.json" "$B/bin/llama-completion" -m "$M" -ngl 99 -p "Explain in one sentence why the sky is blue." -n 12 -no-cnv --temp 0 > "$O/ar.log" 2>&1
echo "done: $O"
