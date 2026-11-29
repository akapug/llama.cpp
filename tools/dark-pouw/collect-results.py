#!/usr/bin/env python3
# Assemble results_dark_pouw_metal.json from the bench JSON, the hook stats and the llama tool logs of one run.
#   collect-results.py <run-dir> <bench.json> <out.json> [stock-dir]
import json
import os
import re
import sys


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def grep_float(path, pattern):
    try:
        txt = open(path, errors="replace").read()
    except OSError:
        return None
    m = re.search(pattern, txt)
    return float(m.group(1)) if m else None


def bb_rows(path):
    rows = []
    try:
        for line in open(path, errors="replace"):
            line = line.strip()
            if line.startswith("{") and '"pp"' in line:
                rows.append(json.loads(line))
    except OSError:
        pass
    return rows


def text_after_prompt(path, prompt):
    try:
        txt = open(path, errors="replace").read()
    except OSError:
        return None
    i = txt.find(prompt)
    if i < 0:
        return None
    out = txt[i + len(prompt):]
    out = re.split(r"\n\d+\.\d+\.\d+\.\d+ [IWE] ", out)[0]
    return out.strip()[:600]


def main():
    run, bench_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    stock = sys.argv[4] if len(sys.argv) > 4 else None
    res = {"schema": "dark-pouw-results/v1", "bench": load(bench_path)}

    d2 = {}
    bb = load(os.path.join(run, "bb_stats.json"))
    d2["batched_bench"] = {"llama_rows": bb_rows(os.path.join(run, "bb.log")), "hook_stats": bb}

    mtp_log = os.path.join(run, "mtp.log")
    d2["mtp_speculative"] = {
        "hook_stats": load(os.path.join(run, "mtp_stats.json")),
        "n_predict": grep_float(mtp_log, r"n_predict = (\d+)"),
        "n_drafted": grep_float(mtp_log, r"n_drafted = (\d+)"),
        "n_accept": grep_float(mtp_log, r"n_accept  = (\d+)"),
        "accept_pct": grep_float(mtp_log, r"accept    = ([\d.]+)%"),
        "decoded_tok_per_s": grep_float(mtp_log, r"decoded .* speed: +([\d.]+) t/s"),
        "decoded_seconds": grep_float(mtp_log, r"decoded +\d+ tokens in +([\d.]+) seconds"),
        "text": text_after_prompt(mtp_log, "using iteration."),
    }
    ar_log = os.path.join(run, "ar.log")
    d2["autoregressive"] = {
        "hook_stats": load(os.path.join(run, "ar_stats.json")),
        "eval_ms_per_token": grep_float(ar_log, r"\s+eval time = .*?\(\s*([\d.]+) ms per token"),
        "prompt_eval_ms_per_token": grep_float(ar_log, r"prompt eval time = .*?\(\s*([\d.]+) ms per token"),
        "text": text_after_prompt(ar_log, "why the sky is blue."),
    }
    if stock:
        d2["stock_reference"] = {
            "mtp_accept_pct": grep_float(os.path.join(stock, "mtp.log"), r"accept    = ([\d.]+)%"),
            "mtp_decoded_tok_per_s": grep_float(os.path.join(stock, "mtp.log"), r"decoded .* speed: +([\d.]+) t/s"),
            "mtp_text": text_after_prompt(os.path.join(stock, "mtp.log"), "using iteration."),
            "ar_eval_ms_per_token": grep_float(os.path.join(stock, "ar.log"), r"\s+eval time = .*?\(\s*([\d.]+) ms per token"),
            "ar_text": text_after_prompt(os.path.join(stock, "ar.log"), "why the sky is blue."),
            "batched_bench": bb_rows(os.path.join(stock, "bb.log")),
        }
    res["dark_inference"] = d2
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
