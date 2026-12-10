#!/usr/bin/env python3
"""
LLM-inference profiling harness for the capstone
"Budget-Aware Adaptive Profiling for ML Workload Performance Prediction".

Purpose: show the method is not specific to TRAINING. Here each "step" is a
single forward pass of a small language model (distilgpt2) under no_grad,
which is the repeated unit of LLM inference. We keep the exact same output
format, checkpoints, cv, reference, and noise-floor logic as the training
harness (v8), so the same analysis and stopping rule apply unchanged.

Workloads:
  llm_fixed       : fixed sequence length every step (easy, steady).
  llm_var         : sequence length varies over a medium range (hard).
  llm_var_wide    : sequence length varies over a wide range (very hard).

Reference length (--max-iters) defaults to 3000 while profiling caps at the
largest checkpoint (1000), matching the long-reference setup.

RUN ON COLAB (GPU):  %run profiling_harness_llm.py --tag l4
SMOKE TEST:          %run profiling_harness_llm.py --smoke
Needs: transformers (usually preinstalled on Colab; else: pip install transformers)
"""

import argparse
import csv
import os
import statistics
import sys
import time

import numpy as np
import torch

MODEL_NAME = "distilgpt2"
VOCAB = 50257


def build_model(device):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    model.eval()
    return model.to(device)


def make_batch(workload, batch_size, size_param, device, rng):
    if workload == "llm_fixed":
        seq = size_param
    elif workload == "llm_var":
        seq = int(rng.choice([64, 96, 128, 192, 256]))
    else:  # llm_var_wide
        seq = int(rng.choice([16, 32, 64, 128, 256, 384, 512]))
    return torch.randint(0, VOCAB, (batch_size, seq), device=device)


def time_one_step(model, x, device):
    # inference: a single forward pass, no grad, no backward, no optimizer
    if device.type == "cuda":
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        with torch.no_grad():
            model(x)
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / 1000.0
    t0 = time.perf_counter()
    with torch.no_grad():
        model(x)
    return time.perf_counter() - t0


def measure_run(workload, batch_size, size_param, max_iters, warmup, device, seed, tag, model):
    rng = np.random.default_rng(seed)
    n_params = sum(p.numel() for p in model.parameters())
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    per_iter, mem_trace = [], []
    for i in range(warmup + max_iters):
        x = make_batch(workload, batch_size, size_param, device, rng)
        dt = time_one_step(model, x, device)
        if i >= warmup:
            per_iter.append(dt)
            mem_trace.append(torch.cuda.max_memory_allocated(device) / (1024 * 1024)
                             if device.type == "cuda" else float("nan"))
        if (i + 1) % 20 == 0 or i + 1 == warmup + max_iters:
            sys.stdout.write("\r  %-34s iter %d/%d" % (tag, i + 1, warmup + max_iters))
            sys.stdout.flush()
    sys.stdout.write("\n")
    return np.array(per_iter), np.array(mem_trace), n_params


def running_mean(a):
    return np.cumsum(a) / np.arange(1, len(a) + 1)


def stabilization_length(per_iter, tol):
    n = len(per_iter)
    ref = float(np.mean(per_iter[int(0.8 * n):]))
    run = running_mean(per_iter)
    bad = np.where(np.abs(run - ref) / ref > tol)[0]
    return int(bad[-1] + 2) if len(bad) else 1


def config_space(smoke):
    if smoke:
        return [("llm_fixed", 4, 128, "llm_fixed/bs4/seq128"),
                ("llm_var", 4, 0, "llm_var/bs4"),
                ("llm_var_wide", 4, 0, "llm_var_wide/bs4")]
    space = []
    # fixed: a spread of batch and sequence sizes (easy, steady)
    for bs, seq in [(1, 128), (4, 128), (8, 128), (4, 256), (8, 256), (8, 512)]:
        space.append(("llm_fixed", bs, seq, "llm_fixed/bs%d/seq%d" % (bs, seq)))
    # variable sequence length (hard)
    for bs in (4, 8):
        space.append(("llm_var", bs, 0, "llm_var/bs%d" % bs))
        space.append(("llm_var_wide", bs, 0, "llm_var_wide/bs%d" % bs))
    return space


def resolve_outdir(requested):
    try:
        import google.colab  # noqa: F401
        try:
            from google.colab import drive
            drive.mount("/content/drive")
            outdir = "/content/drive/MyDrive/capstone"
        except Exception as e:
            print("Drive mount failed (%s); saving locally." % e)
            outdir = "/content/capstone_results"
    except ImportError:
        outdir = requested
    os.makedirs(outdir, exist_ok=True)
    return outdir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", type=int, nargs="+", default=[25, 50, 100, 200, 500, 1000])
    ap.add_argument("--max-iters", type=int, default=3000)  # reference length; profiling caps at 1000
    ap.add_argument("--warmup", type=int, default=25)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--tag", default="", help="label added to output filenames, e.g. --tag a100")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.max_iters, args.repeats, args.warmup = 100, 2, 10
        args.checkpoints = [25, 50, 100]

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    checkpoints = [c for c in sorted(set(args.checkpoints)) if c <= args.max_iters]
    outdir = resolve_outdir(args.outdir)
    suffix = ("_" + args.tag) if args.tag else ""
    detail_path = os.path.join(outdir, "characterization_llm%s.csv" % suffix)
    summary_path = os.path.join(outdir, "summary_llm%s.csv" % suffix)

    print("LLM inference (%s) | Device: %s | max_iters: %d | repeats: %d | out: %s\n"
          % (MODEL_NAME, device, args.max_iters, args.repeats, outdir), flush=True)
    if device.type != "cuda":
        print("NOTE: on CPU, peak-memory columns will be blank. Use a GPU runtime.\n", flush=True)

    print("Loading model %s ..." % MODEL_NAME, flush=True)
    model = build_model(device)

    detail_fields = ["workload", "label", "batch_size", "size_param",
                     "profile_iters", "mean_iter_time_s", "cv", "rel_error_vs_reference", "peak_mem_mb"]
    summary_fields = ["workload", "label", "batch_size", "size_param", "param_count",
                      "short_time_s", "short_cv", "short_mem_mb", "ref_time_s", "ref_noise", "ref_mem_mb", "stabilize_iters"]
    with open(detail_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=detail_fields).writeheader()
    with open(summary_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=summary_fields).writeheader()

    for (workload, bs, size_param, label) in config_space(args.smoke):
        times_reps, mems_reps, stab_reps, params = [], [], [], None
        ok = True
        for r in range(args.repeats):
            tag = "%s rep%d" % (label, r + 1)
            try:
                per_iter, mem_trace, params = measure_run(
                    workload, bs, size_param, args.max_iters, args.warmup, device, r, tag, model)
            except RuntimeError as e:
                print("\r  %s failed: %s" % (tag, str(e).splitlines()[0]))
                ok = False
                break
            times_reps.append(per_iter)
            mems_reps.append(mem_trace)
            stab_reps.append(stabilization_length(per_iter, args.tol))
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if not ok:
            continue

        est_by_cp = {c: [] for c in checkpoints}
        cv_by_cp = {c: [] for c in checkpoints}
        mem_by_cp = {c: [] for c in checkpoints}
        for per_iter, mem_trace in zip(times_reps, mems_reps):
            run = running_mean(per_iter)
            for c in checkpoints:
                k = min(c, len(per_iter))
                est_by_cp[c].append(float(run[k - 1]))
                window = per_iter[:k]
                cv_by_cp[c].append(float(np.std(window) / np.mean(window)))
                mem_by_cp[c].append(float(mem_trace[k - 1]))
        ref_per_rep = [float(np.mean(p[int(0.8 * len(p)):])) for p in times_reps]
        ref_time = statistics.median(ref_per_rep)
        ref_noise = float(np.std(ref_per_rep) / np.mean(ref_per_rep)) if len(ref_per_rep) > 1 else 0.0

        detail_rows = []
        for c in checkpoints:
            est = statistics.median(est_by_cp[c])
            mem = statistics.median(mem_by_cp[c])
            detail_rows.append({
                "workload": workload, "label": label, "batch_size": bs, "size_param": size_param,
                "profile_iters": c, "mean_iter_time_s": round(est, 6),
                "cv": round(statistics.median(cv_by_cp[c]), 4),
                "rel_error_vs_reference": round(abs(est - ref_time) / ref_time, 4),
                "peak_mem_mb": round(mem, 1) if mem == mem else "",
            })
        short_c = min(checkpoints)
        smem = statistics.median(mem_by_cp[short_c])
        rmem = statistics.median([m[-1] for m in mems_reps])
        summary_row = {
            "workload": workload, "label": label, "batch_size": bs, "size_param": size_param,
            "param_count": params,
            "short_time_s": round(statistics.median(est_by_cp[short_c]), 6),
            "short_cv": round(statistics.median(cv_by_cp[short_c]), 4),
            "short_mem_mb": round(smem, 1) if smem == smem else "",
            "ref_time_s": round(ref_time, 6),
            "ref_noise": round(ref_noise, 4),
            "ref_mem_mb": round(rmem, 1) if rmem == rmem else "",
            "stabilize_iters": int(statistics.median(stab_reps)),
        }
        with open(detail_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=detail_fields).writerows(detail_rows)
        with open(summary_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=summary_fields).writerow(summary_row)
        print("  saved %-24s stabilize=%d  ref_time=%.5f s  mem=%s MB\n"
              % (label, summary_row["stabilize_iters"], ref_time, summary_row["ref_mem_mb"]), flush=True)

    print("Done.\n  detail : %s\n  summary: %s" % (detail_path, summary_path))


if __name__ == "__main__":
    main()
