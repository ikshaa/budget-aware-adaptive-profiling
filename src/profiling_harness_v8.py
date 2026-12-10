#!/usr/bin/env python3
"""
Characterization + data-generation harness v8 for the capstone (LONG-REFERENCE experiment)
"Budget-Aware Adaptive Profiling for ML Workload Performance Prediction".

Changes over v4:
  - LONG-REFERENCE design: the "true answer" (reference) is now taken from a
    LONG run (default 3000 steps) while profiling is still capped at 1000.
    This decouples the reference length from the profiling budget, so even a
    hard workload that profiles the full 1000 steps is predicting a
    3000-step job -> it now shows a real saving (1000 of 3000), instead of
    the earlier setup where reference == profiling cap == 1000 (no saving).
  - Focused config set (~16 configs spanning easy and hard) to keep the
    longer run within a Colab session.
  - Records a per-config MEASUREMENT-NOISE FLOOR: the run-to-run spread
    of the reference across repeats (ref_noise). A short-profile error below
    this floor is measurement noise, not genuine profiling need, so the
    analysis can stop labelling fast/noisy configs as risky.
  - Records the coefficient of variation (cv = std/mean) of iteration times
    at each checkpoint. cv is the variability signal that separates risky
    (variable) configs from stable ones, and it drives a principled
    standard-error stopping rule (relative SE = cv / sqrt(iters)).

Inherited from v4:
  - Two more variable-shape workloads, which are the ones a short profile
    struggles with (the "risky" configs we need more of):
      * cnn_var             : input image size varies each iteration.
      * transformer_var_wide: sequence length varies over a WIDE range.
  - Warmup raised to 25 to reduce timing jitter on very fast configs, which
    was the source of noisy risk labels.
Everything else (per-repeat seeding, CUDA-event timing, robust reference,
stabilization metric, two output files) is unchanged from v3.

RUN ON COLAB (L4 GPU):  %run profiling_harness_v4.py
RUN LOCALLY TO TEST:    python profiling_harness_v4.py --smoke
"""

import argparse
import csv
import os
import statistics
import sys
import time

import numpy as np
import torch
import torch.nn as nn


class SmallCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


class SmallTransformer(nn.Module):
    def __init__(self, vocab=1000, d_model=128, nhead=4, layers=2, num_classes=10):
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        enc = nn.TransformerEncoderLayer(d_model, nhead, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, tokens):
        return self.head(self.encoder(self.embed(tokens)).mean(dim=1))


def build_model(workload, device):
    model = SmallCNN() if workload.startswith("cnn") else SmallTransformer()
    return model.to(device)


def make_batch(workload, batch_size, size_param, device, rng):
    if workload in ("cnn", "cnn_var"):
        insz = size_param if workload == "cnn" else int(rng.choice([32, 48, 64, 96]))
        x = torch.randn(batch_size, 3, insz, insz, device=device)
        y = torch.randint(0, 10, (batch_size,), device=device)
        return x, y
    if workload == "transformer_fixed":
        seq = size_param
    elif workload == "transformer_var":
        seq = int(rng.choice([32, 64, 96, 128, 192, 256]))
    elif workload == "transformer_var_narrow":
        seq = int(rng.choice([96, 112, 128, 144, 160]))
    else:  # transformer_var_wide
        seq = int(rng.choice([16, 32, 64, 128, 256, 384, 512]))
    x = torch.randint(0, 1000, (batch_size, seq), device=device)
    y = torch.randint(0, 10, (batch_size,), device=device)
    return x, y


def time_one_step(model, criterion, optimizer, x, y, device):
    if device.type == "cuda":
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / 1000.0
    t0 = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    loss = criterion(model(x), y)
    loss.backward()
    optimizer.step()
    return time.perf_counter() - t0


def measure_run(workload, batch_size, size_param, max_iters, warmup, device, seed, tag):
    rng = np.random.default_rng(seed)
    model = build_model(workload, device)
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    n_params = sum(p.numel() for p in model.parameters())
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    per_iter, mem_trace = [], []
    for i in range(warmup + max_iters):
        x, y = make_batch(workload, batch_size, size_param, device, rng)
        dt = time_one_step(model, criterion, optimizer, x, y, device)
        if i >= warmup:
            per_iter.append(dt)
            mem_trace.append(torch.cuda.max_memory_allocated(device) / (1024 * 1024)
                             if device.type == "cuda" else float("nan"))
        if (i + 1) % 20 == 0 or i + 1 == warmup + max_iters:
            sys.stdout.write("\r  %-36s iter %d/%d" % (tag, i + 1, warmup + max_iters))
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
        return [("cnn", 16, 32, "cnn/bs16/in32"),
                ("cnn_var", 16, 0, "cnn_var/bs16"),
                ("transformer_var_narrow", 16, 0, "tf_varnarrow/bs16"),
                ("transformer_var", 16, 0, "tf_var/bs16"),
                ("transformer_var_wide", 16, 0, "tf_varwide/bs16")]
    # Focused set: a spread of easy/fast, medium, and the HARD variable
    # workloads, so the long-reference saving can be shown for hard ones too.
    return [
        ("cnn", 16, 32, "cnn/bs16/in32"),
        ("cnn", 64, 64, "cnn/bs64/in64"),
        ("cnn", 128, 48, "cnn/bs128/in48"),
        ("cnn_var", 32, 0, "cnn_var/bs32"),
        ("cnn_var", 64, 0, "cnn_var/bs64"),
        ("cnn_var", 128, 0, "cnn_var/bs128"),
        ("transformer_fixed", 8, 64, "tf_fixed/bs8/seq64"),
        ("transformer_fixed", 16, 128, "tf_fixed/bs16/seq128"),
        ("transformer_fixed", 32, 128, "tf_fixed/bs32/seq128"),
        ("transformer_var_narrow", 16, 0, "tf_varnarrow/bs16"),
        ("transformer_var_narrow", 32, 0, "tf_varnarrow/bs32"),
        ("transformer_var", 16, 0, "tf_var/bs16"),
        ("transformer_var", 32, 0, "tf_var/bs32"),
        ("transformer_var", 64, 0, "tf_var/bs64"),
        ("transformer_var_wide", 16, 0, "tf_varwide/bs16"),
        ("transformer_var_wide", 32, 0, "tf_varwide/bs32"),
    ]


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
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--tag", default="", help="label added to output filenames, e.g. --tag a100")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(max(1, args.threads))
    if args.smoke:
        args.max_iters, args.repeats, args.warmup = 100, 2, 10
        args.checkpoints = [25, 50, 100]

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    checkpoints = [c for c in sorted(set(args.checkpoints)) if c <= args.max_iters]
    outdir = resolve_outdir(args.outdir)
    suffix = ("_" + args.tag) if args.tag else ""
    detail_path = os.path.join(outdir, "characterization_v8%s.csv" % suffix)
    summary_path = os.path.join(outdir, "summary_v8%s.csv" % suffix)

    print("Device: %s | max_iters: %d | repeats: %d | warmup: %d | out: %s\n"
          % (device, args.max_iters, args.repeats, args.warmup, outdir), flush=True)
    if device.type != "cuda":
        print("NOTE: on CPU, peak-memory columns will be blank. Use a GPU runtime.\n", flush=True)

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
                    workload, bs, size_param, args.max_iters, args.warmup, device, r, tag)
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
