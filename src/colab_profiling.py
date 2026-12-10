#!/usr/bin/env python3
"""
Colab-ready characterization and data-generation harness for the capstone
"Budget-Aware Adaptive Profiling for ML Workload Performance Prediction".

WHAT THIS DOES (the real first step of the project):
  For a space of configurations across three workloads, it measures how the
  per-iteration time and peak-memory ESTIMATES converge as profiling length
  grows, and records the ERROR of each short estimate against a longer
  reference run. The output is the evidence that some configurations
  stabilize quickly and others do not, which is what justifies an adaptive
  profiling budget. It also produces the first rows of your measurement
  dataset (config features -> measured behavior).

THE THREE WORKLOADS (built in plain PyTorch, no torchvision/transformers):
  1. SmallCNN            : fixed-shape, well behaved, stabilizes fast.
  2. Transformer (fixed) : fixed sequence length, different compute profile.
  3. Transformer (varies): sequence length drawn randomly PER ITERATION, so
                           early iterations are not representative and peak
                           memory climbs. This is the irregular case.

RUN ON COLAB (recommended):
  1. Runtime menu -> Change runtime type -> Hardware accelerator: GPU (T4).
  2. Upload this file (folder icon on the left), then in a cell run:
         %run colab_profiling.py
     Using %run (not !python) lets Google Drive mount correctly.
  3. Approve the Drive mount popup when it appears. Results save to
     /content/drive/MyDrive/capstone/ and update after every configuration.

RUN LOCALLY TO TEST FIRST (fast, CPU):
  python colab_profiling.py --smoke

DEPENDENCIES: torch (preinstalled on Colab), matplotlib. Nothing else.
"""

import argparse
import csv
import math
import os
import statistics
import sys
import time

import torch
import torch.nn as nn


# ----------------------------- workloads -----------------------------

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
        h = self.features(x).flatten(1)
        return self.classifier(h)


class SmallTransformer(nn.Module):
    def __init__(self, vocab=1000, d_model=128, nhead=4, layers=2, num_classes=10):
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        enc = nn.TransformerEncoderLayer(d_model, nhead, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, tokens):
        h = self.encoder(self.embed(tokens))
        return self.head(h.mean(dim=1))


def make_batch(workload, batch_size, size_param, device, rng):
    """Return (inputs, targets). For 'transformer_var', size_param is ignored
    and a random sequence length is drawn per call."""
    if workload == "cnn":
        x = torch.randn(batch_size, 3, size_param, size_param, device=device)
        y = torch.randint(0, 10, (batch_size,), device=device)
        return x, y
    if workload == "transformer_fixed":
        seq = size_param
    else:  # transformer_var: sequence length varies each iteration
        seq = int(rng.choice([32, 64, 96, 128, 192, 256]))
    x = torch.randint(0, 1000, (batch_size, seq), device=device)
    y = torch.randint(0, 10, (batch_size,), device=device)
    return x, y


def build_model(workload, device):
    model = SmallCNN() if workload == "cnn" else SmallTransformer()
    return model.to(device)


# ----------------------------- measurement -----------------------------

def measure_run(workload, batch_size, size_param, checkpoints, warmup, device, tag):
    import numpy as np
    rng = np.random.default_rng(0)

    model = build_model(workload, device)
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    max_iters = max(checkpoints)
    total = warmup + max_iters
    cp_set = set(checkpoints)
    per_iter = []
    mem_at = {}
    timed = 0

    for i in range(total):
        x, y = make_batch(workload, batch_size, size_param, device, rng)
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t1 = time.perf_counter()

        if i >= warmup:
            per_iter.append(t1 - t0)
            timed += 1
            if timed in cp_set:
                if device.type == "cuda":
                    mem_at[timed] = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
                else:
                    mem_at[timed] = float("nan")

        if (i + 1) % 10 == 0 or i + 1 == total:
            sys.stdout.write("\r  %-34s iter %d/%d" % (tag, i + 1, total))
            sys.stdout.flush()
    sys.stdout.write("\n")

    # Estimate = running MEAN over the first k timed iterations.
    # Reference = estimate at the largest checkpoint (our best proxy for "full").
    est = {k: statistics.mean(per_iter[:k]) for k in checkpoints if k <= len(per_iter)}
    ref = est[max(est)]
    err = {k: abs(est[k] - ref) / ref for k in est}  # relative error vs reference
    return est, err, mem_at


# ----------------------------- driver -----------------------------

def config_space(smoke):
    """Return a list of (workload, batch_size, size_param, label)."""
    if smoke:
        return [
            ("cnn", 16, 32, "cnn/in32"),
            ("transformer_fixed", 16, 64, "tf_fixed/seq64"),
            ("transformer_var", 16, 0, "tf_var"),
        ]
    space = []
    for bs in (16, 32, 64, 128):
        for insz in (32, 64):
            space.append(("cnn", bs, insz, "cnn/bs%d/in%d" % (bs, insz)))
    for bs in (16, 32, 64):
        for seq in (64, 128, 256):
            space.append(("transformer_fixed", bs, seq, "tf_fixed/bs%d/seq%d" % (bs, seq)))
    for bs in (16, 32, 64):
        space.append(("transformer_var", bs, 0, "tf_var/bs%d" % bs))
    return space


def resolve_outdir(requested):
    """Try to mount Google Drive on Colab; fall back to a local folder."""
    try:
        import google.colab  # noqa: F401
        try:
            from google.colab import drive
            drive.mount("/content/drive")
            outdir = "/content/drive/MyDrive/capstone"
        except Exception as e:
            print("Drive mount failed (%s). Saving locally instead." % e)
            outdir = "/content/capstone_results"
    except ImportError:
        outdir = requested
    os.makedirs(outdir, exist_ok=True)
    return outdir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", type=int, nargs="+", default=[50, 100, 200, 500, 1000])
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--smoke", action="store_true",
                    help="Tiny/fast run for local CPU testing.")
    args = ap.parse_args()

    torch.set_num_threads(max(1, args.threads))

    if args.smoke:
        args.checkpoints = [20, 50, 100]
        args.repeats = 1
        args.warmup = 5

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    checkpoints = sorted(set(args.checkpoints))
    outdir = resolve_outdir(args.outdir)
    csv_path = os.path.join(outdir, "characterization_results.csv")

    print("Device: %s | checkpoints: %s | repeats: %d | out: %s\n"
          % (device, checkpoints, args.repeats, csv_path), flush=True)
    if device.type != "cuda":
        print("NOTE: not on GPU, so peak-memory numbers will be blank. "
              "Use Colab with a GPU runtime for the memory results.\n", flush=True)

    space = config_space(args.smoke)
    fieldnames = ["workload", "label", "batch_size", "size_param", "profile_iters",
                  "mean_iter_time_s", "throughput_samples_per_s",
                  "rel_error_vs_reference", "peak_mem_mb"]
    rows = []

    # Write header immediately so the file exists even if a run is interrupted.
    with open(csv_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    for (workload, bs, size_param, label) in space:
        est_reps, err_reps, mem_reps = [], [], []
        for r in range(args.repeats):
            tag = "%s rep%d" % (label, r + 1)
            try:
                est, err, mem = measure_run(workload, bs, size_param, checkpoints,
                                            args.warmup, device, tag)
            except RuntimeError as e:
                print("\r  %s failed: %s" % (tag, str(e).splitlines()[0]))
                est, err, mem = {}, {}, {}
            est_reps.append(est)
            err_reps.append(err)
            mem_reps.append(mem)
            if device.type == "cuda":
                torch.cuda.empty_cache()

        def med(dicts, k):
            vals = [d[k] for d in dicts if k in d and d[k] == d[k]]
            return statistics.median(vals) if vals else float("nan")

        for k in checkpoints:
            t = med(est_reps, k)
            e = med(err_reps, k)
            m = med(mem_reps, k)
            ok_t = t == t
            row = {
                "workload": workload, "label": label, "batch_size": bs,
                "size_param": size_param, "profile_iters": k,
                "mean_iter_time_s": round(t, 6) if ok_t else "",
                "throughput_samples_per_s": round(bs / t, 2) if ok_t and t > 0 else "",
                "rel_error_vs_reference": round(e, 4) if e == e else "",
                "peak_mem_mb": round(m, 1) if m == m else "",
            }
            rows.append(row)

        # Append this configuration's rows to the CSV right away (crash-safe).
        with open(csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            for k in checkpoints:
                w.writerow(rows[-len(checkpoints) + checkpoints.index(k)])
        print("  saved %s\n" % label, flush=True)

    print("Done. %d rows in %s" % (len(rows), csv_path))
    make_plots(rows, outdir)


def make_plots(rows, outdir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping plots.")
        return

    def series(metric):
        out = {}
        for row in rows:
            if row[metric] == "":
                continue
            out.setdefault(row["label"], ([], []))
            out[row["label"]][0].append(row["profile_iters"])
            out[row["label"]][1].append(row[metric])
        return out

    for metric, ylabel, fname in [
        ("rel_error_vs_reference", "Estimate error vs reference", "convergence_error.png"),
        ("peak_mem_mb", "Peak memory (MB)", "convergence_memory.png"),
    ]:
        data = series(metric)
        if not data:
            continue
        plt.figure(figsize=(8, 5))
        for label, (xs, ys) in sorted(data.items()):
            plt.plot(xs, ys, marker="o", markersize=3, linewidth=1, label=label)
        plt.xlabel("Profiling length (iterations)")
        plt.ylabel(ylabel)
        plt.title("%s vs profiling length" % ylabel)
        plt.legend(fontsize=6, ncol=2)
        plt.tight_layout()
        path = os.path.join(outdir, fname)
        plt.savefig(path, dpi=140)
        print("Wrote %s" % path)


if __name__ == "__main__":
    main()
