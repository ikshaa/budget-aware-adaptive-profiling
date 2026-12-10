#!/usr/bin/env python3
"""
Baseline comparison for the capstone project
"Budget-Aware Adaptive Profiling for ML Workload Performance Prediction".

QUESTION
    Is the adaptive stopping rule better than the obvious alternative, which is
    measuring a FIXED number of steps for every job?

INPUT (one file)
    characterization_v7.csv  -- the measurements already collected for the
    82-workload benchmark. One row per (configuration, checkpoint), with columns:
        label                   configuration name
        profile_iters           checkpoint length in steps (25,50,100,200,500,1000)
        cv                      coefficient of variation of the step times so far
        rel_error_vs_reference  |estimate - true full-run value| / true value
    No GPU is needed: the baseline is computed entirely from this file.

OUTPUT
    - prints the fixed-budget table, the adaptive table, and the head-to-head
    - baseline_fixed.csv, baseline_adaptive.csv   (the numbers)
    - baseline_tradeoff.png                        (the figure)

RUN
    python make_baseline.py
    python make_baseline.py --detail characterization_v8_l4.csv   # a different dataset

REQUIRES
    python 3.8+, and: pip install numpy pandas matplotlib
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SE_TARGETS = [0.02, 0.01, 0.005, 0.002]   # adaptive stop targets to sweep
OPERATING_SE = 0.01                       # the target we report as "the method"


def load(detail_path):
    """Read the characterization CSV and build per-config lookup tables."""
    if not os.path.exists(detail_path):
        sys.exit("ERROR: input file '%s' not found. Put it next to this script, "
                 "or pass --detail <path>." % detail_path)
    d = pd.read_csv(detail_path)
    checkpoints = sorted(int(c) for c in d.profile_iters.unique())
    labels = list(dict.fromkeys(d.label))          # the configurations, in file order
    # err[label][checkpoint] and cv[label][checkpoint]
    err = {l: dict(zip(d[d.label == l].profile_iters, d[d.label == l].rel_error_vs_reference))
           for l in labels}
    cv  = {l: dict(zip(d[d.label == l].profile_iters, d[d.label == l].cv)) for l in labels}
    return labels, checkpoints, err, cv


def fixed_budget(labels, checkpoints, err):
    """A fixed budget measures the same B steps for every job.
    Its error at B is just each config's rel_error at checkpoint B."""
    full = checkpoints[-1]
    rows = []
    for B in checkpoints:
        e = np.array([err[l][B] * 100 for l in labels])     # % error, all configs
        rows.append((B, 100 * B / full, e.mean(), np.median(e), e.max()))
    return pd.DataFrame(rows, columns=["B", "pct_full", "mean_err", "med_err", "max_err"])


def adaptive(labels, checkpoints, err, cv, se):
    """Adaptive rule: for each config, stop at the first checkpoint where
    cv / sqrt(steps) <= se. Return each config's stop length and its % error."""
    full = checkpoints[-1]
    stops, errs = [], []
    for l in labels:
        stop = full
        for c in checkpoints:
            if cv[l][c] / np.sqrt(c) <= se:
                stop = c
                break
        stops.append(stop)
        errs.append(err[l][stop] * 100)
    return np.array(stops), np.array(errs)


def adaptive_table(labels, checkpoints, err, cv):
    full = checkpoints[-1]
    rows = []
    for se in SE_TARGETS:
        st, er = adaptive(labels, checkpoints, err, cv, se)
        rows.append((se, 100 * st.mean() / full, er.mean(), np.median(er), er.max(), full / st.mean()))
    return pd.DataFrame(rows, columns=["se", "pct_full", "mean_err", "med_err", "max_err", "saving"])


def make_figure(fixed, adapt, operating, out_path):
    ORANGE, GRAY, INK = "#F76902", "#8A8680", "#17181F"
    op = adapt[adapt.se == operating].iloc[0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.3))

    # Panel A: mean error vs cost
    ax1.plot(fixed.pct_full, fixed.mean_err, "-o", color=GRAY, lw=2.5, ms=11, label="fixed budget")
    for _, r in fixed.iterrows():
        ax1.annotate("%d" % r.B, (r.pct_full, r.mean_err), textcoords="offset points", xytext=(6, 8), fontsize=12, color=GRAY)
    ax1.plot(adapt.pct_full, adapt.mean_err, "-", color=ORANGE, lw=2.5)
    ax1.plot(adapt.pct_full, adapt.mean_err, "*", color=ORANGE, ms=20, label="adaptive (ours)")
    ax1.plot(op.pct_full, op.mean_err, "*", color=ORANGE, ms=30, mec="white", mew=1.5)
    ax1.annotate("se≤%.2g\n%.0f%% of full\n%.1f%% mean" % (operating, op.pct_full, op.mean_err),
                 (op.pct_full, op.mean_err), textcoords="offset points", xytext=(14, 2),
                 fontsize=12.5, color=ORANGE, fontweight="bold")
    ax1.set_title("Mean prediction error", fontsize=18, fontweight="bold", color=INK, pad=10)
    ax1.set_xlabel("measurement used  (% of a full run)", fontsize=15)
    ax1.set_ylabel("error (%)", fontsize=15); ax1.set_ylim(0, max(2.0, fixed.mean_err.max() * 1.2))

    # Panel B: worst-case error vs cost
    ax2.plot(fixed.pct_full, fixed.max_err, "-o", color=GRAY, lw=2.5, ms=11, label="fixed budget")
    for _, r in fixed.iterrows():
        ax2.annotate("%d" % r.B, (r.pct_full, r.max_err), textcoords="offset points", xytext=(6, 8), fontsize=12, color=GRAY)
    ax2.axhline(op.max_err, color=ORANGE, ls="--", lw=1.8, alpha=0.7)
    ax2.plot(op.pct_full, op.max_err, "*", color=ORANGE, ms=30, mec="white", mew=1.5, label="adaptive (ours)")
    ax2.annotate("adaptive reaches the full-run\nworst case (%.1f%%) at %.0f%% cost" % (op.max_err, op.pct_full),
                 (op.pct_full, op.max_err), textcoords="offset points", xytext=(20, 24),
                 fontsize=13, color=ORANGE, fontweight="bold", arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.8))
    ax2.set_title("Worst-case error (the bumpy jobs)", fontsize=18, fontweight="bold", color=INK, pad=10)
    ax2.set_xlabel("measurement used  (% of a full run)", fontsize=15)
    ax2.set_ylabel("error (%)", fontsize=15); ax2.set_ylim(0, fixed.max_err.max() * 1.15)

    for ax in (ax1, ax2):
        ax.grid(True, color="#ECE8E0", lw=0.9); ax.set_xlim(-3, 105)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=13); ax.legend(fontsize=13, loc="upper right", frameon=False)
    fig.suptitle("Adaptive profiling vs a fixed measurement budget", fontsize=19, fontweight="bold", color=INK, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor="white", bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser(description="Adaptive vs fixed-budget baseline for the capstone.")
    ap.add_argument("--detail", default="characterization_v7.csv", help="characterization CSV (default: 82-config benchmark)")
    ap.add_argument("--fig", default="baseline_tradeoff.png", help="output figure path")
    args = ap.parse_args()

    labels, checkpoints, err, cv = load(args.detail)
    full = checkpoints[-1]
    print("Loaded %d configurations, checkpoints = %s, full run = %d steps\n" % (len(labels), checkpoints, full))

    fixed = fixed_budget(labels, checkpoints, err)
    adapt = adaptive_table(labels, checkpoints, err, cv)

    f2 = lambda x: "%.2f" % x
    print("FIXED-BUDGET BASELINE (same B steps for every job):")
    print(fixed.to_string(index=False, formatters={c: f2 for c in ["pct_full", "mean_err", "med_err", "max_err"]}))
    print("\nADAPTIVE (stop when cv / sqrt(steps) <= se):")
    print(adapt.to_string(index=False, formatters={"se": lambda x: "%.3f" % x,
          **{c: f2 for c in ["pct_full", "mean_err", "med_err", "max_err", "saving"]}}))

    st, er = adaptive(labels, checkpoints, err, cv, OPERATING_SE)
    ad_cost, ad_mean, ad_max = 100 * st.mean() / full, er.mean(), er.max()
    match = fixed[fixed.mean_err <= ad_mean]
    print("\nHEAD-TO-HEAD at se <= %.3f:" % OPERATING_SE)
    print("  adaptive: %.1f%% of full, mean %.2f%%, worst %.2f%%" % (ad_cost, ad_mean, ad_max))
    if len(match):
        b = match.B.min(); bc = fixed[fixed.B == b].pct_full.iloc[0]
        print("  a fixed budget needs B=%d (%.0f%% of full) to match our MEAN error  (%.1fx more measurement)"
              % (b, bc, bc / ad_cost))
    print("  a fixed budget matches our WORST case (%.2f%%) only at the full run (B=%d)" % (ad_max, full))

    fixed.to_csv("baseline_fixed.csv", index=False)
    adapt.to_csv("baseline_adaptive.csv", index=False)
    make_figure(fixed, adapt, OPERATING_SE, args.fig)
    print("\nWrote baseline_fixed.csv, baseline_adaptive.csv, %s" % args.fig)


if __name__ == "__main__":
    main()
