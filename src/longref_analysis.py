#!/usr/bin/env python3
"""
Long-reference analysis for the capstone.

Shows the saving when the reference ("full job") is LONGER than the profiling
budget. The reactive policy profiles at most 1000 steps and predicts the
reference (default 3000 steps). Key point: even a HARD workload that profiles
the full 1000 steps now saves, because it predicts a 3000-step job using 1000
steps of measurement.

Usage:
  python longref_analysis.py --detail characterization_results.csv --summary summary.csv --ref-iters 3000
"""

import argparse
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detail", default="characterization_results.csv")
    ap.add_argument("--summary", default="summary.csv")
    ap.add_argument("--ref-iters", type=int, default=3000,
                    help="reference length = the 'full job' cost per config")
    ap.add_argument("--se", type=float, default=0.01)
    args = ap.parse_args()

    d = pd.read_csv(args.detail)
    s = pd.read_csv(args.summary)
    cps = sorted(d.profile_iters.unique())
    cap = cps[-1]  # max profiling checkpoint (1000)
    ref_iters = args.ref_iters
    n = len(s)

    est = {l: {c: d[(d.label == l) & (d.profile_iters == c)]["mean_iter_time_s"].iloc[0] for c in cps} for l in s.label}
    cv = {l: {c: d[(d.label == l) & (d.profile_iters == c)]["cv"].iloc[0] for c in cps} for l in s.label}
    ref = dict(zip(s.label, s.ref_time_s))

    rows = []
    for l in s.label:
        stop = cap
        for c in cps:
            if cv[l][c] / np.sqrt(c) <= args.se:
                stop = c
                break
        pred = est[l][stop]
        truth = ref[l]
        err = abs(pred - truth) / truth * 100
        saving = ref_iters / stop
        rows.append((l, stop, err, saving))
    df = pd.DataFrame(rows, columns=["config", "steps_used", "err_pct", "saving_x"])

    exhaustive = n * ref_iters
    total_used = int(df.steps_used.sum())
    print("Reference length ('full job') = %d steps.  Profiling cap = %d steps.\n" % (ref_iters, cap))
    print("Per-config result (each predicts a %d-step job):\n" % ref_iters)
    print("  %-24s %10s %9s %9s" % ("config", "steps used", "error", "saving"))
    for _, r in df.sort_values("saving_x").iterrows():
        print("  %-24s %10d %8.1f%% %8.1fx" % (r.config, r.steps_used, r.err_pct, r.saving_x))

    hard = df[df.steps_used >= cap]
    easy = df[df.steps_used < cap]
    print("\n" + "=" * 55)
    print("OVERALL")
    print("=" * 55)
    print("  total measurement used:  %d steps" % total_used)
    print("  if every config ran the full %d:  %d steps" % (ref_iters, exhaustive))
    print("  overall saving:          %.1fx  (used %.1f%% of full)"
          % (exhaustive / total_used, 100 * total_used / exhaustive))
    print("\n  HARD workloads (profiled the full %d cap): %d" % (cap, len(hard)))
    if len(hard):
        print("     each still saved %.1fx  (%d of %d steps), mean error %.1f%%"
              % (ref_iters / cap, cap, ref_iters, hard.err_pct.mean()))
    print("  EASY workloads (stopped early): %d, mean saving %.1fx"
          % (len(easy), easy.saving_x.mean() if len(easy) else 0))
    print("\n  prediction error across all configs: mean %.2f%%  max %.2f%%"
          % (df.err_pct.mean(), df.err_pct.max()))


if __name__ == "__main__":
    main()
