#!/usr/bin/env python3
"""
Adaptive analysis v4 for the capstone
"Budget-Aware Adaptive Profiling for ML Workload Performance Prediction".

New in v4: NOISE-AWARE risk labeling. The fastest configs get flagged risky
because their per-iteration timing noise sits on top of the 2% tolerance, not
because they genuinely need more profiling. Harness v6 records each config's
measurement-noise floor (ref_noise = run-to-run spread of the reference). A
config is only genuinely risky when its short-profile error exceeds BOTH the
tolerance AND its own noise floor. This removes the jitter configs from the
label so the classifier and policy learn real signal.

Usage:
  python adaptive_analysis_v4.py --summary summary.csv --detail characterization_results.csv --tol 0.02 --k 2
"""

import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneOut


def features(df, use_cv):
    cols = [c for c in ["batch_size", "size_param", "param_count"] if c in df.columns]
    if use_cv and "short_cv" in df.columns:
        cols += ["short_cv"]
    return pd.concat([pd.get_dummies(df["workload"], prefix="wl"), df[cols]], axis=1).astype(float)


def loo(X, y):
    pred = np.zeros(len(y), int)
    for tr, te in LeaveOneOut().split(X):
        pred[te] = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                          random_state=0).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    return pred, tp, fn, fp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="summary.csv")
    ap.add_argument("--detail", default="characterization_results.csv")
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--k", type=float, default=2.0, help="noise-floor multiplier")
    args = ap.parse_args()

    s = pd.read_csv(args.summary).reset_index(drop=True)
    d = pd.read_csv(args.detail)
    cps = sorted(d["profile_iters"].unique()); short, full = cps[0], cps[-1]; n = len(s)
    has_noise = "ref_noise" in s.columns
    if not has_noise:
        print("WARNING: no ref_noise column. Re-run harness v6 for noise-aware labels.")
        print("Falling back to tolerance-only labels.\n")

    # effective per-config tolerance
    if has_noise:
        eff_tol = np.maximum(args.tol, args.k * s["ref_noise"].values)
    else:
        eff_tol = np.full(n, args.tol)

    def needed(label, et):
        g = d[d.label == label].set_index("profile_iters")["rel_error_vs_reference"]
        for c in cps:
            if all(g.get(c2, 1.0) <= et for c2 in cps if c2 >= c):
                return c
        return full

    # naive (tol only) vs noise-aware needed/risky
    s["needed_naive"] = [needed(l, args.tol) for l in s["label"]]
    s["needed"] = [needed(l, et) for l, et in zip(s["label"], eff_tol)]
    y_naive = (s["needed_naive"] > short).astype(int).values
    y = (s["needed"] > short).astype(int).values

    print("configs=%d  short=%d  full=%d\n" % (n, short, full))
    print("risky (tolerance only)      : %d" % y_naive.sum())
    if has_noise:
        print("risky (noise-aware)         : %d   <- jitter configs removed: %d\n"
              % (y.sum(), y_naive.sum() - y.sum()))
    else:
        print()

    # classifier on the (noise-aware) label
    _, t0, f0, p0 = loo(features(s, False), y)
    print("Risk classifier (leave-one-out):")
    print("  static only        : caught %d/%d  missed %d  false-alarm %d" % (t0, y.sum(), f0, p0))
    preds = np.zeros(n, int)
    if "short_cv" in s.columns:
        preds, t1, f1, p1 = loo(features(s, True), y)
        print("  static + short_cv  : caught %d/%d  missed %d  false-alarm %d" % (t1, y.sum(), f1, p1))
    print()

    # budget: oracle (noise-aware needed) and standard-error policy
    exh = n * full
    oracle = int(s["needed"].values.sum())
    print("Oracle (noise-aware) budget : %d iters = %.1f%% of exhaustive (%.1fx saving)"
          % (oracle, 100 * oracle / exh, exh / oracle))

    if "cv" in d.columns:
        cvtab = d.pivot_table(index="label", columns="profile_iters", values="cv")
        print("\nStandard-error stopping policy:")
        print("  %-16s %10s %8s %14s" % ("se target", "iters", "vs_exh", "wrong(worst%)"))
        for se in [0.02, 0.01, 0.005]:
            extend = []
            for lab in s["label"]:
                stop = full
                for c in cps:
                    if cvtab.loc[lab, c] / np.sqrt(c) <= se:
                        stop = c; break
                extend.append(stop)
            extend = np.array(extend)
            budget = int(extend.sum())
            wrong = extend < s["needed"].values
            worst = (max(d[(d.label == lab) & (d.profile_iters == et)]["rel_error_vs_reference"].iloc[0]
                     for lab, et in zip(s["label"], extend) if et < s.loc[s.label == lab, "needed"].iloc[0]) * 100
                     if wrong.any() else 0.0)
            print("  se<=%-12.3f %10d %7.1f%% %14s" % (se, budget, 100*budget/exh,
                  ("%d(%.1f)" % (int(wrong.sum()), worst)) if wrong.any() else "0"))


if __name__ == "__main__":
    main()
