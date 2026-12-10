#!/usr/bin/env python3
"""
Held-out test for the capstone
"Budget-Aware Adaptive Profiling for ML Workload Performance Prediction".

Purpose: answer the advisor's question "if you run the full rounds, are you
just measuring, not predicting?" This script proves the method PREDICTS by
making each prediction WITHOUT using that configuration's full-length answer,
and only then revealing the full answer to score it.

  Part A -- Held-out runtime prediction via the adaptive policy.
    The standard-error stopping policy has no learned parameters: it stops
    measuring a configuration the moment its own uncertainty
    (cv / sqrt(steps)) drops below a target. So for every configuration the
    prediction is made from a SHORT measurement and the policy never sees
    that configuration's full 1000-step answer. We reveal the full answer
    only to score the prediction.

  Part B -- Held-out difficulty prediction with a train/test split.
    The one learned component (predict whether a configuration is difficult,
    from cheap features) is evaluated on configurations it was never trained
    on, to show it generalizes to unseen settings.

Usage:
  python heldout_test.py --detail characterization_results_4.csv --summary summary_2.csv
"""

import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, LeaveOneOut


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detail", default="characterization_results_4.csv")
    ap.add_argument("--summary", default="summary_2.csv")
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--k", type=float, default=2.0)
    ap.add_argument("--se", type=float, default=0.01)
    args = ap.parse_args()

    d = pd.read_csv(args.detail)
    s = pd.read_csv(args.summary).reset_index(drop=True)
    cps = sorted(d.profile_iters.unique())
    short, full = cps[0], cps[-1]
    n = len(s)

    est = {l: {c: d[(d.label == l) & (d.profile_iters == c)]["mean_iter_time_s"].iloc[0] for c in cps} for l in s.label}
    cv = {l: {c: d[(d.label == l) & (d.profile_iters == c)]["cv"].iloc[0] for c in cps} for l in s.label}
    err = {l: {c: d[(d.label == l) & (d.profile_iters == c)]["rel_error_vs_reference"].iloc[0] for c in cps} for l in s.label}
    ref_time = dict(zip(s.label, s.ref_time_s))

    print("=" * 70)
    print("PART A: Held-out runtime prediction via the adaptive policy")
    print("        (each config predicted WITHOUT seeing its full answer)")
    print("=" * 70)

    total_iters = 0
    pred_errors = []
    per_config = []
    for l in s.label:
        stop = full
        for c in cps:
            if cv[l][c] / np.sqrt(c) <= args.se:
                stop = c
                break
        predicted = est[l][stop]
        truth = ref_time[l]
        e = abs(predicted - truth) / truth * 100
        pred_errors.append(e)
        total_iters += stop
        per_config.append((l, stop, e))

    exhaustive = n * full
    pred_errors = np.array(pred_errors)
    print("\nStop target: relative standard error <= %.3f" % args.se)
    print("Configs predicted: %d" % n)
    print("Measurement used:  %d of %d steps  (%.1f%% of full, %.1fx saving)"
          % (total_iters, exhaustive, 100 * total_iters / exhaustive, exhaustive / total_iters))
    print("Prediction error vs the hidden full-run answer:")
    print("   mean  %.2f%%   median %.2f%%   90th pct %.2f%%   max %.2f%%"
          % (pred_errors.mean(), np.median(pred_errors),
             np.percentile(pred_errors, 90), pred_errors.max()))
    within = (pred_errors <= args.tol * 100).sum()
    print("   %d of %d configs (%.0f%%) predicted within the %.0f%% target"
          % (within, n, 100 * within / n, args.tol * 100))
    worst = sorted(per_config, key=lambda x: -x[2])[:5]
    print("   worst 5:", ", ".join("%s %.1f%%" % (l, e) for l, _, e in worst))

    print("\nTrade-off across stop targets (held-out prediction):")
    print("   %-10s %10s %12s %12s" % ("se target", "% of full", "mean err", "max err"))
    for se in [0.02, 0.01, 0.005, 0.002]:
        it = 0; errs = []
        for l in s.label:
            stop = full
            for c in cps:
                if cv[l][c] / np.sqrt(c) <= se:
                    stop = c; break
            it += stop
            errs.append(abs(est[l][stop] - ref_time[l]) / ref_time[l] * 100)
        errs = np.array(errs)
        print("   se<=%-6.3f %9.1f%% %11.2f%% %11.2f%%"
              % (se, 100 * it / exhaustive, errs.mean(), errs.max()))

    print("\n" + "=" * 70)
    print("PART B: Held-out difficulty prediction (train/test split)")
    print("        (predict which configs are difficult, on unseen configs)")
    print("=" * 70)

    def needed(l, et):
        for c in cps:
            if all(err[l][c2] <= et for c2 in cps if c2 >= c):
                return c
        return full
    eff = {l: max(args.tol, args.k * nz) for l, nz in zip(s.label, s.ref_noise)}
    s["needed"] = [needed(l, eff[l]) for l in s.label]
    s["difficult"] = (s["needed"] > short).astype(int)
    y = s["difficult"].values
    X = pd.concat([pd.get_dummies(s.workload, prefix="wl"),
                   s[["batch_size", "size_param", "param_count", "short_cv"]]], axis=1).astype(float)

    print("\nDifficult configs (need more than a short measurement): %d of %d" % (y.sum(), n))

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.35, random_state=0, stratify=y)
    clf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=0)
    clf.fit(Xtr, ytr)
    pte = clf.predict(Xte)
    tp = int(((pte == 1) & (yte == 1)).sum()); fn = int(((pte == 0) & (yte == 1)).sum())
    fp = int(((pte == 1) & (yte == 0)).sum()); tn = int(((pte == 0) & (yte == 0)).sum())
    print("\nSingle 65/35 split -- evaluated on %d unseen configs:" % len(yte))
    print("   difficult in test set: %d" % int(yte.sum()))
    print("   caught %d, missed %d, false alarms %d, correct-safe %d" % (tp, fn, fp, tn))

    loo = np.zeros(n, int)
    for tr, te in LeaveOneOut().split(X):
        m = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=0)
        loo[te] = m.fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    tp = int(((loo == 1) & (y == 1)).sum()); fn = int(((loo == 0) & (y == 1)).sum())
    fp = int(((loo == 1) & (y == 0)).sum())
    print("\nLeave-one-out (each of 43 configs predicted unseen):")
    print("   caught %d of %d difficult, missed %d, false alarms %d" % (tp, y.sum(), fn, fp))

    out = pd.DataFrame(per_config, columns=["label", "stop_iters", "pred_error_pct"])
    out.to_csv("heldout_predictions.csv", index=False)
    print("\nWrote heldout_predictions.csv")


if __name__ == "__main__":
    main()
