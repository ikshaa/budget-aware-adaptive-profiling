#!/usr/bin/env python3
"""
Predictor / analysis for the capstone
"Budget-Aware Adaptive Profiling for ML Workload Performance Prediction".

Consumes the summary.csv produced by profiling_harness_v3.py and answers
three questions the project cares about:

  1. COLD prediction: how well can we predict full-run iteration time and
     peak memory from STATIC features alone (no profiling)? This is the
     hard regime and it needs a lot of configs to work.
  2. WARM prediction: how well does a cheap short profile predict the full
     run? This is the easy regime and it defines how much profiling you can
     skip.
  3. BUDGET prediction: can we predict, from static features, how long a
     config needs to be profiled (its stabilization length)? That is the
     adaptive policy in model form.

Usage:
  python train_predictor.py --summary summary.csv
"""

import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import LeaveOneOut, KFold


def mape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean(np.abs((y - p) / y)) * 100)


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def cv_predict(X, y, model_fn):
    splitter = LeaveOneOut() if len(y) < 30 else KFold(5, shuffle=True, random_state=0)
    preds = np.zeros(len(y))
    for tr, te in splitter.split(X):
        preds[te] = model_fn().fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
    return preds


def static_features(df):
    return pd.concat(
        [pd.get_dummies(df["workload"], prefix="wl"),
         df[[c for c in ["batch_size", "size_param", "param_count"] if c in df.columns]]],
        axis=1,
    ).astype(float)


MODELS = {
    "RandomForest": lambda: RandomForestRegressor(n_estimators=300, random_state=0),
    "GradBoost": lambda: GradientBoostingRegressor(random_state=0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="summary.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.summary)
    print("Loaded %d configs from %s\n" % (len(df), args.summary))
    X = static_features(df)

    print("=" * 60)
    print("1. COLD prediction from static features only (CV MAPE %)")
    print("=" * 60)
    print("%-14s %12s %12s" % ("model", "time", "peak_mem"))
    for name, fn in MODELS.items():
        t = mape(df["ref_time_s"], cv_predict(X, df["ref_time_s"], fn))
        row = "%-14s %11.1f%%" % (name, t)
        if "ref_mem_mb" in df and df["ref_mem_mb"].notna().all():
            m = mape(df["ref_mem_mb"], cv_predict(X, df["ref_mem_mb"], fn))
            row += " %11.1f%%" % m
        print(row)

    if "short_time_s" in df.columns:
        print("\n" + "=" * 60)
        print("2. WARM prediction: short profile vs full run")
        print("=" * 60)
        te = np.abs(df["short_time_s"] - df["ref_time_s"]) / df["ref_time_s"] * 100
        print("time  : mean %.2f%%  max %.2f%%" % (te.mean(), te.max()))
        if "short_mem_mb" in df and df["short_mem_mb"].notna().all():
            me = np.abs(df["short_mem_mb"] - df["ref_mem_mb"]) / df["ref_mem_mb"] * 100
            print("memory: mean %.2f%%  max %.2f%%" % (me.mean(), me.max()))
        print("(low error here means a short profile is enough for most configs)")

    if "stabilize_iters" in df.columns:
        print("\n" + "=" * 60)
        print("3. BUDGET prediction: stabilization length from static features")
        print("=" * 60)
        y = df["stabilize_iters"]
        print("actual stabilize_iters: min %d  median %d  max %d"
              % (y.min(), int(y.median()), y.max()))
        for name, fn in MODELS.items():
            p = cv_predict(X, y, fn)
            print("%-14s  MAE %.1f iters   MAPE %.1f%%" % (name, mae(y, p), mape(y, p)))
        print("(this is the adaptive-budget model: predict how long to profile each config)")


if __name__ == "__main__":
    main()
