"""T1. Data preparation (README, Section 7).

Pass 1 (this file, so far): read HIGGS.csv.gz once, in chunks, and
  * write the validation and test rows to val.f32 and test.f32;
  * send every training row to a random bucket file (first half of the shuffle);
  * accumulate the normalization statistics of the training rows.

Pass 2 (next step): shuffle each bucket in memory and append it to train.f32.

Usage:
    python prepare_data.py --csv data/raw/HIGGS.csv.gz --out data
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

N_COLS = 29                      # label + 28 features
N_TRAIN = 10_000_000
N_VAL = 500_000
N_TEST = 500_000


class RunningStats:
    """Mean and variance of each feature in one streaming pass.

    Uses the parallel form of Welford's algorithm (Chan et al.): each chunk's
    count, mean and sum of squared deviations (M2) are merged into the totals.
    Computed in float64 so that 10 million additions do not lose precision.
    """

    def __init__(self, n_features):
        self.n = 0
        self.mean = np.zeros(n_features)
        self.m2 = np.zeros(n_features)

    def update(self, x):
        x = x.astype(np.float64)
        n_b = x.shape[0]
        if n_b == 0:
            return
        mean_b = x.mean(axis = 0)
        m2_b = ((x - mean_b) ** 2).sum(axis = 0)
        n = self.n + n_b
        delta = mean_b - self.mean
        self.mean += delta * n_b / n
        self.m2 += m2_b + delta ** 2 * self.n * n_b / n
        self.n = n

    def std(self):
        return np.sqrt(self.m2 / self.n)


def pass1(csv_path, out_dir, n_buckets, seed, chunk_rows):
    """Read the CSV once. Return (bucket paths, rows per bucket, stats)."""
    os.makedirs(out_dir, exist_ok = True)
    bucket_dir = os.path.join(out_dir, "buckets")
    os.makedirs(bucket_dir, exist_ok = True)

    bucket_paths = [os.path.join(bucket_dir, f"b{i:03d}.f32") for i in range(n_buckets)]
    buckets = [open(p, "wb") for p in bucket_paths]
    bucket_rows = np.zeros(n_buckets, dtype = np.int64)
    val_f = open(os.path.join(out_dir, "val.f32"), "wb")
    test_f = open(os.path.join(out_dir, "test.f32"), "wb")

    rng = np.random.default_rng(seed)        # the only source of randomness
    stats = RunningStats(N_COLS - 1)
    row = 0                                  # index of the first row of the chunk

    reader = pd.read_csv(csv_path, header = None, dtype = np.float32,
                         chunksize = chunk_rows, engine = "c")
    for chunk in reader:
        a = np.ascontiguousarray(chunk.to_numpy(dtype = np.float32))
        k = a.shape[0]

        # Split the chunk at the train / val / test boundaries.
        i_val = np.clip(N_TRAIN - row, 0, k)
        i_test = np.clip(N_TRAIN + N_VAL - row, 0, k)
        train, val, test = a[:i_val], a[i_val:i_test], a[i_test:]

        if len(train):
            stats.update(train[:, 1:])                     # features only
            b = rng.integers(0, n_buckets, size = len(train))
            order = np.argsort(b, kind = "stable")         # group rows by bucket
            b_sorted = b[order]
            starts = np.searchsorted(b_sorted, np.arange(n_buckets + 1))
            for i in range(n_buckets):
                s, e = starts[i], starts[i + 1]
                if e > s:
                    train[order[s:e]].tofile(buckets[i])
                    bucket_rows[i] += e - s
        if len(val):
            val.tofile(val_f)
        if len(test):
            test.tofile(test_f)

        row += k
        print(f"  pass 1: {row:>11,} rows", flush = True)

    for f in buckets + [val_f, test_f]:
        f.close()

    expected = N_TRAIN + N_VAL + N_TEST
    if row != expected:
        raise RuntimeError(f"read {row} rows, expected {expected}")
    assert bucket_rows.sum() == N_TRAIN
    return bucket_paths, bucket_rows, stats


def main():
    ap = argparse.ArgumentParser(description = __doc__,
                                 formatter_class = argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default = "data/raw/HIGGS.csv.gz")
    ap.add_argument("--out", default = "data")
    ap.add_argument("--buckets", type = int, default = 64)
    ap.add_argument("--seed", type = int, default = 2026)
    ap.add_argument("--chunk-rows", type = int, default = 500_000)
    args = ap.parse_args()

    t0 = time.perf_counter()
    paths, rows, stats = pass1(args.csv, args.out, args.buckets, args.seed, args.chunk_rows)
    t1 = time.perf_counter()

    print(f"pass 1 done in {t1 - t0:.1f} s")
    print(f"rows per bucket: min {rows.min():,}  max {rows.max():,}")
    print("mean:", np.round(stats.mean, 4))
    print("std: ", np.round(stats.std(), 4))

    # Saved temporarily, until pass 2 writes the final meta.json.
    with open(os.path.join(args.out, "pass1.json"), "w") as f:
        json.dump({"seed": args.seed, "bucket_rows": rows.tolist(),
                   "mean": stats.mean.tolist(), "std": stats.std().tolist(),
                   "t_pass1": t1 - t0}, f, indent = 1)


if __name__ == "__main__":
    main()
