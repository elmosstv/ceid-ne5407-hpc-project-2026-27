"""T1. Data preparation (README, Section 7).

Pass 1: read HIGGS.csv.gz once, in chunks, and
  * write the validation and test rows to val.f32 and test.f32;
  * send every training row to a random bucket file (first half of the shuffle);
  * accumulate the normalization statistics of the training rows.

Pass 2: shuffle each bucket in memory and append it to train.f32, then delete
the buckets and write meta.json.

Usage:
    python prepare_data.py --csv data/raw/HIGGS.csv.gz --out data
    python prepare_data.py --pass2-only      # rerun pass 2 on existing buckets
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


def pass2(out_dir, bucket_paths, bucket_rows, seed):
    """Shuffle each bucket in memory and append it to train.f32.

    Only one bucket (about 1/64 of the training split) is in memory at a time.
    Random bucket assignment in pass 1 followed by a uniform permutation of
    every bucket gives a uniform permutation of all training rows.
    """
    rng = np.random.default_rng([seed, 2])    # a stream independent of pass 1
    train_path = os.path.join(out_dir, "train.f32")
    written = 0
    with open(train_path, "wb") as out:
        for i, (path, rows) in enumerate(zip(bucket_paths, bucket_rows)):
            a = np.fromfile(path, dtype = np.float32).reshape(-1, N_COLS)
            if a.shape[0] != rows:
                raise RuntimeError(f"{path}: {a.shape[0]} rows, expected {rows}")
            a = a[rng.permutation(a.shape[0])]
            a.tofile(out)
            written += a.shape[0]
            print(f"  pass 2: bucket {i + 1}/{len(bucket_paths)}, {written:>11,} rows",
                  flush = True)
    if written != N_TRAIN:
        raise RuntimeError(f"wrote {written} training rows, expected {N_TRAIN}")
    for path in bucket_paths:
        os.remove(path)
    os.rmdir(os.path.dirname(bucket_paths[0]))
    return train_path


def sha256_of(path, block = 1 << 24):
    """Checksum of the source file, so meta.json records what it was made from."""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description = __doc__,
                                 formatter_class = argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default = "data/raw/HIGGS.csv.gz")
    ap.add_argument("--out", default = "data")
    ap.add_argument("--buckets", type = int, default = 64)
    ap.add_argument("--seed", type = int, default = 2026)
    ap.add_argument("--chunk-rows", type = int, default = 500_000)
    ap.add_argument("--pass2-only", action = "store_true",
                    help = "reuse the buckets and pass1.json of an earlier pass 1")
    args = ap.parse_args()
    pass1_json = os.path.join(args.out, "pass1.json")

    if args.pass2_only:
        with open(pass1_json) as f:
            p1 = json.load(f)
        if p1["seed"] != args.seed:
            raise SystemExit(f"pass 1 used seed {p1['seed']}, not {args.seed}")
        rows = np.array(p1["bucket_rows"], dtype = np.int64)
        paths = [os.path.join(args.out, "buckets", f"b{i:03d}.f32") for i in range(len(rows))]
        mean, std, t_pass1 = p1["mean"], p1["std"], p1["t_pass1"]
        print(f"reusing pass 1 ({len(rows)} buckets)")
    else:
        t0 = time.perf_counter()
        paths, rows, stats = pass1(args.csv, args.out, args.buckets, args.seed, args.chunk_rows)
        t_pass1 = time.perf_counter() - t0
        mean, std = stats.mean.tolist(), stats.std().tolist()
        print(f"pass 1 done in {t_pass1:.1f} s")
        print(f"rows per bucket: min {rows.min():,}  max {rows.max():,}")
        # Kept so that pass 2 can be rerun alone with --pass2-only.
        with open(pass1_json, "w") as f:
            json.dump({"seed": args.seed, "bucket_rows": rows.tolist(),
                       "mean": mean, "std": std, "t_pass1": t_pass1}, f, indent = 1)

    t0 = time.perf_counter()
    pass2(args.out, paths, rows, args.seed)
    t_pass2 = time.perf_counter() - t0
    print(f"pass 2 done in {t_pass2:.1f} s")

    meta = {
        "n_cols": N_COLS,
        "rows": {"train": N_TRAIN, "val": N_VAL, "test": N_TEST},
        "files": {"train": "train.f32", "val": "val.f32", "test": "test.f32"},
        "mean": mean,                # of the 28 features, training rows only
        "std": std,
        "seed": args.seed,
        "n_buckets": len(rows),
        "source": os.path.basename(args.csv),
        "source_sha256": sha256_of(args.csv),
        "t_pass1": t_pass1,
        "t_pass2": t_pass2,
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent = 1)
    os.remove(pass1_json)
    print("wrote", os.path.join(args.out, "meta.json"))


if __name__ == "__main__":
    main()
