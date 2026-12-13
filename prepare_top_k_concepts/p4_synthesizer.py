"""Calibrate and aggregate ontology similarities from multiple encoders."""

import argparse
import os

import h5py
import numpy as np
from scipy import stats


def read_similarities(path):
    with h5py.File(path, "r") as handle:
        return handle["memberships_db"][:]


def empirical_midrank(samples):
    """Tie-aware empirical CDF using the midpoint of every tied rank block."""
    samples = np.asarray(samples, dtype=np.float64)
    order = np.argsort(samples, kind="mergesort")
    sorted_values = samples[order]
    result = np.empty(samples.size, dtype=np.float64)
    start = 0
    while start < samples.size:
        end = start + 1
        while end < samples.size and sorted_values[end] == sorted_values[start]:
            end += 1
        # Mid-distribution CDF: P(X < x) + 0.5 * P(X = x).
        result[order[start:end]] = (start + end) / (2.0 * samples.size)
        start = end
    return result


def beta_uniform_quantile_transform(samples):
    samples = np.asarray(samples, dtype=np.float64)
    if samples.size < 2 or not np.isfinite(samples).all():
        return empirical_midrank(samples)
    mean = samples.mean(dtype=np.float64)
    variance = samples.var(ddof=1, dtype=np.float64)
    upper_variance = mean * (1.0 - mean)
    if not (0.0 < mean < 1.0 and 0.0 < variance < upper_variance):
        return empirical_midrank(samples)
    common = upper_variance / variance - 1.0
    alpha = mean * common
    beta = (1.0 - mean) * common
    if not (np.isfinite(alpha) and np.isfinite(beta) and alpha > 0 and beta > 0):
        return empirical_midrank(samples)
    transformed = stats.beta.cdf(samples, alpha, beta)
    return transformed if np.isfinite(transformed).all() else empirical_midrank(samples)


def transform_similarities_array(similarities):
    similarities = np.asarray(similarities, dtype=np.float64)
    transformed = np.empty_like(similarities)
    for concept_idx in range(similarities.shape[1]):
        transformed[:, concept_idx] = beta_uniform_quantile_transform(
            similarities[:, concept_idx]
        )
    return transformed


def aggregate_similarities(arrays):
    if not arrays:
        raise ValueError("At least one membership matrix is required")
    shape = arrays[0].shape
    if any(array.shape != shape for array in arrays):
        raise ValueError("All encoder membership matrices must have the same shape")
    aggregate = np.zeros(shape, dtype=np.float64)
    for array in arrays:
        aggregate += transform_similarities_array(array)
    return aggregate


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--membership-files", nargs="+", required=True,
        help="One memberships_db.h5 path per encoder.",
    )
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    aggregate = aggregate_similarities(
        [read_similarities(path) for path in args.membership_files]
    )
    os.makedirs(args.out_dir, exist_ok=True)
    output = os.path.join(args.out_dir, "memberships_db.h5")
    with h5py.File(output, "w") as handle:
        handle.create_dataset("memberships_db", data=aggregate.astype(np.float32))
        handle.attrs["encoders"] = len(args.membership_files)
    print(f"Saved {output} with shape {aggregate.shape}")


if __name__ == "__main__":
    main()
