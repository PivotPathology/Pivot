"""Extract top-K ontology ids from an aggregated membership matrix."""

import argparse
import os

import h5py
import numpy as np


def stable_softmax(values):
    shifted = values - values.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def pick_top_k(membership, k):
    if membership.ndim != 2 or not 0 < k <= membership.shape[1]:
        raise ValueError("k must be between 1 and the number of ontology concepts")
    top_ids = np.argsort(membership, axis=1)[:, -k:][:, ::-1]
    top_values = np.take_along_axis(membership, top_ids, axis=1)
    return top_ids.astype(np.int64), stable_softmax(top_values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5", required=True)
    parser.add_argument("--k", default=3, type=int)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    with h5py.File(args.h5, "r") as handle:
        membership = handle["memberships_db"][:]
    top_ids, top_probs = pick_top_k(membership, args.k)
    output = args.output or os.path.join(
        os.path.dirname(args.h5), f"membership_top_{args.k}_class.h5"
    )
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with h5py.File(output, "w") as handle:
        handle.create_dataset("class_1", data=top_ids[:, 0])
        handle.create_dataset("class_top_k_ids", data=top_ids)
        handle.create_dataset("class_top_k_probs", data=top_probs)
        handle.attrs["k"] = args.k
    print(f"Saved {output} with {top_ids.shape[0]} samples and K={args.k}")


if __name__ == "__main__":
    main()
