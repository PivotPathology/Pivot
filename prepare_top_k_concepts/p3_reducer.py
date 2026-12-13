"""Concatenate contiguous retrieval shards back into dataset order."""

import argparse
import os

import h5py
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    arrays = []
    columns = None
    for rank in range(args.num_shards):
        path = os.path.join(args.input_dir, f"memberships_db_rank_{rank}.h5")
        with h5py.File(path, "r") as handle:
            array = handle["memberships_db"][:]
        if array.ndim != 2:
            raise ValueError(f"Expected a 2D matrix in {path}, got {array.shape}")
        columns = array.shape[1] if columns is None else columns
        if array.shape[1] != columns:
            raise ValueError(f"Incompatible shard shape in {path}: {array.shape}")
        arrays.append(array)
    combined = np.concatenate(arrays, axis=0)
    output = args.output or os.path.join(args.input_dir, "memberships_db.h5")
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with h5py.File(output, "w") as handle:
        handle.create_dataset("memberships_db", data=combined)
        handle.attrs["num_shards"] = args.num_shards
    print(f"Saved {output} with shape {combined.shape}")


if __name__ == "__main__":
    main()
