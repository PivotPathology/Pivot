"""Encode configured WSI regions into HDF5 feature files."""

import argparse
import json
import os
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


class SlideRegionsDataset(Dataset):
    def __init__(self, coords, level, image_size, filepath, transform):
        self.coords = coords
        self.level = int(level)
        self.image_size = int(image_size)
        self.filepath = str(filepath)
        self.transform = transform
        self.slide = None

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, index):
        if self.slide is None:
            import openslide

            self.slide = openslide.OpenSlide(self.filepath)
        x, y = (int(value) for value in self.coords[index])
        region = self.slide.read_region(
            (x, y), self.level, (self.image_size, self.image_size)
        ).convert("RGB")
        return index, self.transform(region)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--model-config", default=None)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--wsi-path-csv", required=True)
    parser.add_argument("--wsi-root", default=None)
    parser.add_argument("--region-root", required=True)
    parser.add_argument("--store-root", required=True)
    parser.add_argument("--filename-column", default="filename")
    parser.add_argument("--filepath-column", default="filepath")
    parser.add_argument("--slide-id-column", default="slide_id")
    parser.add_argument("--slide-suffix", default=".svs")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="bf16")
    parser.add_argument("--coordinate-scale", type=float, default=256.0)
    parser.add_argument("--shard-rank", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    return parser.parse_args()


def resolve(value, base):
    value = os.path.expandvars(value)
    if "${" in value:
        raise ValueError(f"Unresolved environment variable in path: {value}")
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def load_tasks(path):
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle)["tasks"]
    return {name: resolve(item["task_csv"], path.parent) for name, item in raw.items()}


def model_dtype(precision):
    return {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]


def main():
    args = parse_args()
    import factory

    if not 0 <= args.shard_rank < args.num_shards:
        raise ValueError("shard-rank must be in [0, num-shards)")
    device = torch.device(args.device)
    dtype = model_dtype(args.precision)
    tasks = load_tasks(args.config)
    wsi_frame = pd.read_csv(args.wsi_path_csv)
    if wsi_frame[args.filename_column].duplicated().any():
        raise ValueError("WSI filename column contains duplicates")
    wsi_base = (
        Path(args.wsi_root).expanduser().resolve()
        if args.wsi_root else Path(args.wsi_path_csv).resolve().parent
    )
    path_lookup = {
        str(filename): str(resolve(str(filepath), wsi_base))
        for filename, filepath in zip(
            wsi_frame[args.filename_column], wsi_frame[args.filepath_column]
        )
    }
    model, _, preprocess = factory.get_model(
        args.model_name,
        args.checkpoint,
        args.model_config,
        device=device,
        precision=args.precision,
    )
    model = model.to(device=device, dtype=dtype).eval()

    for task_name, task_csv in tasks.items():
        start_time = time.time()
        task_frame = pd.read_csv(task_csv)
        task_frame = task_frame[task_frame.index % args.num_shards == args.shard_rank]
        output_dir = Path(args.store_root) / task_name / args.run_name
        output_dir.mkdir(parents=True, exist_ok=True)
        for processed, (_, row) in enumerate(task_frame.iterrows(), start=1):
            slide_id = str(row[args.slide_id_column])
            filename = slide_id + args.slide_suffix
            if filename not in path_lookup:
                raise KeyError(f"No WSI path found for {filename}")
            region_path = Path(args.region_root) / f"{slide_id}.h5"
            output_path = output_dir / f"{slide_id}.h5"
            if output_path.exists():
                continue
            with h5py.File(region_path, "r") as handle:
                actual_coords = handle["actual_coords"][:]
                virtual_coords = handle["virtual_coords"][:]
                level = handle["level"][()]
                patch_size = handle["patch_step"][()]
            dataset = SlideRegionsDataset(
                actual_coords, level, patch_size, path_lookup[filename], preprocess
            )
            loader = DataLoader(
                dataset, batch_size=args.batch_size, shuffle=False,
                num_workers=args.workers, pin_memory=device.type == "cuda",
            )
            features = None
            for indices, regions in loader:
                with torch.inference_mode():
                    batch = model.encode_image(
                        regions.to(device=device, dtype=dtype, non_blocking=True)
                    ).float().cpu().numpy()
                if features is None:
                    features = np.empty((len(dataset), batch.shape[1]), dtype=np.float32)
                features[indices.numpy()] = batch
            if features is None:
                raise ValueError(f"No regions found for slide {slide_id}")
            with h5py.File(output_path, "w") as handle:
                handle.create_dataset("features", data=features)
                handle.create_dataset("coords", data=virtual_coords / args.coordinate_scale)
            elapsed = time.time() - start_time
            print(f"{task_name} {processed}/{len(task_frame)} {slide_id} {elapsed:.1f}s")


if __name__ == "__main__":
    main()
