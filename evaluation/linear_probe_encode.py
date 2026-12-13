"""Encode ImageFolder datasets into HDF5 features for linear probing."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import tempfile
from contextlib import nullcontext
from pathlib import Path

import h5py
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Linear-probe task JSON")
    parser.add_argument("--model-name", required=True, help="Factory model handler")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--model-config", default=None, help="Parameterized model resource JSON")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--run-name", required=True, help="Output subdirectory for this encoder")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="bf16")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_path(value, base_dir):
    expanded = os.path.expandvars(value)
    if "${" in expanded or (os.name == "nt" and "%" in expanded):
        raise ValueError(f"Unresolved environment variable in path: {value}")
    path = Path(expanded).expanduser()
    return path if path.is_absolute() else (base_dir / path).resolve()


def load_tasks(config_path, selected=None):
    config_path = Path(config_path).expanduser().resolve()
    with config_path.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    tasks = raw.get("tasks")
    if not isinstance(tasks, dict) or not tasks:
        raise ValueError("Linear-probe config must contain a non-empty tasks object")
    if selected:
        missing = set(selected) - set(tasks)
        if missing:
            raise ValueError(f"Unknown selected tasks: {sorted(missing)}")
    names = selected or list(tasks)
    for name in names:
        safe_component(name, "task name")
    return {
        name: resolve_path(tasks[name]["data_source"], config_path.parent)
        for name in names
    }


def precision_dtype(precision):
    return {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }[precision]


def model_input_dtype(model, fallback):
    first_floating = None
    for parameter in model.parameters():
        if parameter.is_floating_point():
            first_floating = first_floating or parameter.dtype
            if parameter.ndim >= 2:
                return parameter.dtype
    return first_floating or fallback


def safe_component(value, label):
    path = Path(value)
    if path.is_absolute() or len(path.parts) != 1 or value in {".", ".."}:
        raise ValueError(f"{label} must be a single path component: {value!r}")
    return value


def encode_images(model, images):
    linear_encoder = getattr(model, "encode_image_for_linear_probe", None)
    if linear_encoder is not None:
        return linear_encoder(images)
    encoder = model.encode_image
    try:
        parameters = inspect.signature(encoder).parameters
    except (TypeError, ValueError):
        parameters = {}
    return encoder(images, normalize=False) if "normalize" in parameters else encoder(images)


def encode_task(task_name, data_source, model, preprocess, device, dtype, args):
    if not data_source.is_dir():
        raise FileNotFoundError(f"Dataset directory not found for {task_name}: {data_source}")
    dataset = ImageFolder(data_source, transform=preprocess)
    if not dataset:
        raise ValueError(f"Dataset {task_name} is empty: {data_source}")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    output_dir = (
        Path(args.output_root).expanduser().resolve()
        / safe_component(args.run_name, "run-name")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{task_name}.h5"
    if output_path.exists() and not args.overwrite:
        print(f"Skipping existing feature file: {output_path}")
        return output_path

    temporary = tempfile.NamedTemporaryFile(
        prefix=f".{task_name}.", suffix=".tmp", dir=output_dir, delete=False
    )
    temporary_path = Path(temporary.name)
    temporary.close()
    offset = 0
    feature_store = None
    try:
        with h5py.File(temporary_path, "w") as handle:
            label_store = handle.create_dataset("class_idx", shape=(len(dataset),), dtype="i8")
            handle.attrs["task_name"] = task_name
            handle.attrs["model_handler"] = args.model_name
            handle.attrs["class_to_idx"] = json.dumps(dataset.class_to_idx, sort_keys=True)
            for images, labels in tqdm(loader, desc=f"Encoding {task_name}"):
                images = images.to(device=device, dtype=dtype, non_blocking=True)
                amp = (
                    torch.autocast(device_type="cuda", dtype=dtype)
                    if device.type == "cuda" and dtype in {torch.float16, torch.bfloat16}
                    else nullcontext()
                )
                with torch.inference_mode(), amp:
                    features = encode_images(model, images)
                features = features.float().cpu()
                if features.ndim != 2:
                    raise ValueError(
                        f"Image encoder returned shape {tuple(features.shape)}; expected [batch, dim]"
                    )
                if feature_store is None:
                    feature_store = handle.create_dataset(
                        "features", shape=(len(dataset), features.shape[1]), dtype="f4"
                    )
                end = offset + len(labels)
                feature_store[offset:end] = features.numpy()
                label_store[offset:end] = labels.numpy()
                offset = end
            if offset != len(dataset):
                raise RuntimeError(f"Encoded {offset} of {len(dataset)} samples")
        os.replace(temporary_path, output_path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
    print(f"Saved {len(dataset)} feature vectors to {output_path}")
    return output_path


def main():
    args = parse_args()
    import factory

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    tasks = load_tasks(args.config, args.tasks)
    model, _, preprocess = factory.get_model(
        args.model_name,
        args.checkpoint,
        args.model_config,
        device=device,
        precision=args.precision,
    )
    model.to(device).eval()
    dtype = model_input_dtype(model, precision_dtype(args.precision))
    for task_name, data_source in tasks.items():
        encode_task(task_name, data_source, model, preprocess, device, dtype, args)


if __name__ == "__main__":
    main()
