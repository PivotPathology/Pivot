"""Configured MI-Zero evaluation over precomputed WSI embeddings."""

import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--model-config", default=None)
    parser.add_argument("--feature-name", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="bf16")
    parser.add_argument("--output", default="mizero_results.csv")
    return parser.parse_args()


def resolve(value, base):
    expanded = os.path.expandvars(value)
    if "${" in expanded:
        raise ValueError(f"Unresolved environment variable in path: {value}")
    path = Path(expanded).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def load_tasks(path):
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as handle:
        tasks = json.load(handle)["tasks"]
    for item in tasks.values():
        for key in ("data_source", "prompt_file", "csv_file"):
            item[key] = resolve(item[key], path.parent)
    return tasks


def autocast_context(device, precision):
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def evaluate_task(name, metadata, model, tokenizer, device, args):
    from conch.downstream.wsi_datasets import WSIEmbeddingDataset
    from conch.downstream.zeroshot_path import zero_shot_classifier
    from zeroshot_path import run_mizero, zero_shot_classifier_musk

    dataset = WSIEmbeddingDataset(
        df=pd.read_csv(metadata["csv_file"]),
        data_source=str(metadata["data_source"] / args.feature_name),
        use_h5=True,
        index_col=metadata.get("index_col", "slide_id"),
        target_col=metadata.get("target_col", "Diagnosis"),
        label_map=metadata["label_map"],
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers
    )
    idx_to_class = {value: key for key, value in metadata["label_map"].items()}
    with metadata["prompt_file"].open(encoding="utf-8") as handle:
        prompts = json.load(handle)["0"]
    classnames = [prompts["classnames"][idx_to_class[idx]] for idx in range(len(idx_to_class))]
    if args.model_name == "musk":
        weights = zero_shot_classifier_musk(
            model, classnames, prompts["templates"], device=device, tokenizer=tokenizer
        ).float()
    else:
        weights = zero_shot_classifier(
            model, classnames, prompts["templates"], device=device, tokenizer=tokenizer
        )
    amp = autocast_context(device, args.precision)
    with amp, torch.no_grad():
        results, _ = run_mizero(
            model, weights, loader, device, topj=[100], dump_results=True,
            metrics=["roc_auc", "weighted_f1", "acc"],
        )
    return {
        "task_name": name,
        "acc": results["acc"][100],
        "auc": results["roc_auc"][100],
        "f1": results["weighted_f1"][100],
    }


def main():
    args = parse_args()
    import factory

    device = torch.device(args.device)
    tasks = load_tasks(args.config)
    model, tokenizer, _ = factory.get_model(
        args.model_name,
        args.checkpoint,
        args.model_config,
        device=device,
        precision=args.precision,
    )
    if tokenizer is None or not hasattr(model, "encode_text"):
        raise ValueError(f"{args.model_name!r} is image-only and cannot run MI-Zero")
    model = model.to(device).eval()
    rows = [
        evaluate_task(name, metadata, model, tokenizer, device, args)
        for name, metadata in tasks.items()
    ]
    Path(args.output).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
