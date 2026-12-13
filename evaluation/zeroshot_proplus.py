"""Prompt-ensemble zero-shot evaluation for the nine patch tasks."""

import argparse
import csv
import json
import os
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

EXPECTED_TASKS = {
    "CRC-100K", "SICAP", "WSSS4LUAD", "BACH", "CRC-MSI",
    "LC25000", "PanNuke", "RenalCell", "SkinCancer",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--model-config", default=None)
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="bf16")
    parser.add_argument("--output", default="zeroshot_patch_results.csv")
    return parser.parse_args()


def resolve_path(value, base_dir):
    expanded = os.path.expandvars(value)
    if "${" in expanded:
        raise ValueError(f"Unresolved environment variable in path: {value}")
    path = Path(expanded).expanduser()
    return path if path.is_absolute() else (base_dir / path).resolve()


def load_tasks(config_path, selected=None):
    config_path = Path(config_path).resolve()
    with config_path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    tasks = config["tasks"]
    unknown = set(tasks) - EXPECTED_TASKS
    missing = EXPECTED_TASKS - set(tasks)
    if unknown or missing:
        raise ValueError(f"Patch config must contain exactly nine tasks; missing={missing}, unknown={unknown}")
    if selected:
        unknown_selected = set(selected) - EXPECTED_TASKS
        if unknown_selected:
            raise ValueError(f"Unknown selected tasks: {unknown_selected}")
    names = selected or list(tasks)
    return {
        name: {
            "data_source": resolve_path(tasks[name]["data_source"], config_path.parent),
            "prompt_file": resolve_path(tasks[name]["prompt_file"], config_path.parent),
        }
        for name in names
    }


def autocast_context(device, precision):
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def eval_single_task(name, metadata, model, tokenizer, preprocess, device, args):
    from conch.downstream.zeroshot_path import run_zeroshot, zero_shot_classifier
    from zeroshot_path import zero_shot_classifier_musk

    dataset = ImageFolder(metadata["data_source"], transform=preprocess)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers
    )
    idx_to_class = {value: key for key, value in dataset.class_to_idx.items()}
    with metadata["prompt_file"].open(encoding="utf-8") as handle:
        prompts = json.load(handle)["0"]
    classnames = prompts["classnames"]
    classnames_text = [classnames[idx_to_class[idx]] for idx in range(len(idx_to_class))]
    if args.model_name == "musk":
        weights = zero_shot_classifier_musk(
            model, classnames_text, prompts["templates"], device=device, tokenizer=tokenizer
        ).float()
    else:
        weights = zero_shot_classifier(
            model, classnames_text, prompts["templates"], device=device, tokenizer=tokenizer
        )
    amp = autocast_context(device, args.precision)
    with amp, torch.no_grad():
        results, _ = run_zeroshot(
            model, weights, loader, device, dump_results=True,
            metrics=["bacc", "weighted_f1"],
        )
    return results


def main():
    args = parse_args()
    import factory

    device = torch.device(args.device)
    tasks = load_tasks(args.config, args.tasks)
    model, tokenizer, preprocess = factory.get_model(
        args.model_name,
        args.checkpoint,
        args.model_config,
        device=device,
        precision=args.precision,
    )
    if tokenizer is None or not hasattr(model, "encode_text"):
        raise ValueError(f"{args.model_name!r} is image-only and cannot run zero-shot evaluation")
    model = model.to(device).eval()
    rows = []
    for task_name, metadata in tasks.items():
        results = eval_single_task(
            task_name, metadata, model, tokenizer, preprocess, device, args
        )
        print(task_name, results)
        rows.append({"task_name": task_name, **results})
    fieldnames = sorted({key for row in rows for key in row}, key=lambda x: x != "task_name")
    Path(args.output).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
