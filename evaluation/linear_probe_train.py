"""Train reproducible linear probes on precomputed HDF5 features."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import h5py
import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Linear-probe task JSON")
    parser.add_argument("--features-root", required=True)
    parser.add_argument("--models", nargs="+", required=True, help="Feature subdirectories")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--skip-missing", action="store_true")
    return parser.parse_args()


def load_task_names(config_path, selected=None):
    with Path(config_path).expanduser().resolve().open(encoding="utf-8") as handle:
        tasks = json.load(handle).get("tasks")
    if not isinstance(tasks, dict) or not tasks:
        raise ValueError("Linear-probe config must contain a non-empty tasks object")
    if selected:
        missing = set(selected) - set(tasks)
        if missing:
            raise ValueError(f"Unknown selected tasks: {sorted(missing)}")
    names = selected or list(tasks)
    for name in names:
        safe_component(name, "task name")
    return names


def safe_component(value, label):
    path = Path(value)
    if path.is_absolute() or len(path.parts) != 1 or value in {".", ".."}:
        raise ValueError(f"{label} must be a single path component: {value!r}")
    return value


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def remap_labels(labels):
    classes, remapped = np.unique(labels, return_inverse=True)
    if len(classes) < 2:
        raise ValueError("Linear probing requires at least two classes")
    return remapped.astype(np.int64), classes


def split_indices(labels, train_fraction, seed):
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train-fraction must be between 0 and 1")
    indices = np.arange(len(labels))
    train, validation = train_test_split(
        indices,
        train_size=train_fraction,
        random_state=seed,
        shuffle=True,
        stratify=labels,
    )
    return train, validation


def train_once(features, labels, args, run_seed):
    set_seed(run_seed)
    train_indices, validation_indices = split_indices(labels, args.train_fraction, run_seed)
    train_dataset = TensorDataset(
        torch.from_numpy(features[train_indices]), torch.from_numpy(labels[train_indices])
    )
    validation_dataset = TensorDataset(
        torch.from_numpy(features[validation_indices]),
        torch.from_numpy(labels[validation_indices]),
    )
    generator = torch.Generator().manual_seed(run_seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=args.workers,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
    )
    device = torch.device(args.device)
    model = nn.Linear(features.shape[1], int(labels.max()) + 1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for _ in range(args.epochs):
        for batch_features, batch_labels in train_loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_features), batch_labels)
            loss.backward()
            optimizer.step()

    predictions, targets = [], []
    model.eval()
    with torch.inference_mode():
        for batch_features, batch_labels in validation_loader:
            predictions.append(model(batch_features.to(device)).argmax(dim=1).cpu().numpy())
            targets.append(batch_labels.numpy())
    predictions = np.concatenate(predictions)
    targets = np.concatenate(targets)
    return float(accuracy_score(targets, predictions)), float(
        balanced_accuracy_score(targets, predictions)
    )


def load_features(path):
    with h5py.File(path, "r") as handle:
        features = np.asarray(handle["features"][:], dtype=np.float32)
        labels = np.asarray(handle["class_idx"][:])
    if features.ndim != 2 or labels.ndim != 1 or len(features) != len(labels):
        raise ValueError(f"Malformed feature file: {path}")
    if not np.isfinite(features).all():
        raise ValueError(f"Non-finite feature values in {path}")
    labels, original_classes = remap_labels(labels)
    return features, labels, original_classes.tolist()


def summarize(values):
    array = np.asarray(values, dtype=np.float64)
    return {"mean": float(array.mean()), "std": float(array.std(ddof=0))}


def evaluate(args):
    if args.runs < 1 or args.epochs < 1:
        raise ValueError("runs and epochs must be positive")
    task_names = load_task_names(args.config, args.tasks)
    root = Path(args.features_root).expanduser().resolve()
    results = {}
    rows = []
    for model_name in args.models:
        safe_component(model_name, "model name")
        results[model_name] = {}
        for task_name in task_names:
            feature_path = root / model_name / f"{task_name}.h5"
            if not feature_path.is_file():
                if args.skip_missing:
                    print(f"Skipping missing feature file: {feature_path}")
                    continue
                raise FileNotFoundError(feature_path)
            features, labels, classes = load_features(feature_path)
            run_results = []
            for run in range(args.runs):
                run_seed = args.seed + run
                accuracy, balanced_accuracy = train_once(features, labels, args, run_seed)
                record = {
                    "run": run + 1,
                    "seed": run_seed,
                    "accuracy": accuracy,
                    "balanced_accuracy": balanced_accuracy,
                }
                run_results.append(record)
                rows.append({"model": model_name, "task": task_name, **record})
                print(
                    f"{model_name} {task_name} run {run + 1}/{args.runs}: "
                    f"accuracy={accuracy:.4f}, balanced_accuracy={balanced_accuracy:.4f}"
                )
            accuracy_summary = summarize([item["accuracy"] for item in run_results])
            balanced_summary = summarize(
                [item["balanced_accuracy"] for item in run_results]
            )
            results[model_name][task_name] = {
                "feature_file": str(feature_path),
                "classes": classes,
                "runs": run_results,
                "accuracy": accuracy_summary,
                "balanced_accuracy": balanced_summary,
            }
    return results, rows


def write_results(results, rows, output_dir):
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "linear_probe_results.json"
    run_csv_path = output_dir / "linear_probe_runs.csv"
    summary_csv_path = output_dir / "linear_probe_summary.csv"
    table_csv_path = output_dir / "linear_probe_table.csv"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    with run_csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["model", "task", "run", "seed", "accuracy", "balanced_accuracy"],
        )
        writer.writeheader()
        writer.writerows(rows)
    with summary_csv_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "model", "task", "accuracy_mean", "accuracy_std",
            "balanced_accuracy_mean", "balanced_accuracy_std",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for model_name, tasks in results.items():
            for task_name, result in tasks.items():
                writer.writerow(
                    {
                        "model": model_name,
                        "task": task_name,
                        "accuracy_mean": result["accuracy"]["mean"],
                        "accuracy_std": result["accuracy"]["std"],
                        "balanced_accuracy_mean": result["balanced_accuracy"]["mean"],
                        "balanced_accuracy_std": result["balanced_accuracy"]["std"],
                    }
                )
    task_names = []
    for tasks in results.values():
        for task_name in tasks:
            if task_name not in task_names:
                task_names.append(task_name)
    with table_csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["Model", *task_names, "Average"])
        writer.writeheader()
        for model_name, tasks in results.items():
            row = {"Model": model_name}
            values = []
            for task_name in task_names:
                if task_name not in tasks:
                    row[task_name] = ""
                    continue
                mean = 100.0 * tasks[task_name]["balanced_accuracy"]["mean"]
                std = 100.0 * tasks[task_name]["balanced_accuracy"]["std"]
                row[task_name] = f"{mean:.1f} +/- {std:.1f}"
                values.append(mean)
            row["Average"] = f"{np.mean(values):.1f}" if values else ""
            writer.writerow(row)
    return json_path, run_csv_path, summary_csv_path, table_csv_path


def main():
    args = parse_args()
    results, rows = evaluate(args)
    paths = write_results(results, rows, args.output_dir)
    print("Saved linear-probe results: " + ", ".join(str(path) for path in paths))


if __name__ == "__main__":
    main()
