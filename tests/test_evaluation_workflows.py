import json
from types import SimpleNamespace

import numpy as np

from evaluation import factory
from evaluation.linear_probe_encode import load_tasks
from evaluation.linear_probe_train import (
    remap_labels,
    split_indices,
    train_once,
    write_results,
)


LINEAR_TASKS = {
    "CRC-100K", "SICAP", "WSSS4LUAD", "BACH", "CRC-MSI", "LC25000",
    "MHIST", "PanNuke", "RenalCell", "SkinCancer", "TCGA-TILs", "Databiox",
    "Osteo", "PatchCamelyon", "UNITOPath", "TCGA-UT", "OSCC", "ColonPath",
    "BRACS",
}


def test_factory_handlers_are_registered():
    handlers = set(factory.list_model_names())
    assert {
        "kep-vit-b-16", "kep-vit-b-32", "keep", "phenolip", "cpath_clip",
        "mrplip", "musk", "conch", "conceptclip", "phikon", "ctranspath",
    } <= handlers


def test_model_config_selects_one_entry_and_resolves_paths(tmp_path, monkeypatch):
    checkpoint = tmp_path / "weights.pt"
    monkeypatch.setenv("PIVOT_TEST_CHECKPOINT", str(checkpoint))
    config_path = tmp_path / "models.json"
    config_path.write_text(
        json.dumps(
            {
                "models": {
                    "kep-vit-b-16": {"checkpoint": "${PIVOT_TEST_CHECKPOINT}"},
                    "musk": {"tokenizer_path": "${UNSET_FOR_UNSELECTED_MODEL}"},
                }
            }
        ),
        encoding="utf-8",
    )
    settings = factory.load_model_config(config_path, "kep-vit-b-16")
    assert settings["checkpoint"] == str(checkpoint.resolve())


def test_linear_probe_task_config_contains_19_tasks(monkeypatch, tmp_path):
    monkeypatch.setenv("PIVOT_DATA_ROOT", str(tmp_path))
    tasks = load_tasks("evaluation/configs/linear_probe_tasks.example.json")
    assert set(tasks) == LINEAR_TASKS
    assert all(path.is_absolute() for path in tasks.values())


def test_stratified_split_preserves_classes():
    labels = np.repeat(np.arange(3), 10)
    train, validation = split_indices(labels, 0.8, seed=7)
    assert set(labels[train]) == {0, 1, 2}
    assert set(labels[validation]) == {0, 1, 2}


def test_linear_probe_run_is_reproducible_on_cpu():
    rng = np.random.default_rng(4)
    labels = np.repeat(np.arange(2), 20)
    features = rng.normal(size=(40, 5)).astype(np.float32)
    features[:, 0] += labels * 3.0
    labels, classes = remap_labels(labels)
    assert classes.tolist() == [0, 1]
    args = SimpleNamespace(
        train_fraction=0.8,
        batch_size=8,
        workers=0,
        device="cpu",
        epochs=2,
        learning_rate=1e-2,
    )
    first = train_once(features, labels, args, run_seed=11)
    second = train_once(features, labels, args, run_seed=11)
    assert first == second


def test_linear_probe_outputs_include_all_runs(tmp_path):
    results = {
        "model-a": {
            "task-a": {
                "accuracy": {"mean": 0.75, "std": 0.05},
                "balanced_accuracy": {"mean": 0.70, "std": 0.04},
            }
        }
    }
    rows = [
        {
            "model": "model-a", "task": "task-a", "run": 1, "seed": 0,
            "accuracy": 0.75, "balanced_accuracy": 0.70,
        }
    ]
    paths = write_results(results, rows, tmp_path)
    assert all(path.is_file() for path in paths)
    assert "70.0 +/- 4.0" in (tmp_path / "linear_probe_table.csv").read_text(
        encoding="utf-8"
    )
