# Pivot: Pathology Vision Ontology Text Alignment

This repository contains the Pivot implementation.

## Ubuntu installation

The supported runtime is Ubuntu with Python 3.10 and a CUDA-enabled PyTorch build. Install PyTorch for the CUDA version on the machine first, then run:

```bash
sudo apt-get update
sudo apt-get install -y libopenslide0
python -m pip install -e '.[training]'
python -m pip install -r requirements-evaluation.txt
```

Optional evaluators such as CONCH and MUSK must be installed separately. Authentication tokens, dataset paths, and checkpoint paths are configured at runtime.

## External files that may contain local paths

Copy `evaluation/configs/model_resources.example.json` to the git-ignored `evaluation/configs/model_resources.json`. Use this file for checkpoints, model and tokenizer directories, external repository locations, and CPath-CLIP or experimental OpenCLIP architecture configs. Pass it with `--model-config`.

The following paths belong in external files rather than a single CLI argument:

| External file | Path-bearing fields | Required action |
| --- | --- | --- |
| Provider OpenCLIP architecture JSON, supplied through `open_clip_config_path` | `vision_cfg.timm_model_pretrained_pth`, `vision_cfg.hf_model_name_or_path`, `text_cfg.hf_model_name`, `text_cfg.hf_tokenizer_name` | Replace stale absolute paths with paths valid on the target machine, or with public Hugging Face/timm model identifiers. This also applies to architecture JSON files inside the external CPath-CLIP repository. |
| Training or retrieval CSV | The column selected by `--csv-img-key` or `--image-key` | Store relative image paths and provide their common root through `--csv-prefix`. Absolute paths copied from another machine must be rewritten in the CSV. |
| WSI index CSV passed through `--wsi-path-csv` | The column selected by `--filepath-column` | Store paths relative to `--wsi-root`, or replace stale absolute paths in the CSV. |

Public model identifiers such as `microsoft/...` and `hf-hub:...` are not dead paths and should normally remain unchanged. `HF_HOME` controls the local cache. The exported PhenoLIP `open_clip_config.json` does not need its text-model fields edited because `text_model_path` overrides them at load time. KEEP `config.json` also needs no runtime path edit; sanitize optional `_name_or_path` metadata only if redistributing that external directory. MR-PLIP, MUSK, CONCH, Phikon, PLIP, and ordinary checkpoints are fully covered by CLI arguments or `model_resources.json`.

Dataset task JSON files under `evaluation/configs/` already support environment variables. Copy them only when the dataset directory layout, task CSV names, or label mappings differ; no Python edit is required.

## Reproduction workflow

1. Prepare one affinity matrix per retrieval encoder and aggregate them as described in `prepare_top_k_concepts/README.md`.
2. Extract the top three ontology ids for each image.
3. Launch training with one of the parameterized scripts under `examples/`.
4. Configure and run patch or WSI evaluation using `evaluation/README.md`.
5. Encode features and run the 19-task linear-probe protocol using the same evaluation guide.

The ontology is the flat `id -> [narrations]` mapping in `disease_id_desc.json`; no hierarchy conversion is required.

## Distributed training

Training uses PyTorch DDP through `torchrun`, which is supported by OpenCLIP. For one node:

```bash
NPROC_PER_NODE=8 bash examples/context_quilt_b32.sh
```

The script reads data and checkpoint locations from environment variables and contains a multi-node branch using `NNODES`, `NODE_RANK`, `MASTER_ADDR`, and `MASTER_PORT`. `BATCH_SIZE` is per process; the global batch is `BATCH_SIZE * WORLD_SIZE`.

The training scripts use deterministic resize/center crop, Adam, IOC, and VOC. The TOC ablation is disabled. Training data and compute resources are not included.

## KEP compatibility

`ViT-B-32-KEP` and `ViT-B-16-KEP` model configurations accept official KEP checkpoints. The adapter and provenance are documented in `docs/KEP_COMPATIBILITY.md`.

## Evaluation tasks

The patch protocol contains exactly nine tasks: CRC-100K, SICAP, WSSS4LUAD, BACH, CRC-MSI, LC25000, PanNuke, RenalCell, and SkinCancer. Every task uses its configured prompt templates as an ensemble.

WSI-level evaluation uses MI-Zero (LINKS REMOVED DUE TO THE LIMITATIONS FROM AAAI). The MI-Zero evaluation code is not included here.

## Data sources

Training uses the caption column from Quilt-1M, PathCap, and PathGen. Dataset downloads and model weights remain subject to their upstream licenses and access terms.

Pivot is based on OpenCLIP. The KEP adapter follows the MIT-licensed KEP implementation; `docs/KEP_COMPATIBILITY.md` records the source revision.
