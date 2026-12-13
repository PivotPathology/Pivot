# Evaluation

Configure local paths through JSON files and CLI arguments. Copy the example configs instead of editing Python files.

## ROI tasks

```bash
export PIVOT_DATA_ROOT=/datasets/pivot
python evaluation/zeroshot_proplus.py \
  --config evaluation/configs/patch_tasks.example.json \
  --model-name MODEL_NAME \
  --checkpoint "$CHECKPOINT" --precision bf16 \
  --batch-size 256 \
  --output artifacts/patch_results.csv
```

The config contains CRC-100K, SICAP, WSSS4LUAD, BACH, CRC-MSI, LC25000, PanNuke, RenalCell, and SkinCancer.

## WSI feature extraction and MI-Zero

```bash
python evaluation/zeroshot_wsis_encoder.py \
  --config evaluation/configs/wsi_encode.example.json \
  --model-name MODEL_NAME --checkpoint "$CHECKPOINT" --run-name RUN_NAME \
  --wsi-path-csv "$WSI_INDEX_CSV" --region-root "$REGION_ROOT" \
  --store-root "$PIVOT_WSI_FEATURE_ROOT" \
  --filename-column filename --filepath-column filepath

python evaluation/zeroshot_wsi_mizero.py \
  --config evaluation/configs/wsi_tasks.example.json \
  --model-name MODEL_NAME --checkpoint "$CHECKPOINT" \
  --feature-name RUN_NAME --output artifacts/wsi_results.csv
```

Use `--shard-rank` and `--num-shards` to split WSI encoding across jobs. The default index columns are generic English names and can be overridden.

## Model factory and resource paths

`factory.py` registers the available model handlers and imports optional packages only when their handlers are selected. Pass local resources directly with `--checkpoint` or group them in a JSON file passed through `--model-config`. Relative paths in that file are resolved from its parent directory after environment-variable expansion.

Copy `configs/model_resources.example.json`, retain the required model entries, export the referenced variables, and run:

```bash
cp evaluation/configs/model_resources.example.json \
  evaluation/configs/model_resources.json
export PIVOT_KEP_B16_CHECKPOINT=/models/kep/ViT-B-16.pt
export HF_HOME=/models/huggingface
python evaluation/zeroshot_proplus.py \
  --config evaluation/configs/patch_tasks.example.json \
  --model-name kep-vit-b-16 \
  --model-config evaluation/configs/model_resources.json \
  --output artifacts/kep_b16_patch_results.csv
```

The factory supports the listed OpenCLIP variants, CONCH, CPath-CLIP, CTransPath, KEEP, MR-PLIP, MUSK, PhenoLIP, Phikon, PLIP, UNI, and ConceptCLIP. List the registered names without loading weights with:

```bash
python -c "from evaluation.factory import list_model_names; print(*list_model_names(), sep='\n')"
```

Some experimental OpenCLIP architectures require a provider JSON file. Set `open_clip_config_path` to that file or its config directory; the factory registers it before model construction. Use `architecture` and `tokenizer_model` when an exported checkpoint uses names that differ from the handler defaults. The root README lists provider JSON fields that may contain machine-specific paths.

KEEP uses its exported local model directory. PhenoLIP also needs a local text model directory. MUSK needs its SentencePiece tokenizer. CPath-CLIP and MR-PLIP need their external repository and checkpoint paths. The example model config shows the corresponding keys. Obtain external repositories from their official sources and pin the revisions used for the experiment.

Set `HF_TOKEN` or run `huggingface-cli login` for tests that access Hugging Face resources.

Image-only handlers such as UNI, Phikon, and CTransPath support feature encoding and linear probing, but not zero-shot text evaluation.

## Linear probing

`configs/linear_probe_tasks.example.json` defines the 19 linear-probe datasets separately from the nine zero-shot tasks. Each dataset must use the `ImageFolder` layout:

```text
DATASET_ROOT/
  class_a/
    image_001.png
  class_b/
    image_002.png
```

Encode features once per model:

```bash
export PIVOT_DATA_ROOT=/datasets/pivot
python evaluation/linear_probe_encode.py \
  --config evaluation/configs/linear_probe_tasks.example.json \
  --model-name kep-vit-b-16 \
  --model-config evaluation/configs/model_resources.json \
  --output-root artifacts/linear_features --run-name kep-vit-b-16 \
  --batch-size 128 --precision bf16
```

Use `--tasks CRC-100K SICAP` for a subset. Existing HDF5 files are preserved unless `--overwrite` is specified. Each file stores `features`, `class_idx`, the class mapping, and model/task metadata.

Train the probes on CPU or CUDA:

```bash
python evaluation/linear_probe_train.py \
  --config evaluation/configs/linear_probe_tasks.example.json \
  --features-root artifacts/linear_features \
  --models kep-vit-b-16 \
  --output-dir artifacts/linear_probe \
  --runs 10 --epochs 1 --seed 0 --device cuda
```

Each run uses a seeded stratified 80/20 split by default. The JSON contains all run-level values; `linear_probe_runs.csv` contains one row per run, and `linear_probe_summary.csv` reports the mean and population standard deviation across runs. `linear_probe_table.csv` contains balanced accuracy percentages and run standard deviations in wide-table form. All runs contribute to the reported statistics.

## Ubuntu setup

Install the project, evaluation dependencies, and OpenSlide system library:

```bash
sudo apt-get update
sudo apt-get install -y libopenslide0
python -m pip install -e .
python -m pip install -r requirements-evaluation.txt
```

Some research models require packages from their pinned repositories. These packages are not installed as unversioned Git dependencies.
