# Ontology retrieval and top-K preparation

The ontology input is a flat JSON object whose keys are contiguous integer ids and whose values are non-empty narration lists. `../disease_id_desc.json` uses this format.

## 1. Compute encoder matrix

The input CSV needs an image path column (default: `filepath`). All filesystem and checkpoint locations are command-line parameters:

```bash
python prepare_top_k_concepts/calculate_similarities_single_encoder.py \
  --csv "$TRAIN_CSV" \
  --csv-prefix "$IMAGE_ROOT" \
  --image-key filepath \
  --ontology-json disease_id_desc.json \
  --encoder pathgenclip \
  --checkpoint "$PATHGEN_CHECKPOINT" \
  --out-dir artifacts/pathgen
```

Valid encoders are `conch`, `pathgenclip`, `clip-b32`, `clip-l14`, `b2h`, and `musk`. MUSK additionally requires `--musk-tokenizer`. Cosine similarities are mapped from `[-1, 1]` to `[0, 1]`, and the maximum narration score is retained for each ontology id. Output remains float32 until calibration.

For large datasets, launch contiguous shards with the same arguments plus `--num-shards N --shard-rank R`. Each job writes `memberships_db_rank_R.h5`; restore dataset order with:

```bash
python prepare_top_k_concepts/p3_reducer.py \
  --input-dir artifacts/pathgen --num-shards 8
```

## 2. Calibrate and aggregate encoders

```bash
python prepare_top_k_concepts/p4_synthesizer.py \
  --membership-files \
    artifacts/pathgen/memberships_db.h5 \
    artifacts/conch/memberships_db.h5 \
    artifacts/musk/memberships_db.h5 \
  --out-dir artifacts/ensemble
```

Each encoder is beta-CDF calibrated independently per ontology. Invalid method-of-moments fits fall back to a tie-aware empirical midrank CDF. Encoder matrices must have identical `N x O` shapes and are summed elementwise.

## 3. Pick concepts

```bash
python prepare_top_k_concepts/p5_topk_picker.py \
  --h5 artifacts/ensemble/memberships_db.h5 --k 3
```

The result stores `class_top_k_ids`, `class_top_k_probs`, and `class_1`. Pass it to training with `--concept-ids-h5`.
