#!/usr/bin/env bash
set -euo pipefail

: "${TRAIN_CSV:?Set TRAIN_CSV to the training CSV file}"
: "${IMAGE_ROOT:?Set IMAGE_ROOT to the image root}"
: "${ONTOLOGY_IDS_H5:?Set ONTOLOGY_IDS_H5 to membership_top_3_class.h5}"
: "${KEP_CHECKPOINT:?Set KEP_CHECKPOINT to an official KEP checkpoint}"

KEP_MODEL="${KEP_MODEL:-ViT-B-16-KEP}"
if [[ "$KEP_MODEL" != "ViT-B-16-KEP" && "$KEP_MODEL" != "ViT-B-32-KEP" ]]; then
  echo "KEP_MODEL must be ViT-B-16-KEP or ViT-B-32-KEP" >&2
  exit 2
fi
ONTOLOGY_JSON="${ONTOLOGY_JSON:-$(pwd)/disease_id_desc.json}"
torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-8}" src/training/main.py \
  --dataset-type csv --train-data "$TRAIN_CSV" --csv-prefix "$IMAGE_ROOT" \
  --csv-caption-key caption --csv-img-key image_name --csv-separator , \
  --model "$KEP_MODEL" --pretrained "$KEP_CHECKPOINT" \
  --pivot --concept-ids-h5 "$ONTOLOGY_IDS_H5" --concepts-json "$ONTOLOGY_JSON" \
  --optimizer adam --center-crop-train --lr 1e-5 --warmup 200 \
  --batch-size "${BATCH_SIZE:-512}" --epochs "${EPOCHS:-15}" \
  --workers "${WORKERS:-8}" --precision "${PRECISION:-amp_bfloat16}" \
  --gather-with-grad --name "${RUN_NAME:-pivot_kep}" --seed "${SEED:-0}" \
  --lr-scheduler const --beta1 0.9 --beta2 0.98 --wd 0.1 --eps 1e-6
