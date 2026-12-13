#!/usr/bin/env bash
set -euo pipefail

: "${TRAIN_CSV:?Set TRAIN_CSV to the Quilt CSV file}"
: "${IMAGE_ROOT:?Set IMAGE_ROOT to the Quilt image root}"
: "${ONTOLOGY_IDS_H5:?Set ONTOLOGY_IDS_H5 to membership_top_3_class.h5}"
: "${OPENAI_B32_CHECKPOINT:?Set OPENAI_B32_CHECKPOINT to the ViT-B/32 checkpoint}"

ONTOLOGY_JSON="${ONTOLOGY_JSON:-$(pwd)/disease_id_desc.json}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
TORCHRUN_ARGS=(--nproc_per_node="$NPROC_PER_NODE")
if [[ "${NNODES:-1}" == "1" ]]; then
  TORCHRUN_ARGS+=(--standalone)
else
  : "${MASTER_ADDR:?Set MASTER_ADDR for multi-node DDP}"
  : "${MASTER_PORT:?Set MASTER_PORT for multi-node DDP}"
  : "${NODE_RANK:?Set NODE_RANK for multi-node DDP}"
  TORCHRUN_ARGS+=(--nnodes="$NNODES" --node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT")
fi

torchrun "${TORCHRUN_ARGS[@]}" src/training/main.py \
  --dataset-type csv --train-data "$TRAIN_CSV" --csv-prefix "$IMAGE_ROOT" \
  --csv-caption-key caption --csv-img-key image_name --csv-separator , \
  --model ViT-B-32 --pretrained "openai:${OPENAI_B32_CHECKPOINT}" \
  --pivot --concept-ids-h5 "$ONTOLOGY_IDS_H5" --concepts-json "$ONTOLOGY_JSON" \
  --optimizer adam --center-crop-train --lr 1e-5 --warmup 200 \
  --batch-size "${BATCH_SIZE:-512}" --epochs "${EPOCHS:-15}" \
  --workers "${WORKERS:-8}" --precision "${PRECISION:-amp_bfloat16}" \
  --gather-with-grad --name "${RUN_NAME:-pivot_quilt_b32}" --seed "${SEED:-0}" \
  --lr-scheduler const --beta1 0.9 --beta2 0.98 --wd 0.1 --eps 1e-6
