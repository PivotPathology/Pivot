# Training launchers

The launchers read dataset, checkpoint, token, and output locations from environment variables. Run them from the repository root.

Example:

```bash
export TRAIN_CSV=/datasets/quilt/train.csv
export IMAGE_ROOT=/datasets/quilt/images/
export ONTOLOGY_IDS_H5=/artifacts/membership_top_3_class.h5
export OPENAI_B32_CHECKPOINT=/checkpoints/ViT-B-32.pt
export NPROC_PER_NODE=8
bash examples/context_quilt_b32.sh
```

For official KEP weights, use `context_kep.sh`; `KEP_MODEL` selects `ViT-B-16-KEP` (default) or `ViT-B-32-KEP`. The loader discards the KEP knowledge teacher and maps the trained text and visual projection keys into the Pivot model.

`torchrun` supplies `LOCAL_RANK`, `RANK`, and `WORLD_SIZE` for DDP and global feature gathering. Use the test suite for CPU-only checks; the launchers target CUDA training.
