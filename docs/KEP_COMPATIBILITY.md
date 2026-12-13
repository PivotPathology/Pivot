# KEP checkpoint compatibility

Reference source: (LINKS REMOVED DUE TO THE LIMITATIONS FROM AAAI)

Adapter revision: `b4774c7e3891755de4b0252ee40b519b28748f83`.

The reference source is MIT licensed. KEP source and weights are not included. The adapter implements the checkpoint-facing architecture:

- `visual` is the ViT-B/32 or BiomedCLIP-style ViT-B/16 tower;
- `visual_head` is the official 512-512-512 MLP;
- `text.bert_model.*` maps to `text.transformer.*`;
- `text.mlp_embed.*` maps to `text.proj.*` with 768-512-512 biased layers;
- derived BERT position/token-type buffers are regenerated for compatibility across Transformers versions;
- `knowledge.*` is omitted because the frozen pretraining teacher is not used for Pivot fine-tuning or inference.

Use `--model ViT-B-32-KEP --pretrained "$KEP_CHECKPOINT"` or the corresponding B/16 config. Model construction and state-dict mapping can be tested on CPU; checkpoint validation and training require KEP weights and CUDA.
