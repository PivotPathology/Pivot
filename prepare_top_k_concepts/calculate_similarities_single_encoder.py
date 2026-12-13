"""Compute image-to-ontology affinities for one retrieval encoder."""

import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import open_clip

REPO_ROOT = Path(__file__).resolve().parents[1]


class CsvImageDataset(Dataset):
    def __init__(
        self, csv_path, image_key, transform, prefix="", separator=",",
        shard_rank=0, num_shards=1,
    ):
        frame = pd.read_csv(csv_path, sep=separator)
        start = len(frame) * shard_rank // num_shards
        end = len(frame) * (shard_rank + 1) // num_shards
        frame = frame.iloc[start:end]
        self.paths = frame[image_key].astype(str).tolist()
        self.transform = transform
        self.prefix = Path(prefix) if prefix else None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = Path(self.paths[index])
        if self.prefix is not None and not path.is_absolute():
            path = self.prefix / path
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, index


class MuskEncoderWrapper(nn.Module):
    def __init__(self, model, device):
        super().__init__()
        self.model = model
        self.device = device

    def encode_image(self, images):
        return self.model(
            image=images, with_head=True, out_norm=True
        )[0]

    def encode_text(self, tokenized):
        text_ids, padding = tokenized
        return self.model(
            text_description=text_ids,
            padding_mask=padding,
            with_head=True,
            out_norm=True,
        )[1]


class MuskTokenizerWrapper:
    def __init__(self, tokenizer, utils):
        self.tokenizer = tokenizer
        self.utils = utils

    def __call__(self, texts):
        encoded = [self.utils.xlm_tokenizer(x, self.tokenizer, max_len=100) for x in texts]
        return (
            torch.tensor([item[0] for item in encoded]),
            torch.tensor([item[1] for item in encoded]),
        )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--ontology-json", default=str(REPO_ROOT / "disease_id_desc.json"))
    parser.add_argument("--encoder", required=True, choices=[
        "conch", "pathgenclip", "clip-b32", "clip-l14", "b2h", "musk"
    ])
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--musk-tokenizer", default=None)
    parser.add_argument("--image-key", default="filepath")
    parser.add_argument("--csv-prefix", default="")
    parser.add_argument("--csv-separator", default=",")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--text-batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shard-rank", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="bf16")
    return parser.parse_args()


def load_flat_ontology(path):
    with open(path, encoding="utf-8") as handle:
        ontology = json.load(handle)
    concept_ids = sorted(int(key) for key in ontology)
    if concept_ids != list(range(len(concept_ids))):
        raise ValueError("Ontology ids must be contiguous integers starting at zero")
    narrations = []
    narration_concept_ids = []
    for concept_id in concept_ids:
        values = ontology[str(concept_id)]
        if not isinstance(values, list) or not values:
            raise ValueError(f"Ontology concept {concept_id} has no narration list")
        narrations.extend(str(value) for value in values)
        narration_concept_ids.extend([concept_id] * len(values))
    return narrations, torch.tensor(narration_concept_ids, dtype=torch.long), len(concept_ids)


def load_encoder(args, device):
    if args.encoder == "conch":
        if not args.checkpoint:
            raise ValueError("--checkpoint is required for CONCH")
        from conch.open_clip_custom import (
            create_model_from_pretrained,
            get_tokenizer,
            tokenize,
        )

        model, transform = create_model_from_pretrained(
            "conch_ViT-B-16", args.checkpoint, device=device
        )
        base_tokenizer = get_tokenizer()
        tokenizer = lambda texts: tokenize(texts=texts, tokenizer=base_tokenizer)
        return model, tokenizer, transform

    if args.encoder == "musk":
        if not args.musk_tokenizer:
            raise ValueError("--musk-tokenizer is required for MUSK")
        from musk import utils
        from timm import create_model
        from timm.data.constants import IMAGENET_INCEPTION_MEAN, IMAGENET_INCEPTION_STD
        from torchvision import transforms
        from transformers import XLMRobertaTokenizer

        base = create_model("musk_large_patch16_384")
        utils.load_model_and_may_interpolate("hf_hub:xiangjx/musk", base, "model|module", "")
        model = MuskEncoderWrapper(base, device)
        tokenizer = MuskTokenizerWrapper(
            XLMRobertaTokenizer(args.musk_tokenizer), utils
        )
        transform = transforms.Compose([
            transforms.Resize(384, interpolation=3, antialias=True),
            transforms.CenterCrop((384, 384)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_INCEPTION_MEAN, IMAGENET_INCEPTION_STD),
        ])
        return model, tokenizer, transform

    if not args.checkpoint:
        raise ValueError(f"--checkpoint is required for {args.encoder}")
    names = {
        "pathgenclip": "ViT-B-16",
        "clip-b32": "ViT-B-32",
        "clip-l14": "ViT-L-14-336",
        "b2h": "bertlarge_uni2h",
    }
    name = names[args.encoder]
    model, _, transform = open_clip.create_model_and_transforms(
        name, pretrained=args.checkpoint, device=device
    )
    return model, open_clip.get_tokenizer(name), transform


def move_tokens(tokens, device):
    if isinstance(tokens, (tuple, list)):
        return tuple(value.to(device) for value in tokens)
    if isinstance(tokens, dict):
        return {key: value.to(device) for key, value in tokens.items()}
    return tokens.to(device)


def autocast_context(device, precision):
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def encode_narrations(model, tokenizer, narrations, batch_size, device, precision):
    features = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(narrations), batch_size), desc="ontology text"):
            tokens = move_tokens(tokenizer(narrations[start:start + batch_size]), device)
            with autocast_context(device, precision):
                output = model.encode_text(tokens)
            features.append(F.normalize(output.float(), dim=-1).cpu())
    return torch.cat(features).to(device)


def reduce_narrations(similarities, narration_ids, concept_count):
    """Maximum narration score for each concept, preserving negative cosine values."""
    output = torch.full(
        (similarities.shape[0], concept_count),
        -torch.inf,
        device=similarities.device,
        dtype=similarities.dtype,
    )
    expanded_ids = narration_ids.to(similarities.device).expand(similarities.shape[0], -1)
    if hasattr(output, "scatter_reduce_"):
        output.scatter_reduce_(1, expanded_ids, similarities, reduce="amax", include_self=True)
    else:  # torch 1.9 fallback
        for concept_id in range(concept_count):
            output[:, concept_id] = similarities[:, narration_ids == concept_id].max(dim=1).values
    return output


def main():
    args = parse_args()
    if not 0 <= args.shard_rank < args.num_shards:
        raise ValueError("shard-rank must be in [0, num-shards)")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; pass --device cpu to run on the CPU")
    model, tokenizer, transform = load_encoder(args, device)
    model = model.to(device).eval()
    narrations, narration_ids, concept_count = load_flat_ontology(args.ontology_json)
    text_features = encode_narrations(
        model, tokenizer, narrations, args.text_batch_size, device, args.precision
    )
    dataset = CsvImageDataset(
        args.csv, args.image_key, transform, args.csv_prefix, args.csv_separator,
        args.shard_rank, args.num_shards,
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=device.type == "cuda",
    )
    memberships = np.empty((len(dataset), concept_count), dtype=np.float32)
    with torch.inference_mode():
        for images, indices in tqdm(loader, desc="images"):
            images = images.to(device, non_blocking=True)
            with autocast_context(device, args.precision):
                image_features = F.normalize(model.encode_image(images).float(), dim=-1)
            cosine = image_features @ text_features.T
            concept_cosine = reduce_narrations(cosine, narration_ids, concept_count)
            memberships[indices.numpy()] = ((concept_cosine + 1.0) / 2.0).cpu().numpy()

    os.makedirs(args.out_dir, exist_ok=True)
    filename = (
        f"memberships_db_rank_{args.shard_rank}.h5"
        if args.num_shards > 1 else "memberships_db.h5"
    )
    output = os.path.join(args.out_dir, filename)
    with h5py.File(output, "w") as handle:
        handle.create_dataset("memberships_db", data=memberships)
        handle.attrs["encoder"] = args.encoder
        handle.attrs["ontology_json"] = os.path.basename(args.ontology_json)
        handle.attrs["shard_rank"] = args.shard_rank
        handle.attrs["num_shards"] = args.num_shards
    print(f"Saved {output} with shape {memberships.shape}")


if __name__ == "__main__":
    main()
