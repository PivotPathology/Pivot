"""Model factory for patch, WSI, and linear-probe evaluation."""

from __future__ import annotations

import importlib
import json
import os
import sys
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn


_PATH_FIELDS = {
    "cache_dir",
    "checkpoint",
    "config_path",
    "dino_checkpoint",
    "open_clip_config_path",
    "processor_path",
    "repository_path",
    "text_checkpoint",
    "text_model_path",
    "tokenizer_path",
    "weights_path",
}


# handler: (OpenCLIP architecture, checkpoint prefix, checkpoint required)
_OPEN_CLIP_MODELS = {
    "open-clip-vit-b-32": ("ViT-B-32", "", True),
    "open-clip-vit-b-16": ("ViT-B-16", "", True),
    "open-clip-vit-b-16-biogpt": ("ViT-B-16", "", True),
    "open-clip-vit-s-16": ("ViT-S-16", "", True),
    "open-clip-vit-t-16": ("ViT-T-16", "", True),
    "openai-clip-vit-b-32": ("ViT-B-32", "openai:", True),
    "openai-clip-vit-b-16": ("ViT-B-16", "openai:", True),
    "openai-clip-vit-l-14-336": ("ViT-L-14-336", "openai:", True),
    "openai-clip-vit-l-14-quickgelu": ("ViT-L-14-quickgelu", "openai:", True),
    "clip-vit-l-14-336": ("ViT-L-14-336", "", True),
    "coca_ViT-B-32": ("coca_ViT-B-32", "", True),
    "coca_ViT-L-14": ("coca_ViT-L-14", "", True),
    "pathgen-clip": ("ViT-B-16", "", True),
    "pathgen-clip-l": ("ViT-L-14-336", "", True),
    "vit-b-16-tm4-384": ("ViT-B-16-tm4-384", "", True),
    "vit-b-16-tm7.2-768": ("ViT-B-16-tm7.2-768", "", True),
    "vit-b-16-tm8.2-768": ("ViT-B-16-tm8.2-768", "", True),
    "vit-b-16-tm9.2-768": ("ViT-B-16-tm9.2-768", "", True),
    "vit-s-16-tm6-384": ("ViT-S-16-tm6-384", "", True),
    "vit-s-16-tm7.2-384": ("ViT-S-16-tm7.2-384", "", True),
    "vit-s-16-tm8.2-384": ("ViT-S-16-tm8.2-384", "", True),
    "vit-s-16-tm9.2-384": ("ViT-S-16-tm9.2-384", "", True),
    "vit-t-16-tm4-384": ("ViT-T-16-tm4-384", "", True),
    "vit-t-16-tm6-384": ("ViT-T-16-tm6-384", "", True),
    "vit-t-16-tm7.2-384": ("ViT-T-16-tm7.2-384", "", True),
    "vit-t-16-tm8.2-384": ("ViT-T-16-tm8.2-384", "", True),
    "vit-t-16-tm9.2-384": ("ViT-T-16-tm9.2-384", "", True),
    "biomed-b-16": ("biomedclip_clip_local", "", True),
    "uni-biomedbert-large": ("uni-biomedbert-large", "", True),
    "biomedclip_clip_local_bertlarge": ("biomedclip_clip_local_bertlarge", "", True),
    "uni-biomedbert-large-768": ("uni-biomedbert-large-768", "", True),
    "uni-biomedbert-base-768": ("uni-biomedbert-base-768", "", True),
    "biomedclip_clip_local_bertlarge_phikon": ("biomedclip_clip_local_bertlarge_phikon", "", True),
    "biomedclip_clip_local_bertbase_phikon": ("biomedclip_clip_local_bertbase_phikon", "", True),
    "biomedclip_clip_local_bertlarge_dino": ("biomedclip_clip_local_bertlarge_dino", "", True),
    "biomedclip_clip_local_bertbase_dino": ("biomedclip_clip_local_bertbase_dino", "", True),
    "biomedclip_clip_local_bertbase_vitl16": ("biomedclip_clip_local_bertbase_vitl16", "", True),
    "biomedclip_clip_local_bertlarge_vitl16": ("biomedclip_clip_local_bertlarge_vitl16", "", True),
    "bmb_b_dinov2_518_vits14": ("bmb_b_dinov2_518_vits14", "", True),
    "bmb_s_dinov2_518_vits14": ("bmb_s_dinov2_518_vits14", "", True),
    "biomedbert-rn50-768": ("biomedbert-rn50-768", "", True),
    "biomedclip_clip_local_bertbase_phikon_siglip": ("biomedclip_clip_local_bertbase_phikon_siglip", "", True),
    "uni-biomedbert-large-768-siglip": ("uni-biomedbert-large-768-siglip", "", True),
    "bertlarge_virchow2": ("bertlarge_virchow2", "", True),
    "bertlarge_uni2h": ("bertlarge_uni2h", "", True),
    "kep-vit-b-16": ("ViT-B-16-KEP", "", True),
    "kep-vit-b-32": ("ViT-B-32-KEP", "", True),
    "open-clip-vit-b-16-kep": ("ViT-B-16-KEP", "", True),
    "uniclip": ("ViT-L-16-uni", "customclip:uni:", True),
    "uniclipslide": ("ViT-L-16-uni-slideloss", "customclip:uni:", True),
    "biomedclip": (
        "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        "",
        False,
    ),
    "quilt-b-16": ("hf-hub:wisdomik/QuiltNet-B-16", "", False),
    "quilt-b-16-pmb": ("hf-hub:wisdomik/QuiltNet-B-16-PMB", "", False),
}

_SPECIAL_MODELS = {
    "conceptclip",
    "cpath_clip",
    "ctranspath",
    "keep",
    "mrplip",
    "musk",
    "phenolip",
    "phikon",
    "plip",
    "conch",
    "uni",
}


def _optional_import(module_name: str, description: str):
    try:
        return importlib.import_module(module_name)
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(
            f"{description} is required for this model. Install its documented "
            f"dependency or add its repository to the model config."
        ) from exc


def _expand_string(value: str) -> str:
    expanded = os.path.expandvars(value)
    if "${" in expanded or (os.name == "nt" and "%" in expanded):
        raise ValueError(f"Unresolved environment variable: {value}")
    return expanded


def load_model_config(config_path: str | os.PathLike[str], model_name: str) -> dict[str, Any]:
    """Load one model's resource settings and resolve paths relative to the JSON."""
    path = Path(config_path).expanduser().resolve()
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise ValueError("Model config must be a JSON object")
    if "models" in raw:
        models = raw["models"]
        if model_name not in models:
            raise KeyError(f"Model config has no entry for {model_name!r}")
        selected = models[model_name]
    else:
        selected = raw
    if not isinstance(selected, dict):
        raise ValueError(f"Configuration for {model_name!r} must be a JSON object")

    settings: dict[str, Any] = {}
    for key, value in selected.items():
        if isinstance(value, str):
            value = _expand_string(value)
            if key in _PATH_FIELDS:
                candidate = Path(value).expanduser()
                value = str(candidate if candidate.is_absolute() else (path.parent / candidate).resolve())
        settings[key] = value
    settings["_config_path"] = str(path)
    return settings


def list_model_names() -> list[str]:
    """Return all named handlers without importing optional model packages."""
    return sorted(set(_OPEN_CLIP_MODELS) | _SPECIAL_MODELS)


def _checkpoint(settings: Mapping[str, Any], model_name: str) -> str:
    value = settings.get("checkpoint")
    if not value:
        raise ValueError(
            f"{model_name!r} requires --checkpoint or a checkpoint field in --model-config"
        )
    return str(value)


def _prefixed_checkpoint(checkpoint: str, prefix: str) -> str:
    return checkpoint if not prefix or checkpoint.startswith(prefix) else prefix + checkpoint


def _load_open_clip(
    model_name: str,
    settings: Mapping[str, Any],
    device: str | torch.device,
    precision: str,
):
    open_clip = _optional_import("open_clip", "Pivot OpenCLIP")
    if settings.get("open_clip_config_path"):
        open_clip.add_model_config(str(settings["open_clip_config_path"]))
    default_arch, prefix, required = _OPEN_CLIP_MODELS[model_name]
    architecture = str(settings.get("architecture", default_arch))
    checkpoint = settings.get("pretrained") or settings.get("checkpoint")
    if required and not checkpoint:
        checkpoint = _checkpoint(settings, model_name)
    if checkpoint:
        checkpoint = _prefixed_checkpoint(str(checkpoint), prefix)
    model, _, preprocess = open_clip.create_model_and_transforms(
        architecture,
        pretrained=checkpoint,
        precision=precision,
        device=device,
        cache_dir=settings.get("cache_dir"),
    )
    tokenizer_path = settings.get("tokenizer_path")
    if tokenizer_path:
        transformers = _optional_import("transformers", "transformers")
        tokenizer = transformers.AutoTokenizer.from_pretrained(str(tokenizer_path))
    else:
        tokenizer_name = str(settings.get("tokenizer_model", architecture))
        tokenizer = open_clip.get_tokenizer(tokenizer_name)
    model.eval()
    return model, tokenizer, preprocess


def _unwrap_features(value):
    if isinstance(value, (tuple, list)):
        return value[0]
    return value


class _NormalizedEncoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    @property
    def logit_scale(self):
        return self.model.logit_scale

    def encode_image(self, images, normalize=True):
        features = _unwrap_features(self.model.encode_image(images))
        return nn.functional.normalize(features, dim=-1) if normalize else features

    def encode_image_for_linear_probe(self, images):
        return _unwrap_features(self.model.encode_image(images))

    def encode_text(self, texts, normalize=True):
        features = _unwrap_features(self.model.encode_text(texts))
        return nn.functional.normalize(features, dim=-1) if normalize else features


class _RemoteClipEncoder(nn.Module):
    """Preserve remote-code CLIP methods that expose their own normalize flag."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    @property
    def logit_scale(self):
        return self.model.logit_scale

    def encode_image(self, images, normalize=True):
        return _unwrap_features(self.model.encode_image(images, normalize=normalize))

    def encode_image_for_linear_probe(self, images):
        return _unwrap_features(self.model.encode_image(images, normalize=False))

    def encode_text(self, texts, normalize=True):
        return _unwrap_features(self.model.encode_text(texts, normalize=normalize))


class _ImageOnlyEncoder(nn.Module):
    def __init__(self, model, encode_fn=None):
        super().__init__()
        self.model = model
        self._encode_fn = encode_fn

    def encode_image(self, images, normalize=True):
        features = self._encode_fn(self.model, images) if self._encode_fn else self.model(images)
        features = _unwrap_features(features)
        return nn.functional.normalize(features, dim=-1) if normalize else features

    def encode_image_for_linear_probe(self, images):
        return self.encode_image(images, normalize=False)

    def encode_text(self, *_args, **_kwargs):
        raise NotImplementedError("This image-only encoder cannot run zero-shot text evaluation")


class _ProcessorImageTransform:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, image):
        return self.processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)


class _ProcessorTokenizer:
    def __init__(self, processor, max_length: int | None = None):
        self.processor = processor
        self.max_length = max_length

    def __call__(self, texts):
        kwargs = {"return_tensors": "pt", "padding": True, "truncation": True}
        if self.max_length is not None:
            kwargs.update(max_length=self.max_length, padding="max_length")
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        return tokenizer(text=texts, **kwargs)


class _InputIdsTokenizer(_ProcessorTokenizer):
    def __call__(self, texts):
        return super().__call__(texts)["input_ids"]


class _HFCLIPWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    @property
    def logit_scale(self):
        return self.model.logit_scale

    def encode_image(self, images, normalize=True):
        features = self.model.get_image_features(pixel_values=images)
        return nn.functional.normalize(features, dim=-1) if normalize else features

    def encode_image_for_linear_probe(self, images):
        return self.model.get_image_features(pixel_values=images)

    def encode_text(self, inputs, normalize=True):
        if isinstance(inputs, Mapping):
            features = self.model.get_text_features(**inputs)
        else:
            features = self.model.get_text_features(input_ids=inputs)
        return nn.functional.normalize(features, dim=-1) if normalize else features


def _imagenet_transform(size: int = 224):
    transforms = _optional_import("torchvision.transforms", "torchvision")
    return transforms.Compose(
        [
            transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop((size, size)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )


def _clip_transform(size: int = 224):
    transforms = _optional_import("torchvision.transforms", "torchvision")
    return transforms.Compose(
        [
            transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.48145466, 0.4578275, 0.40821073),
                (0.26862954, 0.26130258, 0.27577711),
            ),
        ]
    )


def _load_keep(settings, device, _precision):
    transformers = _optional_import("transformers", "transformers")
    model_dir = Path(_checkpoint(settings, "keep")).expanduser().resolve()
    required = ("config.json", "modeling_keep.py", "pytorch_model.bin", "vocab.txt")
    missing = [name for name in required if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"KEEP directory {model_dir} is missing {missing}")
    model = transformers.AutoModel.from_pretrained(
        str(model_dir), trust_remote_code=True, local_files_only=True
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(model_dir), trust_remote_code=True, local_files_only=True
    )
    model.to(device).eval()
    return _NormalizedEncoder(model), _ProcessorTokenizer(tokenizer, 256), _imagenet_transform()


def _load_phenolip(settings, device, _precision):
    open_clip = _optional_import("open_clip", "Pivot OpenCLIP")
    supplied_path = Path(_checkpoint(settings, "phenolip")).expanduser().resolve()
    if supplied_path.is_dir():
        model_dir = supplied_path
        weights_path = model_dir / "open_clip_pytorch_model.bin"
    else:
        model_dir = supplied_path.parent
        weights_path = supplied_path
    config_path = Path(settings.get("config_path") or model_dir / "open_clip_config.json")
    text_model = settings.get("text_model_path")
    if not text_model:
        raise ValueError("phenolip requires text_model_path in --model-config")
    if not config_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(
            f"PhenoLIP config/weights not found: {config_path}, {weights_path}"
        )
    with config_path.open(encoding="utf-8") as handle:
        exported = json.load(handle)
    model_cfg = deepcopy(exported["model_cfg"])
    model_cfg["text_cfg"].update(
        hf_model_name=str(text_model),
        hf_tokenizer_name=str(text_model),
        hf_model_pretrained=False,
    )
    model = open_clip.CustomTextCLIP(**model_cfg)
    open_clip.load_checkpoint(model, str(weights_path), strict=True)
    model.to(device).eval()
    text_cfg = model_cfg["text_cfg"]
    tokenizer = open_clip.get_hf_tokenizer_wrapper(
        str(text_model), context_length=text_cfg["context_length"]
    )
    preprocess_cfg = exported["preprocess_cfg"]
    preprocess = open_clip.image_transform(
        image_size=model_cfg["vision_cfg"]["image_size"],
        is_train=False,
        mean=preprocess_cfg["mean"],
        std=preprocess_cfg["std"],
    )
    return _NormalizedEncoder(model), tokenizer, preprocess


def _load_conceptclip(settings, device, _precision):
    transformers = _optional_import("transformers", "transformers")
    model_id = str(settings.get("model_id", "JerrryNie/ConceptCLIP"))
    model = transformers.AutoModel.from_pretrained(model_id, trust_remote_code=True)
    processor = transformers.AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model.to(device).eval()
    return _RemoteClipEncoder(model), _InputIdsTokenizer(processor), _ProcessorImageTransform(processor)


def _load_plip(settings, device, _precision):
    transformers = _optional_import("transformers", "transformers")
    model_id = str(settings.get("model_id") or settings.get("checkpoint") or "vinid/plip")
    model = transformers.CLIPModel.from_pretrained(model_id)
    processor = transformers.CLIPProcessor.from_pretrained(model_id)
    model.to(device).eval()
    return _HFCLIPWrapper(model), _ProcessorTokenizer(processor, 77), _ProcessorImageTransform(processor)


def _load_phikon(settings, device, _precision):
    transformers = _optional_import("transformers", "transformers")
    model_id = str(settings.get("model_id") or _checkpoint(settings, "phikon"))
    processor_id = str(settings.get("processor_path") or model_id)
    processor = transformers.AutoImageProcessor.from_pretrained(processor_id)
    model = transformers.ViTModel.from_pretrained(model_id, add_pooling_layer=False)
    model.to(device).eval()

    def encode(inner_model, images):
        return inner_model(pixel_values=images).last_hidden_state[:, 0, :]

    return _ImageOnlyEncoder(model, encode), None, _ProcessorImageTransform(processor)


def _load_uni(settings, device, _precision):
    timm = _optional_import("timm", "timm")
    model = timm.create_model(
        "vit_large_patch16_224",
        img_size=224,
        patch_size=16,
        init_values=1e-5,
        num_classes=0,
        dynamic_img_size=True,
    )
    state = torch.load(_checkpoint(settings, "uni"), map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return _ImageOnlyEncoder(model), None, _imagenet_transform()


class _ConchTokenizer:
    def __init__(self, tokenize, tokenizer):
        self._tokenize = tokenize
        self._tokenizer = tokenizer

    def __call__(self, texts):
        return self._tokenize(texts=texts, tokenizer=self._tokenizer)


def _load_conch(settings, device, _precision):
    conch = _optional_import("conch.open_clip_custom", "CONCH")
    model, preprocess = conch.create_model_from_pretrained(
        str(settings.get("architecture", "conch_ViT-B-16")),
        _checkpoint(settings, "conch"),
        device=device,
    )
    model.eval()
    return model, _ConchTokenizer(conch.tokenize, conch.get_tokenizer()), preprocess


class _MuskEncoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    @property
    def logit_scale(self):
        return self.model.logit_scale

    def encode_image(self, images, normalize=True):
        return self.model(image=images, with_head=True, out_norm=normalize)[0]

    def encode_image_for_linear_probe(self, images):
        return self.model(image=images, with_head=True, out_norm=False)[0]

    def encode_text(self, token_ids, padding_mask):
        return self.model(
            text_description=token_ids,
            padding_mask=padding_mask,
            with_head=True,
            out_norm=True,
        )[1]


class _MuskTokenizer:
    def __init__(self, tokenizer, utils, max_length=100):
        self.tokenizer = tokenizer
        self.utils = utils
        self.max_length = max_length

    def __call__(self, texts, **_kwargs):
        ids, masks = [], []
        for text in texts:
            token_ids, mask = self.utils.xlm_tokenizer(
                text, self.tokenizer, max_len=self.max_length
            )
            ids.append(torch.as_tensor(token_ids).unsqueeze(0))
            masks.append(torch.as_tensor(mask).unsqueeze(0))
        return torch.cat(ids), torch.cat(masks)


def _load_musk(settings, device, precision):
    utils = _optional_import("musk.utils", "MUSK")
    _optional_import("musk.modeling", "MUSK")
    timm = _optional_import("timm", "timm")
    transformers = _optional_import("transformers", "transformers")
    tokenizer_path = settings.get("tokenizer_path")
    if not tokenizer_path:
        raise ValueError("musk requires tokenizer_path in --model-config")
    model = timm.create_model(str(settings.get("architecture", "musk_large_patch16_384")))
    source = str(settings.get("model_source") or settings.get("checkpoint") or "hf_hub:xiangjx/musk")
    utils.load_model_and_may_interpolate(source, model, "model|module", "")
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    model.to(device=device, dtype=dtype).eval()
    tokenizer = transformers.XLMRobertaTokenizer(str(tokenizer_path))
    transforms = _optional_import("torchvision.transforms", "torchvision")
    constants = _optional_import("timm.data.constants", "timm")
    preprocess = transforms.Compose(
        [
            transforms.Resize(384, interpolation=3, antialias=True),
            transforms.CenterCrop((384, 384)),
            transforms.ToTensor(),
            transforms.Normalize(constants.IMAGENET_INCEPTION_MEAN, constants.IMAGENET_INCEPTION_STD),
        ]
    )
    return _MuskEncoder(model), _MuskTokenizer(tokenizer, utils), preprocess


class _CTransPathEncoder(_ImageOnlyEncoder):
    def __init__(self, model):
        super().__init__(model)

    def encode_image(self, images, normalize=True):
        features = self.model.forward_features(images.float())
        if features.ndim == 4:
            features = features.mean(dim=(1, 2))
        elif features.ndim == 3:
            features = features.mean(dim=1)
        return nn.functional.normalize(features, dim=-1) if normalize else features


def _load_ctranspath(settings, device, _precision):
    try:
        ctran = importlib.import_module("path_model.ctran")
    except (ImportError, ModuleNotFoundError):
        ctran = _optional_import(
            "evaluation.path_model.ctran", "the bundled CTransPath adapter"
        )
    model = ctran.ctranspath()
    model.head = nn.Identity()
    loaded = torch.load(_checkpoint(settings, "ctranspath"), map_location="cpu")
    state = loaded.get("model", loaded)
    remapped = OrderedDict()
    for key, value in state.items():
        new_key = key
        for old_index, new_index in ((0, 1), (1, 2), (2, 3)):
            old = f"layers.{old_index}.downsample."
            if old in key:
                new_key = key.replace(old, f"layers.{new_index}.downsample.")
                break
        remapped[new_key] = value
    model.load_state_dict(remapped, strict=False)
    model.to(device).eval()
    return _CTransPathEncoder(model), None, _imagenet_transform()


def _load_cpath(settings, device, precision):
    repo = settings.get("repository_path")
    tokenizer_path = settings.get("tokenizer_path")
    if not repo or not tokenizer_path:
        raise ValueError("cpath_clip requires repository_path and tokenizer_path in --model-config")
    repo = str(Path(repo).resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)
    importlib.invalidate_caches()
    module = _optional_import(str(settings.get("module_name", "src.open_clip")), "CPath-CLIP")
    if settings.get("open_clip_config_path"):
        register_config = getattr(module, "add_model_config", None)
        if not callable(register_config):
            raise RuntimeError(
                "The configured CPath-CLIP module does not expose add_model_config"
            )
        register_config(str(settings["open_clip_config_path"]))
    transformers = _optional_import("transformers", "transformers")
    model, _, preprocess = module.create_model_and_transforms(
        str(settings.get("architecture", "ViT-L-14-336")),
        pretrained=_checkpoint(settings, "cpath_clip"),
        precision=precision,
        device=device,
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(tokenizer_path))
    model.eval()
    return model, _ProcessorTokenizer(tokenizer, int(settings.get("context_length", 512))), preprocess


def _load_mrplip(settings, device, _precision):
    repo = settings.get("repository_path")
    dino_path = settings.get("dino_checkpoint")
    text_path = settings.get("text_checkpoint")
    if not repo or not dino_path or not text_path:
        raise ValueError(
            "mrplip requires repository_path, dino_checkpoint, and text_checkpoint in --model-config"
        )
    repo = str(Path(repo).resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)
    build_model = _optional_import("models.clip.model", "MR-PLIP").build_model
    dino = torch.load(str(dino_path), map_location="cpu")
    quilt = torch.load(str(text_path), map_location="cpu")
    state = OrderedDict()
    generator = torch.Generator().manual_seed(int(settings.get("initialization_seed", 0)))
    state["visual.conv1.weight"] = dino["patch_embed.proj.weight"]
    state["visual.class_embedding"] = dino["cls_token"].view(384)
    state["visual.positional_embedding"] = dino["pos_embed"].squeeze(0)
    state["visual.ln_pre.weight"] = dino["norm.weight"]
    state["visual.ln_pre.bias"] = dino["norm.bias"]
    suffixes = (
        "ln_1.weight", "ln_1.bias", "ln_2.weight", "ln_2.bias",
        "attn.in_proj_weight", "attn.in_proj_bias", "attn.out_proj.weight",
        "attn.out_proj.bias", "mlp.c_fc.weight", "mlp.c_fc.bias",
        "mlp.c_proj.weight", "mlp.c_proj.bias",
    )
    for index in range(12):
        source = f"blocks.{index}."
        target = f"visual.transformer.resblocks.{index}."
        mapping = {
            "ln_1.weight": "norm1.weight", "ln_1.bias": "norm1.bias",
            "ln_2.weight": "norm2.weight", "ln_2.bias": "norm2.bias",
            "attn.in_proj_weight": "attn.qkv.weight", "attn.in_proj_bias": "attn.qkv.bias",
            "attn.out_proj.weight": "attn.proj.weight", "attn.out_proj.bias": "attn.proj.bias",
            "mlp.c_fc.weight": "mlp.fc1.weight", "mlp.c_fc.bias": "mlp.fc1.bias",
            "mlp.c_proj.weight": "mlp.fc2.weight", "mlp.c_proj.bias": "mlp.fc2.bias",
        }
        for destination, origin in mapping.items():
            state[target + destination] = dino[source + origin]
    state["visual.ln_post.weight"] = torch.ones(384)
    state["visual.ln_post.bias"] = torch.zeros(384)
    state["visual.proj"] = torch.randn(384, 384, generator=generator) * (384 ** -0.5)
    for index in range(12):
        source = f"resblocks.{index}."
        target = f"transformer.resblocks.{index}."
        for suffix in suffixes:
            state[target + suffix] = quilt[source + suffix]
    state["token_embedding.weight"] = torch.randn(49408, 512, generator=generator) * 0.02
    state["positional_embedding"] = torch.randn(77, 512, generator=generator) * 0.01
    state["ln_final.weight"] = torch.ones(512)
    state["ln_final.bias"] = torch.zeros(512)
    state["text_projection"] = torch.randn(512, 384, generator=generator) * (512 ** -0.5)
    state["logit_scale"] = torch.ones([]) * 2.6592
    model = build_model(state).to(device).eval()
    original_encode = model.encode_image

    def encode_image(images, normalize=True):
        features = original_encode(images)
        if features.ndim == 3:
            features = features[:, 0, :]
        return nn.functional.normalize(features, dim=-1) if normalize else features

    model.encode_image = encode_image
    open_clip = _optional_import("open_clip", "Pivot OpenCLIP")
    return model, open_clip.get_tokenizer("ViT-B-16"), _clip_transform()


_SPECIAL_LOADERS = {
    "conceptclip": _load_conceptclip,
    "cpath_clip": _load_cpath,
    "ctranspath": _load_ctranspath,
    "keep": _load_keep,
    "mrplip": _load_mrplip,
    "musk": _load_musk,
    "phenolip": _load_phenolip,
    "phikon": _load_phikon,
    "plip": _load_plip,
    "conch": _load_conch,
    "uni": _load_uni,
}


def get_model(
    model_name: str,
    checkpoint: str | None = None,
    model_config: str | os.PathLike[str] | None = None,
    *,
    device: str | torch.device = "cuda",
    precision: str = "fp32",
):
    """Build a configured model and return ``(model, tokenizer, preprocess)``."""
    if precision not in {"fp32", "fp16", "bf16"}:
        raise ValueError("precision must be fp32, fp16, or bf16")
    settings = load_model_config(model_config, model_name) if model_config else {}
    if checkpoint:
        settings["checkpoint"] = _expand_string(checkpoint)
    if model_name.startswith("custom-tag:"):
        architecture = model_name.removeprefix("custom-tag:")
        _OPEN_CLIP_MODELS[model_name] = (architecture, "", True)
        try:
            return _load_open_clip(model_name, settings, device, precision)
        finally:
            del _OPEN_CLIP_MODELS[model_name]
    if model_name in _OPEN_CLIP_MODELS:
        return _load_open_clip(model_name, settings, device, precision)
    if model_name in _SPECIAL_LOADERS:
        return _SPECIAL_LOADERS[model_name](settings, device, precision)
    available = ", ".join(list_model_names())
    raise KeyError(f"Unknown model handler {model_name!r}. Available handlers: {available}")
