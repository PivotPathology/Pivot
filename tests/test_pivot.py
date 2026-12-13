import json

import torch

from open_clip.factory import adapt_kep_state_dict, get_model_config
from open_clip.loss_lxc_ltc_lvc import PivotLoss
from open_clip.model import KEPAdapter
from training.data import CsvDatasetConText, load_concept_ids


def test_pivot_loss_uses_b_times_k_occurrences_and_backpropagates():
    torch.manual_seed(0)
    batch, concepts_per_image, width = 3, 2, 5
    image = torch.nn.functional.normalize(torch.randn(batch, width), dim=-1).requires_grad_()
    text = torch.nn.functional.normalize(torch.randn(batch, width), dim=-1).requires_grad_()
    ontology = torch.nn.functional.normalize(
        torch.randn(batch * concepts_per_image, width), dim=-1
    ).requires_grad_()
    ids = torch.tensor([[1, 2], [2, 3], [4, 5]])
    losses = PivotLoss()(
        image, text, torch.tensor(2.0), output_dict=True,
        pos_text_features=ontology,
        concept_text_ids=ids.reshape(-1),
        concept_ids=ids,
    )
    assert set(losses) == {"clip_loss", "ioc_loss", "voc_loss"}
    assert all(torch.isfinite(value) for value in losses.values())
    sum(losses.values()).backward()
    assert image.grad is not None and ontology.grad is not None


def test_voc_excludes_self_and_inactive_rows():
    targets, active = PivotLoss.visual_targets(torch.tensor([[1, 2], [2, 3], [8, 9]]))
    assert active.tolist() == [True, True, False]
    assert torch.diagonal(targets).sum() == 0
    assert targets[0, 1] == 1 and targets[1, 0] == 1


def test_kep_configs_and_key_adapter():
    assert get_model_config("ViT-B-32-KEP")["kep_adapter"] is True
    assert get_model_config("ViT-B-16-KEP")["kep_adapter"] is True
    tensor = torch.ones(1)
    adapted = adapt_kep_state_dict({
        "text.bert_model.encoder.weight": tensor,
        "text.mlp_embed.0.weight": tensor,
        "visual_head.0.weight": tensor,
        "knowledge.bert_model.encoder.weight": tensor,
        "text.bert_model.embeddings.token_type_ids": tensor,
    })
    assert set(adapted) == {
        "text.transformer.encoder.weight",
        "text.proj.0.weight",
        "visual_head.0.weight",
    }


def test_kep_adapter_small_forward_shape():
    model = KEPAdapter(
        embed_dim=8,
        vision_cfg={
            "image_size": 8, "patch_size": 4, "width": 8,
            "layers": 1, "head_width": 8,
        },
        text_cfg={
            "context_length": 4, "vocab_size": 16,
            "width": 8, "heads": 1, "layers": 1,
        },
        output_dict=True,
    )
    output = model(
        torch.randn(2, 3, 8, 8),
        torch.randint(0, 16, (2, 4)),
        torch.randint(0, 16, (6, 4)),
    )
    assert output["image_features"].shape == (2, 8)
    assert output["pos_text_features"].shape == (6, 8)


def test_context_dataset_returns_every_retrieved_concept(tmp_path):
    import h5py
    import pandas as pd
    from PIL import Image

    image_path = tmp_path / "sample.png"
    Image.new("RGB", (4, 4)).save(image_path)
    csv_path = tmp_path / "data.csv"
    pd.DataFrame({"image": [str(image_path)], "caption": ["caption"]}).to_csv(
        csv_path, index=False
    )

    def tokenizer(texts):
        return torch.ones((len(texts), 4), dtype=torch.long)

    dataset = CsvDatasetConText(
        csv_path, lambda image: torch.zeros(3, 4, 4), "image", "caption",
        sep=",", tokenizer=tokenizer,
        data_concept_pos_ids=torch.tensor([[1, 2, 3]]).numpy(),
        concepts_dict={"1": ["one"], "2": ["two"], "3": ["three"]},
    )
    _, _, concept_texts, concept_ids = dataset[0]
    assert concept_texts.shape == (3, 4)
    assert concept_ids.tolist() == [1, 2, 3]

    h5_path = tmp_path / "ids.h5"
    with h5py.File(h5_path, "w") as handle:
        handle.create_dataset("class_top_k_ids", data=[[3, 2, 1]])
    assert load_concept_ids(h5_path).tolist() == [[3, 2, 1]]


def test_selected_ontology_entries_have_two_narrations():
    with open("disease_id_desc.json", encoding="utf-8") as handle:
        ontology = json.load(handle)
    assert len(ontology["928"]) == 2
    assert len(ontology["934"]) == 2
