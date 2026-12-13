import json
import os

from training.params import parse_args
from training.data import resolve_csv_image_path

EXPECTED = {
    "CRC-100K", "SICAP", "WSSS4LUAD", "BACH", "CRC-MSI",
    "LC25000", "PanNuke", "RenalCell", "SkinCancer",
}


def test_patch_config_contains_nine_tasks():
    with open("evaluation/configs/patch_tasks.example.json", encoding="utf-8") as handle:
        tasks = json.load(handle)["tasks"]
    assert set(tasks) == EXPECTED
    assert all(item["prompt_file"].endswith(".json") for item in tasks.values())


def test_wsi_configs_have_no_personal_column_names():
    with open("evaluation/configs/wsi_encode.example.json", encoding="utf-8") as handle:
        encode_tasks = json.load(handle)["tasks"]
    with open("evaluation/configs/wsi_tasks.example.json", encoding="utf-8") as handle:
        eval_tasks = json.load(handle)["tasks"]
    assert set(encode_tasks) == set(eval_tasks) == {"COAD", "RCC", "BRCA"}


def test_csv_prefix_is_the_documented_training_option():
    args = parse_args(["--csv-prefix", "/datasets/images/", "--model", "ViT-B-32"])
    assert args.csv_suffix == "/datasets/images/"
    assert resolve_csv_image_path("/datasets/images", "class/image.png") == os.path.join(
        "/datasets/images", "class/image.png"
    )
