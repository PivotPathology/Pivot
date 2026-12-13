import numpy as np

from prepare_top_k_concepts.calculate_similarities_single_encoder import (
    CsvImageDataset,
    reduce_narrations,
)
from prepare_top_k_concepts.p4_synthesizer import (
    aggregate_similarities,
    beta_uniform_quantile_transform,
    empirical_midrank,
)
from prepare_top_k_concepts.p5_topk_picker import pick_top_k


def test_empirical_midrank_is_tie_aware():
    result = empirical_midrank(np.array([0.2, 0.2, 0.9]))
    np.testing.assert_allclose(result, [1 / 3, 1 / 3, 5 / 6])


def test_invalid_beta_fit_falls_back_without_nan():
    transformed = beta_uniform_quantile_transform(np.ones(4) * 0.5)
    np.testing.assert_allclose(transformed, np.ones(4) * 0.5)


def test_aggregation_preserves_sample_and_ontology_axes():
    first = np.array([[0.1, 0.7], [0.5, 0.3], [0.9, 0.2]])
    result = aggregate_similarities([first, first])
    assert result.shape == first.shape
    np.testing.assert_allclose(result, aggregate_similarities([first]) * 2)


def test_pick_top_three_returns_expected_shape():
    matrix = np.array([[0.1, 0.8, 0.4, 0.9]])
    ids, probabilities = pick_top_k(matrix, 3)
    assert ids.tolist() == [[3, 1, 2]]
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_narration_reduction_preserves_negative_cosines():
    import torch

    similarities = torch.tensor([[-0.8, -0.2, -0.6]])
    ids = torch.tensor([0, 0, 1])
    reduced = reduce_narrations(similarities, ids, 2)
    torch.testing.assert_close(reduced, torch.tensor([[-0.2, -0.6]]))


def test_csv_shards_are_contiguous_and_cover_all_rows(tmp_path):
    import pandas as pd

    csv_path = tmp_path / "images.csv"
    pd.DataFrame({"filepath": [f"{index}.png" for index in range(5)]}).to_csv(
        csv_path, index=False
    )
    first = CsvImageDataset(csv_path, "filepath", None, shard_rank=0, num_shards=2)
    second = CsvImageDataset(csv_path, "filepath", None, shard_rank=1, num_shards=2)
    assert first.paths + second.paths == [f"{index}.png" for index in range(5)]
