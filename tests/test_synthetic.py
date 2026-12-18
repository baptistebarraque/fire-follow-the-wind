"""Unit tests for the synthetic wildfire dataset."""

import torch

from src.synthetic import SyntheticFireDataset


def test_synthetic_dataset_contract_shapes() -> None:
    ds = SyntheticFireDataset(num_samples=4, grid_size=64, use_extinction=True, seed=0)
    assert len(ds) == 4
    sample = ds[0]

    assert sample["x"].shape == (6, 64, 64)
    assert sample["target"].shape == (64, 64)
    assert sample["mask"].shape == (64, 64)
    assert sample["R_star"].shape == (1, 64, 64)
    assert sample["w_star"].shape == (2, 64, 64)
    assert sample["e_star"].shape == (1, 64, 64)

    assert sample["mask"].dtype == torch.bool
    assert torch.all(sample["mask"])
    assert torch.all(sample["R_star"] >= 0.0)
    assert torch.all(sample["e_star"] >= 0.0) and torch.all(sample["e_star"] <= 1.0)


def test_synthetic_without_extinction() -> None:
    ds = SyntheticFireDataset(num_samples=2, grid_size=32, use_extinction=False, seed=1)
    assert torch.all(ds[0]["e_star"] == 0.0)
