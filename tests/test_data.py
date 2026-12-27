import csv
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from capsnet.data import MultiMNIST, fixed_pairs

SAVED = Path(__file__).parents[1] / "data" / "multimnist"


@pytest.fixture(scope="module")
def dataset():
    return MultiMNIST(train=False)


def test_items_are_two_different_overlapping_digits(dataset):
    assert len(dataset) == 100_000
    for i in range(0, 1000, 10):
        combined, target, (s1, s2), (a, b) = dataset[i]
        assert combined.shape == s1.shape == s2.shape == (1, 36, 36)
        assert a != b
        assert target.nonzero().flatten().tolist() == sorted([a, b])
        assert torch.equal(combined, (s1 + s2).clamp(0, 1))


def test_fixed_pairs_repeat():
    first, second = fixed_pairs(5), fixed_pairs(5)
    assert all(torch.equal(a, b) for a, b in zip(first, second))


@pytest.mark.parametrize("split", ["train", "test"])
def test_saved_files_match_their_labels(split):
    with open(SAVED / split / "labels.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for name in ("combined", "digit1", "digit2"):
        assert {p.name for p in (SAVED / split / name).glob("*.png")} == {r["file"] for r in rows}
    for row in rows[:50]:
        assert row["label1"] != row["label2"]
        parts = [
            np.asarray(Image.open(SAVED / split / name / row["file"]), dtype=int)
            for name in ("combined", "digit1", "digit2")
        ]
        assert np.array_equal(parts[0], np.minimum(parts[1] + parts[2], 255))
