"""MultiMNIST: two different handwritten digits laid on top of each other."""

import random

import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms


class MultiMNIST(Dataset):
    """Makes overlapping pairs on the fly.

    Each item is (combined image, multi-hot target, (digit 1, digit 2), (label 1, label 2)).
    Images are 1 x 36 x 36 with values from 0 to 1.
    """

    def __init__(self, root="./data", train=True, pairs_per_digit=10):
        self.mnist = datasets.MNIST(
            root, train=train, download=True, transform=transforms.ToTensor()
        )
        self.pairs_per_digit = pairs_per_digit
        self.indices_by_class = {
            c: torch.where(self.mnist.targets == c)[0].tolist() for c in range(10)
        }

    def __len__(self):
        return len(self.mnist) * self.pairs_per_digit

    def _shift_to_36x36(self, img):
        canvas = torch.zeros((1, 36, 36), dtype=img.dtype)
        dx = random.randint(0, 8)  # 0 to 8 offset equals +/- 4 px shift from center
        dy = random.randint(0, 8)
        canvas[:, dy : dy + 28, dx : dx + 28] = img
        return canvas

    def __getitem__(self, idx):
        base_idx = idx // self.pairs_per_digit
        img1, label1 = self.mnist[base_idx]

        # Pick a random digit from a different class
        other_class = random.choice([c for c in range(10) if c != int(label1)])
        img2, label2 = self.mnist[random.choice(self.indices_by_class[other_class])]

        # Shift both independently and overlay
        s1 = self._shift_to_36x36(img1)
        s2 = self._shift_to_36x36(img2)
        combined = torch.clamp(s1 + s2, 0.0, 1.0)

        # Multi-hot target vector of length 10
        target = torch.zeros(10, dtype=torch.float32)
        target[label1] = 1.0
        target[label2] = 1.0

        # The labels say which digit each source image shows. The decoder needs that.
        return combined, target, (s1, s2), (label1, label2)


def fixed_pairs(count, root="./data", train=False, seed=0):
    """Return the same pairs every time, as stacked tensors.

    Gives (combined, sources, labels) with shapes (n, 1, 36, 36),
    (n, 2, 36, 36) and (n, 2).
    """
    dataset = MultiMNIST(root, train=train, pairs_per_digit=1)
    if count > len(dataset):
        raise ValueError(f"at most {len(dataset)} pairs are available")
    state = random.getstate()
    random.seed(seed)
    try:
        items = [dataset[i] for i in random.sample(range(len(dataset)), count)]
    finally:
        random.setstate(state)
    return (
        torch.stack([item[0] for item in items]),
        torch.stack([torch.cat(item[2]) for item in items]),
        torch.tensor([item[3] for item in items]),
    )
