"""Save MultiMNIST pairs as PNG files with a labels.csv.

python make_dataset.py
"""

import argparse
import csv
from pathlib import Path

import torch
from PIL import Image

from capsnet.data import fixed_pairs


def save_png(image, path):
    pixels = (image * 255).round().to(torch.uint8).numpy()
    Image.fromarray(pixels).save(path)


def write_split(folder, count, train, seed):
    combined, sources, labels = fixed_pairs(count, train=train, seed=seed)
    for name in ("combined", "digit1", "digit2"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    with open(folder / "labels.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["file", "label1", "label2"])
        for i in range(count):
            a, b = labels[i].tolist()
            file = f"{i:04d}_{a}_{b}.png"
            save_png(combined[i, 0], folder / "combined" / file)
            save_png(sources[i, 0], folder / "digit1" / file)
            save_png(sources[i, 1], folder / "digit2" / file)
            writer.writerow([file, a, b])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", type=int, default=2000)
    parser.add_argument("--test", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("data/multimnist"))
    args = parser.parse_args()
    write_split(args.output / "train", args.train, True, args.seed)
    write_split(args.output / "test", args.test, False, args.seed)
    print(f"saved {args.train} training pairs and {args.test} test pairs in {args.output}")


if __name__ == "__main__":
    main()
