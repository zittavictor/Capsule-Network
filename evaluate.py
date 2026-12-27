"""Measure the trained model on 10,000 unseen pairs and draw the README figures.

python evaluate.py
"""

import argparse
import json
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from capsnet.data import fixed_pairs
from capsnet.model import load_model, top_two

INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e7e7e7", "#257de0"
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "savefig.dpi": 160,
})


@torch.no_grad()
def run_model(model, images, batch_size=250):
    return torch.cat([model(batch) for batch in images.split(batch_size)])


def training_figure(path, history):
    epochs = [h["epoch"] for h in history]
    values = [100 * h["train_both_right"] for h in history]
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    ax.plot(epochs, values, color=BLUE, linewidth=2, marker="o", markersize=6, clip_on=False)
    ax.annotate(f"{values[-1]:.1f}%", (epochs[-1], values[-1]), xytext=(0, 9),
                textcoords="offset points", ha="center")
    ax.set_title("Training pairs with both digits right", loc="left", fontweight="bold")
    ax.set(xlabel="Epoch", ylabel="Pairs (%)", ylim=(0, 100), xticks=epochs)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    fig.savefig(path)
    plt.close(fig)


@torch.no_grad()
def examples_figure(path, model, combined, sources, labels, title):
    """One column per pair: the input, then each true digit above its rebuilt version."""
    rebuilt = model.reconstruct(model(combined), labels)
    rows = [("Input", combined[:, 0]), ("Digit 1", sources[:, 0]), ("Rebuilt", rebuilt[:, 0]),
            ("Digit 2", sources[:, 1]), ("Rebuilt", rebuilt[:, 1])]
    fig, axes = plt.subplots(5, len(combined), figsize=(len(combined) + 0.8, 5.7), layout="constrained")
    for r, (name, images) in enumerate(rows):
        for c, image in enumerate(images):
            ax = axes[r, c]
            ax.imshow(image, cmap="gray", vmin=0, vmax=1)
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
            if r == 0:
                ax.set_title(f"{labels[c, 0]} and {labels[c, 1]}", fontsize=10, color=MUTED)
        axes[r, 0].set_ylabel(name, rotation=0, ha="right", va="center")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=Path("models/multimnist.pt"))
    parser.add_argument("--pairs", type=int, default=10_000)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()

    model = load_model(args.model)
    training = json.loads(args.model.with_suffix(".json").read_text())
    combined, sources, labels = fixed_pairs(args.pairs)
    predicted = top_two(run_model(model, combined))
    hits = (labels.unsqueeze(2) == predicted.unsqueeze(1)).any(dim=2)  # (pairs, 2)

    report = {
        "test_pairs": args.pairs,
        "both_digits_right": hits.all(dim=1).float().mean().item(),
        "single_digit_accuracy": hits.float().mean().item(),
        "accuracy_by_digit": {d: hits[labels == d].float().mean().item() for d in range(10)},
        "parameters": training["parameters"],
        "training_pairs": training["settings"]["pairs_per_epoch"] * training["settings"]["epochs"],
    }
    print(json.dumps(report, indent=2))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "test.json").write_text(json.dumps(report, indent=2) + "\n")

    training_figure(args.output / "training.png", training["history"])
    examples_figure(args.output / "examples.png", model, combined[:8], sources[:8], labels[:8],
                    "Eight test pairs, taken apart by the network")


if __name__ == "__main__":
    main()
