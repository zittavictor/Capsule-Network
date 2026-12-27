"""Train the capsule network on MultiMNIST.

python train.py
"""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, RandomSampler

from capsnet.data import MultiMNIST
from capsnet.model import CapsNet, margin_loss, reconstruction_loss, save_model, top_two


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--pairs-per-epoch", type=int, default=60_000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-decay", type=float, default=0.8, help="multiplier after each epoch")
    p.add_argument("--conv-channels", type=int, default=128, help="the paper uses 256")
    p.add_argument("--capsule-types", type=int, default=16, help="the paper uses 32")
    p.add_argument("--recon-weight", type=float, default=0.0005)
    p.add_argument("--bf16", action="store_true", help="bf16 convolutions, faster on recent CPUs")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, default=Path("models/multimnist.pt"))
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = pick_device()
    dataset = MultiMNIST(train=True)
    # The dataset is much longer than one epoch, so each epoch draws new pairs.
    sampler = RandomSampler(dataset, num_samples=args.pairs_per_epoch)
    loader = DataLoader(dataset, args.batch_size, sampler=sampler, num_workers=args.workers)

    model = CapsNet(args.conv_channels, args.capsule_types).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    print(f"training on {device}: {parameters:,} parameters", flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.ExponentialLR(optimizer, args.lr_decay)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        start = time.perf_counter()
        loss_sum = both_right = seen = 0
        for step, (images, target, (s1, s2), (label1, label2)) in enumerate(loader, 1):
            images, target = images.to(device), target.to(device)
            sources = torch.cat([s1, s2], dim=1).to(device)
            labels = torch.stack([label1, label2], dim=1).to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, torch.bfloat16, enabled=args.bf16):
                capsules = model(images)
            loss = margin_loss(capsules.norm(dim=-1), target)
            rebuilt = model.reconstruct(capsules, labels)
            loss = loss + args.recon_weight * reconstruction_loss(rebuilt, sources)
            loss.backward()
            optimizer.step()

            seen += len(images)
            loss_sum += loss.item() * len(images)
            found = target.gather(1, top_two(capsules.detach()))
            both_right += (found.sum(dim=1) == 2).sum().item()
            if step % 100 == 0:
                rate = seen / (time.perf_counter() - start)
                print(f"  epoch {epoch} step {step}/{len(loader)} loss {loss_sum / seen:.4f} "
                      f"both digits right {both_right / seen:.1%} ({rate:.0f} pairs/s)", flush=True)
        schedule.step()
        history.append({"epoch": epoch, "loss": loss_sum / seen, "train_both_right": both_right / seen})
        print(f"epoch {epoch}: loss {loss_sum / seen:.4f}, both digits right {both_right / seen:.2%}, "
              f"{time.perf_counter() - start:.0f}s", flush=True)
        save_model(args.output, model)

    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    args.output.with_suffix(".json").write_text(
        json.dumps({"parameters": parameters, "settings": settings, "history": history}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
