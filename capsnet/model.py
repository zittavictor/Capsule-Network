"""CapsNet with dynamic routing (Sabour, Frosst & Hinton, 2017).

Shapes use B = batch, N = input capsules, C = classes, D = capsule size.
"""

import torch
import torch.nn.functional as F
from torch import nn

IMAGE_SIZE = 36
NUM_CLASSES = 10


def squash(s, dim=-1, eps=1e-8):
    """Shrink a vector's length into [0, 1) while keeping its direction."""
    sq_norm = (s * s).sum(dim=dim, keepdim=True)
    return (sq_norm / (1.0 + sq_norm)) * s / torch.sqrt(sq_norm + eps)


class PrimaryCapsules(nn.Module):
    """A convolution whose output channels are regrouped into small vectors."""

    def __init__(self, in_channels, capsule_types, capsule_dim):
        super().__init__()
        self.capsule_dim = capsule_dim
        self.conv = nn.Conv2d(in_channels, capsule_types * capsule_dim, kernel_size=9, stride=2)

    def forward(self, x):
        x = self.conv(x)  # (B, types * D, H, W)
        b, _, h, w = x.shape
        x = x.view(b, -1, self.capsule_dim, h, w)
        x = x.permute(0, 1, 3, 4, 2).reshape(b, -1, self.capsule_dim)
        return squash(x)  # (B, N, D)


class DigitCapsules(nn.Module):
    """One capsule per digit, connected to the primary capsules by routing."""

    def __init__(self, num_inputs, in_dim, num_classes, out_dim, routing_iterations=3):
        super().__init__()
        if routing_iterations < 1:
            raise ValueError("routing_iterations must be at least 1")
        self.routing_iterations = routing_iterations
        # A separate transformation matrix for every (input capsule, class) pair.
        self.weight = nn.Parameter(0.01 * torch.randn(num_inputs, num_classes, in_dim, out_dim))

    def forward(self, u):
        # Each input capsule predicts the output of every digit capsule.
        u_hat = torch.einsum("bni,ncij->bncj", u, self.weight)  # (B, N, C, D)
        # The agreement steps only choose the couplings, so gradients flow
        # through the last iteration alone. This saves memory.
        u_hat_detached = u_hat.detach()
        logits = u_hat.new_zeros(u_hat.shape[:3])  # (B, N, C)
        for step in range(self.routing_iterations):
            coupling = logits.softmax(dim=2)  # each input shares itself across digits
            last = step == self.routing_iterations - 1
            votes = u_hat if last else u_hat_detached
            v = squash(torch.einsum("bnc,bncj->bcj", coupling, votes))  # (B, C, D)
            if not last:
                logits = logits + torch.einsum("bncj,bcj->bnc", votes, v)
        return v


class CapsNet(nn.Module):
    def __init__(self, conv_channels=128, capsule_types=16, primary_dim=8, digit_dim=16,
                 routing_iterations=3):
        super().__init__()
        self.config = {
            "conv_channels": conv_channels, "capsule_types": capsule_types,
            "primary_dim": primary_dim, "digit_dim": digit_dim,
            "routing_iterations": routing_iterations,
        }
        self.conv = nn.Conv2d(1, conv_channels, kernel_size=9)
        self.primary = PrimaryCapsules(conv_channels, capsule_types, primary_dim)
        side = (IMAGE_SIZE - 8 - 9) // 2 + 1
        self.digits = DigitCapsules(
            capsule_types * side * side, primary_dim, NUM_CLASSES, digit_dim, routing_iterations
        )
        self.decoder = nn.Sequential(
            nn.Linear(NUM_CLASSES * digit_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, IMAGE_SIZE * IMAGE_SIZE),
            nn.Sigmoid(),
        )

    def forward(self, x):
        """Return the ten digit capsules, shape (B, 10, D). Length means presence."""
        primary = self.primary(F.relu(self.conv(x)))
        # Under mixed precision only the convolutions use bf16. Routing compares
        # small differences between vectors, so it stays in full precision.
        with torch.autocast(x.device.type, enabled=False):
            return self.digits(primary.float())

    def reconstruct(self, capsules, labels):
        """Draw each digit in labels, shape (B, K), from its own capsule alone."""
        with torch.autocast(capsules.device.type, enabled=False):
            mask = F.one_hot(labels, NUM_CLASSES).to(capsules.dtype)  # (B, K, C)
            masked = capsules.unsqueeze(1) * mask.unsqueeze(-1)  # (B, K, C, D)
            images = self.decoder(masked.flatten(2))
            return images.view(*labels.shape, IMAGE_SIZE, IMAGE_SIZE)


def margin_loss(lengths, target, m_pos=0.9, m_neg=0.1, down_weight=0.5):
    """Push capsules of present digits above m_pos and the others below m_neg."""
    present = target * F.relu(m_pos - lengths).square()
    absent = down_weight * (1 - target) * F.relu(lengths - m_neg).square()
    return (present + absent).sum(dim=1).mean()


def reconstruction_loss(images, sources):
    """Sum of squared errors per digit image, averaged over the batch."""
    return (images - sources).square().sum(dim=(1, 2, 3)).mean()


def top_two(capsules):
    """Return the two longest capsules' digits, longest first."""
    return capsules.norm(dim=-1).topk(2, dim=1).indices


def save_model(path, model):
    torch.save({"config": model.config, "state_dict": model.state_dict()}, path)


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = CapsNet(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()
