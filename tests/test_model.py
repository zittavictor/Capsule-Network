import pytest
import torch

from capsnet.model import (
    CapsNet, DigitCapsules, load_model, margin_loss, reconstruction_loss, save_model, squash, top_two,
)


def small_capsnet():
    return CapsNet(conv_channels=16, capsule_types=2)


def test_squash_keeps_direction_and_limits_length():
    v = torch.tensor([[3.0, 4.0], [0.0, 0.1]])
    out = squash(v)
    assert torch.allclose(out[0], torch.tensor([0.6, 0.8]) * 25 / 26, atol=1e-5)
    assert (out.norm(dim=-1) < 1).all()


def test_squash_gradient_is_finite_at_zero():
    v = torch.zeros(2, 4, requires_grad=True)
    squash(v).sum().backward()
    assert torch.isfinite(v.grad).all()


def test_routing_favours_the_class_the_inputs_agree_on():
    layer = DigitCapsules(num_inputs=4, in_dim=2, num_classes=2, out_dim=2)
    with torch.no_grad():
        layer.weight[:, 0] = torch.eye(2)  # every input votes the same way for class 0
        layer.weight[:, 1] = torch.eye(2) * torch.tensor([1.0, -1, 1, -1]).view(4, 1, 1)
    u = torch.tensor([[[1.0, 0.0]] * 4])
    routed = layer(u).norm(dim=-1)[0]
    layer.routing_iterations = 1
    assert routed[0] > routed[1]
    assert routed[0] > layer(u).norm(dim=-1)[0, 0]


def test_routing_needs_an_iteration():
    with pytest.raises(ValueError):
        DigitCapsules(4, 2, 2, 2, routing_iterations=0)


def test_margin_loss_accepts_two_digits():
    target = torch.zeros(1, 10)
    target[0, [3, 7]] = 1
    assert margin_loss(target * 0.95, target).item() == 0
    assert margin_loss(torch.zeros(1, 10), target).item() == pytest.approx(2 * 0.81)


def test_each_digit_is_rebuilt_from_its_own_capsule():
    model = small_capsnet().eval()
    capsules = model(torch.rand(2, 1, 36, 36))
    assert capsules.shape == (2, 10, 16)
    images = model.reconstruct(capsules, torch.tensor([[3, 7], [1, 2]]))
    assert images.shape == (2, 2, 36, 36)
    changed = capsules.clone()
    changed[0, 7] += 1
    again = model.reconstruct(changed, torch.tensor([[3, 7], [1, 2]]))
    assert torch.equal(images[0, 0], again[0, 0])
    assert not torch.equal(images[0, 1], again[0, 1])


def test_model_can_learn_a_small_batch():
    torch.manual_seed(0)
    model = small_capsnet()
    images, sources = torch.rand(5, 1, 36, 36), torch.rand(5, 2, 36, 36)
    labels = torch.arange(10).view(5, 2)
    target = torch.zeros(5, 10).scatter_(1, labels, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(80):
        optimizer.zero_grad()
        capsules = model(images)
        loss = margin_loss(capsules.norm(dim=-1), target)
        loss = loss + 0.0005 * reconstruction_loss(model.reconstruct(capsules, labels), sources)
        loss.backward()
        optimizer.step()
    assert torch.equal(top_two(model(images)).sort(dim=1).values, labels)


def test_save_and_load(tmp_path):
    model = small_capsnet().eval()
    save_model(tmp_path / "m.pt", model)
    x = torch.rand(2, 1, 36, 36)
    assert torch.equal(model(x), load_model(tmp_path / "m.pt")(x))
