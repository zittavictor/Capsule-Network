"""The GitHub Pages version must read images the same way as the Python app."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import PIL
import pytest
import torch
from PIL import Image, ImageDraw

from app import model, prepare_drawing, to_data_url
from build_site import build
from capsnet.model import top_two

ROOT = Path(__file__).parents[1]
SITE = ROOT / "docs"
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")

SCRIPT = """
const fs = require("fs");
const [site, input] = process.argv.slice(1);
require(`${site}/static/capsnet.js`);
const { SIZE, loadModel, readDigits, prepareDrawing } = globalThis.CapsNet;
const file = (path) => { const b = fs.readFileSync(path); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); };
const { count, drawings } = JSON.parse(fs.readFileSync(input));
const model = loadModel(JSON.parse(fs.readFileSync(`${site}/model/model.json`)), file(`${site}/model/weights.bin`));
const images = new Uint8Array(file(`${site}/samples/images.bin`));
const results = [];
for (let i = 0; i < count; i++) {
  const pixels = Float32Array.from(images.subarray(i * SIZE * SIZE, (i + 1) * SIZE * SIZE), (p) => p / 255);
  const { scores, digits, rebuilt } = readDigits(model, pixels);
  results.push({ scores, digits, rebuilt: rebuilt.map((r) => [...r]) });
}
const prepared = drawings.map(({ pixels, width, height }) => [...prepareDrawing(Uint8Array.from(pixels), width, height)]);
console.log(JSON.stringify({ results, prepared }));
"""


def run_in_node(tmp_path, count=0, drawings=()):
    payload = [
        {"pixels": d.flatten().tolist(), "width": d.shape[1], "height": d.shape[0]} for d in drawings
    ]
    (tmp_path / "input.json").write_text(json.dumps({"count": count, "drawings": payload}))
    done = subprocess.run(
        ["node", "-e", SCRIPT, str(SITE), str(tmp_path / "input.json")],
        capture_output=True, text=True, check=True,
    )
    return json.loads(done.stdout)


def test_site_is_up_to_date(tmp_path):
    build(tmp_path)
    built = {p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file()}
    assert built == {p.relative_to(SITE) for p in SITE.rglob("*") if p.is_file()}
    for name in built:
        ours, theirs = (tmp_path / name).read_bytes(), (SITE / name).read_bytes()
        if name.suffix != ".bin":  # Git may change line endings on Windows
            ours, theirs = ours.replace(b"\r\n", b"\n"), theirs.replace(b"\r\n", b"\n")
        assert ours == theirs, f"{name} is out of date. Run python build_site.py"


@needs_node
def test_browser_network_matches_pytorch(tmp_path, count=50):
    results = run_in_node(tmp_path, count=count)["results"]
    pixels = np.fromfile(SITE / "samples" / "images.bin", dtype=np.uint8)
    images = torch.from_numpy(pixels.reshape(-1, 1, 36, 36)[:count] / np.float32(255))
    with torch.no_grad():
        capsules = model(images)
        digits = top_two(capsules)
        rebuilt = model.reconstruct(capsules, digits).flatten(2)
    assert [r["digits"] for r in results] == digits.tolist()
    assert np.allclose([r["scores"] for r in results], capsules.norm(dim=-1), atol=0.005)
    assert np.allclose([r["rebuilt"] for r in results], rebuilt, atol=0.02)


@needs_node
def test_browser_prepares_drawings_like_pillow(tmp_path):
    rng = np.random.default_rng(0)
    drawings = []
    for _ in range(40):
        image = Image.new("L", (140, 140))
        points = [tuple(p) for p in rng.integers(5, 135, (4, 2)).tolist()]
        ImageDraw.Draw(image).line(points, fill=int(rng.integers(120, 256)), width=int(rng.integers(4, 16)))
        drawings.append(np.asarray(image))
    # Older Pillow resizes tall drawings in another order, so a few pixels differ slightly.
    atol = 1e-6 if int(PIL.__version__.split(".")[0]) >= 13 else 0.1
    prepared = run_in_node(tmp_path, drawings=drawings)["prepared"]
    for drawing, digit in zip(drawings, prepared):
        assert np.allclose(np.reshape(digit, (28, 28)), prepare_drawing(to_data_url(drawing / 255)), atol=atol)
