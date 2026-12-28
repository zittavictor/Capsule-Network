"""Build the GitHub Pages version of the web app in docs/.

GitHub Pages cannot run Python, so the page gets the trained weights and runs
the network in the visitor's browser with static/capsnet.js. Run this again
after training a new model or changing templates/ or static/.
"""

import csv
import json
import shutil
from pathlib import Path

import numpy as np
from flask import render_template
from PIL import Image

from app import SAMPLES, app, model

ROOT = Path(__file__).parent


def build(site):
    for folder in ("static", "model", "samples"):
        (site / folder).mkdir(parents=True, exist_ok=True)
    (site / ".nojekyll").touch()  # tells GitHub to publish the files as they are

    with app.test_request_context():
        html = render_template("index.html", in_browser=True)
    # A project page lives in a subfolder, so its links must be relative.
    html = html.replace('"/static/', '"static/')
    (site / "index.html").write_text(html + "\n", encoding="utf-8", newline="\n")
    for name in ("style.css", "app.js", "stage.js", "capsnet.js", "browser.js", "rubik.woff2", "rubik-license.txt"):
        shutil.copyfile(ROOT / "static" / name, site / "static" / name)

    tensors = model.state_dict()
    manifest = {
        "config": model.config,
        "tensors": [{"name": name, "shape": list(t.shape)} for name, t in tensors.items()],
    }
    (site / "model" / "model.json").write_text(json.dumps(manifest, indent=1) + "\n", newline="\n")
    weights = np.concatenate([t.numpy().ravel() for t in tensors.values()])
    (site / "model" / "weights.bin").write_bytes(weights.astype("<f2").tobytes())

    with open(SAMPLES / "labels.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    labels = [[int(row["label1"]), int(row["label2"])] for row in rows]
    (site / "samples" / "labels.json").write_text(json.dumps(labels) + "\n", newline="\n")
    images = [np.asarray(Image.open(SAMPLES / "combined" / row["file"])) for row in rows]
    (site / "samples" / "images.bin").write_bytes(np.stack(images).tobytes())


if __name__ == "__main__":
    build(ROOT / "docs")
    print("Built docs/. To preview it: python -m http.server 8000 --directory docs")
