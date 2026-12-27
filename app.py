"""Web app: read and separate two overlapping digits.

python app.py, then open http://127.0.0.1:5000
"""

import argparse
import base64
import binascii
import csv
import io
import random
from pathlib import Path

import numpy as np
import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

from capsnet.model import IMAGE_SIZE, load_model, top_two

ROOT = Path(__file__).parent
SAMPLES = ROOT / "data" / "multimnist" / "test"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1_000_000
model = load_model(ROOT / "models" / "multimnist.pt")
with open(SAMPLES / "labels.csv", newline="") as f:
    samples = list(csv.DictReader(f))


def to_data_url(image):
    """Encode a 2D array with values from 0 to 1 as a PNG for the browser."""
    pixels = (np.clip(image, 0, 1) * 255).round().astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def read_digits(combined):
    """Run the network on one 36 x 36 image."""
    with torch.no_grad():
        capsules = model(torch.from_numpy(combined).float().view(1, 1, IMAGE_SIZE, IMAGE_SIZE))
        digits = top_two(capsules)
        rebuilt = model.reconstruct(capsules, digits)[0].numpy()
    return {
        "combined": to_data_url(combined),
        "scores": [round(s, 4) for s in capsules.norm(dim=-1)[0].tolist()],
        "digits": digits[0].tolist(),
        "rebuilt": [to_data_url(image) for image in rebuilt],
    }


def prepare_drawing(data_url):
    """Turn a drawing (white on black) into a 28 x 28 digit laid out like MNIST.

    MNIST digits are scaled to fit 20 x 20 and centred by their mass, so
    drawings need the same treatment.
    """
    try:
        raw = base64.b64decode(data_url.split(",", 1)[1], validate=True)
        with Image.open(io.BytesIO(raw)) as opened:
            if max(opened.size) > 1000:
                raise ValueError("The drawing is too large.")
            image = opened.convert("L")
    except (AttributeError, IndexError, binascii.Error, UnidentifiedImageError) as error:
        raise ValueError("The drawing could not be read.") from error

    box = image.point(lambda p: 255 if p > 25 else 0).getbbox()
    if box is None:
        raise ValueError("Draw a digit in both boxes first.")
    image = image.crop(box)
    scale = 20 / max(image.size)
    size = [max(1, round(side * scale)) for side in image.size]
    pixels = np.asarray(image.resize(size, Image.Resampling.LANCZOS), dtype=np.float32) / 255

    height, width = pixels.shape
    ys, xs = np.mgrid[:height, :width]
    top = round(13.5 - (ys * pixels).sum() / pixels.sum())
    left = round(13.5 - (xs * pixels).sum() / pixels.sum())
    top, left = min(max(top, 0), 28 - height), min(max(left, 0), 28 - width)
    digit = np.zeros((28, 28), dtype=np.float32)
    digit[top : top + height, left : left + width] = pixels
    return digit


def place(digit):
    """Put a 28 x 28 digit at a random spot on the 36 x 36 canvas, as in training."""
    canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    y, x = random.randint(0, 8), random.randint(0, 8)
    canvas[y : y + 28, x : x + 28] = digit
    return canvas


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/sample")
def sample():
    row = random.choice(samples)
    with Image.open(SAMPLES / "combined" / row["file"]) as image:
        combined = np.asarray(image, dtype=np.float32) / 255
    return jsonify(read_digits(combined) | {"truth": [int(row["label1"]), int(row["label2"])]})


@app.post("/api/drawing")
def drawing():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify(error="Send two drawings as JSON."), 400
    try:
        first, second = prepare_drawing(body.get("first")), prepare_drawing(body.get("second"))
    except ValueError as error:
        return jsonify(error=str(error)), 400
    return jsonify(read_digits(np.clip(place(first) + place(second), 0, 1)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=5000)
    app.run(host="127.0.0.1", port=parser.parse_args().port)
