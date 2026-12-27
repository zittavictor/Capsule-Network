import base64
import io

import pytest
from PIL import Image, ImageDraw

from app import app, prepare_drawing


def drawing(line=((70, 20), (70, 120))):
    image = Image.new("RGB", (140, 140))
    if line:
        ImageDraw.Draw(image).line(line, fill="white", width=12)
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


@pytest.fixture
def client():
    return app.test_client()


def test_page_loads(client):
    assert b"Two digits, one image" in client.get("/").data


def test_sample(client):
    result = client.get("/api/sample").get_json()
    assert len(result["scores"]) == 10
    assert len(set(result["digits"])) == len(result["rebuilt"]) == len(result["truth"]) == 2


def test_drawing(client):
    body = {"first": drawing(), "second": drawing(((20, 20), (120, 20), (60, 120)))}
    response = client.post("/api/drawing", json=body)
    assert response.status_code == 200
    assert len(response.get_json()["digits"]) == 2


@pytest.mark.parametrize("body", [
    None, [], {}, {"first": "x", "second": "y"}, {"first": 3, "second": 4},
    {"first": "data:,AAAA", "second": "data:,AAAA"},
    {"first": drawing(line=None), "second": drawing()},
])
def test_bad_drawings_get_a_message(client, body):
    response = client.post("/api/drawing", json=body)
    assert response.status_code == 400
    assert response.get_json()["error"]


def test_drawings_are_laid_out_like_mnist():
    digit = prepare_drawing(drawing(((10, 10), (10, 60))))  # small and in a corner
    rows, columns = digit.nonzero()
    assert digit.shape == (28, 28)
    assert rows.max() - rows.min() + 1 == 20
    assert abs((rows.min() + rows.max()) / 2 - 13.5) <= 1
    assert abs((columns.min() + columns.max()) / 2 - 13.5) <= 1
