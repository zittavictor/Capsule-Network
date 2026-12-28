# Capsule network: two digits, one image

A capsule network that looks at two handwritten digits lying on top of each other, names both, and redraws each one separately. It is written in PyTorch and comes with a trained model and a web app.

![The web app reading an overlapping pair](results/app.png)

**[Try it in your browser](https://zittavictor.github.io/Capsule-Network/)**. There is nothing to install. The first visit downloads about 12 MB.

## Run the web app on Windows

1. Install [Python](https://www.python.org/downloads/) 3.10 or newer. If the installer offers **Add python.exe to PATH**, tick it.
2. On this page, press the green **Code** button, then **Download ZIP**. Right-click the downloaded file and choose **Extract All**.
3. Open the extracted folder and double-click **start.bat**. If Windows shows a warning, choose **More info**, then **Run anyway**. The first start installs the packages and takes a few minutes.
4. When the window says the app is ready, open <http://127.0.0.1:5000> in your browser.
5. To stop the app, press Ctrl+C in that window or close it.

<details>
<summary>Run it from a terminal instead (Windows, macOS or Linux)</summary>

```
git clone https://github.com/zittavictor/Capsule-Network
cd Capsule-Network
python -m venv .venv
.venv\Scripts\activate          # macOS and Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

If port 5000 is taken, run `python app.py --port 5001`.

</details>

## Results

Measured on 10,000 overlapping pairs made from MNIST test images, which the network never saw in training:

| Measure | Result |
|---|---|
| Digits named correctly | 89.8% |
| Pairs with both digits correct | 80.2% |

The [original paper](https://arxiv.org/abs/1710.09829) reports a 5.2% error rate on MultiMNIST, so it is clearly more accurate. This network is smaller (5.3 million parameters, half as many convolution channels and capsule types) and saw 720,000 training pairs on a CPU, far fewer than the paper's 60 million.

![Test pairs taken apart by the network](results/examples.png)

![Accuracy during training](results/training.png)

## How it works

An ordinary network gives each feature a single number. A **capsule** gives it a small vector: the length says whether the thing is there, and the direction describes how it looks, such as its slant or thickness.

1. A convolution finds strokes in the 36 x 36 image.
2. Primary capsules group those strokes into 1,600 vectors of 8 numbers.
3. **Dynamic routing** lets each primary capsule send its output to the digit it agrees with most. Over three rounds, the strokes of each digit gather in that digit's capsule. This is what separates overlapping digits.
4. The two longest of the ten digit capsules are the answer. A decoder redraws each digit from its own capsule alone.

## Dataset

[`data/multimnist`](data) contains 3,000 labelled pairs as PNG files, with each digit also saved on its own. Its [README](data/README.md) covers the layout, source and licence. Training makes fresh pairs on the fly with the `MultiMNIST` class in [`capsnet/data.py`](capsnet/data.py).

## Train it yourself

```
pip install -r requirements-train.txt
python train.py        # downloads MNIST the first time
python evaluate.py     # measures accuracy and draws the figures
pytest
```

The included model took about 35 minutes on a 4-core CPU with `python train.py --bf16`. An NVIDIA GPU is used if PyTorch finds one. To train the paper's size, add `--conv-channels 256 --capsule-types 32`.

| File | Purpose |
|---|---|
| `capsnet/model.py` | The network, dynamic routing and losses |
| `capsnet/data.py` | The MultiMNIST dataset |
| `train.py`, `evaluate.py` | Training and measurement |
| `make_dataset.py` | Saves pairs as image files |
| `app.py`, `templates/`, `static/` | The web app (`static/stage.js` draws the animation) |
| `build_site.py`, `docs/` | The web version for GitHub Pages |

## The web version

GitHub Pages cannot run Python, so the online page runs the same trained network in the visitor's browser, in plain JavaScript (`static/capsnet.js`). It names the same two digits as the PyTorch app on all 1,000 saved test images.

`docs/` holds the finished page. After training a new model or changing `templates/` or `static/`, rebuild it and push:

```
python build_site.py
```

## Reference

Sara Sabour, Nicholas Frosst and Geoffrey Hinton. [Dynamic Routing Between Capsules](https://arxiv.org/abs/1710.09829). NeurIPS 2017.

The web app uses the [Rubik](https://github.com/googlefonts/rubik) typeface, under the SIL Open Font License (`static/rubik-license.txt`).
