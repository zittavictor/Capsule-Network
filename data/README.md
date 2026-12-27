# MultiMNIST image files

`multimnist/` holds 3,000 pairs of overlapping handwritten digits: 2,000 made from the MNIST training images and 1,000 from the MNIST test images. The two digits in a pair are always different.

| Path in each split | What it is |
|---|---|
| `combined/` | The two digits overlapped, 36 x 36 pixels, grayscale PNG |
| `digit1/`, `digit2/` | Each digit alone, in the same position |
| `labels.csv` | File name and the two digits |

A file has the same name in all three folders. `0000_2_3.png` is pair 0, with a 2 and a 3.

These files are a fixed sample to look at and to run the web app with. Training makes new pairs on the fly from all 60,000 MNIST training images. `python make_dataset.py` recreates the files.

## Source and licence

The digits come from the [MNIST database](https://yann.lecun.com/exdb/mnist) by Yann LeCun, Corinna Cortes and Christopher J.C. Burges. The images here are changed from the originals: shifted by up to 4 pixels and overlapped.

Sources disagree on the MNIST licence. It is listed as [Creative Commons Attribution-Share Alike 3.0](https://creativecommons.org/licenses/by-sa/3.0/) in [some places](https://runestone.academy/ns/books/published/httlads/Handwriting/introduction.html) and as MIT on [Hugging Face](https://huggingface.co/datasets/ylecun/mnist). To be safe, the images in this folder are shared under the stricter one, CC BY-SA 3.0.
