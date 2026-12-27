"""Download EMNIST letters and save it as one npz file.

Needs pyarrow and pillow. The training code only needs torch and numpy.
"""
import io
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

URL = ("https://huggingface.co/datasets/tanganke/emnist_letters/resolve/main/"
       "emnist-letters/{}-00000-of-00001.parquet")
DATA = Path(__file__).resolve().parent.parent / "data"


def load_split(split):
    path = DATA / "raw" / f"emnist_{split}.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL.format(split), path)
    table = pq.read_table(path)
    images = np.stack([
        np.asarray(Image.open(io.BytesIO(row["bytes"])).convert("L"))
        for row in table["image"].to_pylist()
    ])
    labels = np.asarray(table["label"].to_pylist(), dtype=np.int64)
    return images, labels - labels.min()


def main():
    out = Path(os.environ.get("LETTERS_NPZ", DATA / "letters.npz"))
    x_train, y_train = load_split("train")
    x_test, y_test = load_split("test")
    if sys.argv[1:] != ["--keep-orientation"]:
        # The files store every letter mirrored along the diagonal.
        x_train = x_train.transpose(0, 2, 1)
        x_test = x_test.transpose(0, 2, 1)
    np.savez_compressed(out, x_train=x_train, y_train=y_train,
                        x_test=x_test, y_test=y_test)
    for name, x, y in (("train", x_train, y_train), ("test", x_test, y_test)):
        print(name, x.shape, x.dtype, "labels", y.min(), y.max(),
              "per class", np.bincount(y).min(), np.bincount(y).max())


if __name__ == "__main__":
    main()
