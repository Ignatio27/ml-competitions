from collections import Counter, defaultdict
import csv

import numpy as np
from PIL import Image

from transfer import ROOT, test_paths, verify


def main():
    path = ROOT / "dino" / "submission.csv"
    verify(path)
    images = test_paths()
    objects = defaultdict(list)
    classes = Counter()
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["EncodedPixel"] != "-":
                stem, cls = row["Id"].rsplit("_", 1)
                classes[int(cls)] += 1
                objects[stem + ".jpg"].append(
                    np.fromstring(row["EncodedPixel"], sep=" ", dtype=np.int64).reshape(
                        -1, 2
                    )
                )
    for name, runs in objects.items():
        with Image.open(images[name]) as frame:
            transitions = np.zeros(frame.width * frame.height + 1, dtype=np.int16)
        for rle in runs:
            offsets = rle[:, 0] - 1
            np.add.at(transitions, offsets, 1)
            np.add.at(transitions, offsets + rle[:, 1], -1)
        counts = transitions.cumsum()
        assert counts.min() == 0 and counts.max() == 1 and counts[-1] == 0, name
    print(
        "Checked exclusive masks for",
        len(objects),
        "images, non-empty masks by class:",
        dict(sorted(classes.items())),
    )


if __name__ == "__main__":
    main()
