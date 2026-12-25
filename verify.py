"""Validate saved submissions against the original competition archives."""

import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent


def movie(archive):
    with ZipFile(archive) as z:
        genres = set(
            next(csv.reader(io.StringIO(z.read("train.csv").decode("utf-8-sig"))))[4:]
        )
        ids = [
            row["Id"]
            for row in csv.DictReader(
                io.StringIO(z.read("test.csv").decode("utf-8-sig"))
            )
        ]
    assert len(set(ids)) == len(ids) == 1870
    for name, count in [("submission", 3), ("submission_v2", 3), ("submission_v3", 5)]:
        path = ROOT / "movie-oracle/submissions" / (name + ".csv")
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == ["Id", "Predicted"]
            rows = list(reader)
        assert [r["Id"] for r in rows] == ids
        for row in rows:
            labels = row["Predicted"].split()
            assert len(labels) == len(set(labels)) == count and set(labels) <= genres
        print(path.name, len(rows), "movies,", count, "genres each")


def art(archive):
    expected = {}
    with ZipFile(archive) as z:
        for name in z.read("test/dram_with_unseen.txt").decode().splitlines():
            if not name.strip():
                continue
            with Image.open(io.BytesIO(z.read("test/" + name.strip() + ".jpg"))) as im:
                for label in (3, 4, 5, 8, 9, 10, 11, 12, 13, 15, 16, 17):
                    expected[f"{name.strip()}_{label}"] = im.width * im.height
    assert len(expected) == 8616
    for version in ["from-scratch", "transfer", "improved", "dinov2-yolo"]:
        path = ROOT / "art-segmentation/submissions" / (version + ".csv")
        seen = set()
        with path.open(newline="", encoding="utf-8") as f:
            rows = csv.reader(f)
            assert next(rows) == ["Id", "EncodedPixel"]
            for key, encoded in rows:
                assert key in expected and key not in seen, key
                seen.add(key)
                if encoded == "-":
                    continue
                values = list(map(int, encoded.split()))
                assert values and len(values) % 2 == 0
                end = -1
                for pos, length in zip(values[::2], values[1::2]):
                    assert pos > end + 1 and length > 0
                    end = pos + length - 1
                    assert end <= expected[key], key
        assert seen == expected.keys()
        print(path.name, len(seen), "masks")


def mine(archive):
    with ZipFile(archive) as z:
        clips = sorted(
            n for n in z.namelist() if n.startswith("test/") and n.endswith(".npz")
        )
        assert len(clips) == 1000
        count = 0
        for name in clips:
            with np.load(io.BytesIO(z.read(name))) as data:
                offsets = data["frame_offsets"]
                assert (
                    len(offsets) == 11
                    and offsets[0] == 0
                    and np.all(np.diff(offsets) >= 0)
                )
                count += int(offsets[-1])
    assert count == 45167074
    for name in ("v1.bin", "v2.bin"):
        packed = (ROOT / "olympiad/dwarf-mine/submissions" / name).read_bytes()
        assert len(packed) == (count + 7) // 8 and packed[-1] >> (count % 8) == 0
        print(name, count, "points,", len(packed), "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["art", "movie", "mine"])
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to enable checks")
    {"art": art, "movie": movie, "mine": mine}[args.task](args.archive)
