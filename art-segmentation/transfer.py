import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision.models.segmentation import (
    LRASPP_MobileNet_V3_Large_Weights,
    lraspp_mobilenet_v3_large,
)

from train import CLASSES as SCRATCH_CLASSES, DATA, ROOT, UNet, rle, test_paths

CLASSES = [0, 3, 4, 5, 8, 9, 10, 11, 12, 13, 15, 16, 17]
SIZE = 224
VAL_SIZE = 112
C = len(CLASSES)
HEADER = ["Id", "EncodedPixel"]


def model_and_teacher(device):
    weights = LRASPP_MobileNet_V3_Large_Weights.DEFAULT
    filename = Path(weights.url).name
    state = torch.load(
        ROOT / "torch/hub/checkpoints" / filename, map_location="cpu", weights_only=True
    )
    teacher = lraspp_mobilenet_v3_large(weights=None, weights_backbone=None)
    teacher.load_state_dict(state)
    student = lraspp_mobilenet_v3_large(
        weights=None, weights_backbone=None, num_classes=C
    )
    student.backbone.load_state_dict(teacher.backbone.state_dict())
    teacher = teacher.to(device=device, memory_format=torch.channels_last).eval()
    student = student.to(device=device, memory_format=torch.channels_last)
    return student, teacher


def rgb(path):
    with Image.open(path) as image:
        return np.asarray(
            image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        ), image.size


def prepare():
    labels = sorted((DATA / "train_labels").rglob("*.png"))
    frames = np.empty((len(labels), SIZE, SIZE, 3), np.uint8)
    masks = np.empty((len(labels), VAL_SIZE, VAL_SIZE), np.uint8)
    lut = np.full(256, 255, np.uint8)
    lut[CLASSES] = np.arange(C)
    for i, path in enumerate(labels):
        image = (
            DATA / "train" / path.relative_to(DATA / "train_labels").with_suffix(".jpg")
        )
        frames[i], _ = rgb(image)
        with Image.open(path) as mask:
            masks[i] = lut[
                np.asarray(mask.resize((VAL_SIZE, VAL_SIZE), Image.Resampling.NEAREST))
            ]
    np.save(ROOT / "transfer-images.npy", frames)
    np.save(ROOT / "transfer-masks.npy", masks)
    print(
        "Prepared",
        len(labels),
        "images. Training label IDs:",
        np.unique(masks).tolist(),
    )


def normalized(x, device, size=160):
    value = x.to(device=device, dtype=torch.float32).permute(0, 3, 1, 2).div_(255)
    mean = value.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = value.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    value = F.interpolate(value, (size, size), mode="bilinear", align_corners=False)
    return (value - mean) / std


def predict(model, x, kind):
    if kind == "scratch":
        small = x.float().permute(0, 3, 1, 2).div_(127.5).sub_(1)
        small = F.interpolate(
            small, size=(144, 144), mode="bilinear", align_corners=False
        )
        maps = (model(small) + model(small.flip((-1,))).flip((-1,))) * 0.5
        aligned = maps.new_full((len(x), C, 144, 144), -35)
        aligned[:, [CLASSES.index(int(c)) for c in SCRATCH_CLASSES]] = maps
        return aligned.softmax(1)
    logits = model(torch.cat([x, x.flip((-1,))], dim=0))["out"]
    first, flipped = logits.chunk(2)
    return ((first + flipped.flip((-1,))) * 0.5).softmax(1)


def thresholds(probabilities, y, allow_table):
    candidates = []
    minima = np.array([8, 24, 48, 96, 160, 240, 360])[:, None]
    known = [y == cls for cls in range(1, C)]
    gt_counts = np.stack([m.sum(axis=(1, 2)) for m in known])
    present = gt_counts > 0
    no_prediction = (~present).mean()
    maxima = probabilities[:, CLASSES.index(11)].max(axis=(1, 2))
    for threshold in (0.30, 0.40, 0.50, 0.60, 0.70, 0.80):
        data = []
        for cls, (gt, gt_count) in enumerate(zip(known, gt_counts), 1):
            mask = probabilities[:, cls] >= threshold
            count = mask.sum(axis=(1, 2))
            keep = count[None, :] >= minima
            if cls == CLASSES.index(11):
                keep &= allow_table & (maxima >= 0.76)[None, :]
            overlap = (mask & gt).sum(axis=(1, 2))
            total = np.where(keep, count, 0) + gt_count
            dice = np.divide(
                2 * np.where(keep, overlap, 0),
                total,
                out=np.ones(total.shape),
                where=total != 0,
            )
            data.append(dice)
        for minimum, per_pair in zip(minima.ravel(), np.stack(data, axis=1)):
            candidates.append(
                (per_pair.mean(), threshold, int(minimum), per_pair[present].mean())
            )
    best = max(candidates)
    print(
        f"Local mean Dice {best[0]:.5f}; genuine-present pairs {best[3]:.5f}; empty baseline {no_prediction:.5f}; threshold {best[1]:.2f}; min {best[2]}"
    )
    return best


@torch.inference_mode()
def validation_probs(model, x, val, device, kind, batch, scale=160):
    model.eval()
    result = []
    for idx in np.array_split(val, (len(val) + batch - 1) // batch):
        frames = x[idx].to(device)
        model_input = frames if kind == "scratch" else normalized(frames, device, scale)
        out = predict(model, model_input, kind)
        result.append(
            F.interpolate(
                out, (VAL_SIZE, VAL_SIZE), mode="bilinear", align_corners=False
            )
            .cpu()
            .numpy()
            .astype(np.float16)
        )
    return np.concatenate(result)


def save(model, method, stats, epoch):
    out = ROOT / f"{method}.pt"
    temporary = out.with_suffix(".tmp")
    torch.save(
        {
            "state": model.state_dict(),
            "stats": [float(p) for p in stats],
            "epoch": epoch,
        },
        temporary,
    )
    temporary.replace(out)


def fit(device, epochs, batch):
    torch.manual_seed(9005)
    rng = np.random.default_rng(9005)
    frames = torch.from_numpy(np.load(ROOT / "transfer-images.npy"))
    masks = torch.from_numpy(np.load(ROOT / "transfer-masks.npy"))
    val = np.load(ROOT / "validation.npy")
    tr = np.setdiff1d(np.arange(len(frames)), val)
    student, teacher = model_and_teacher(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": student.backbone.parameters(), "lr": 0.00016},
            {"params": student.classifier.parameters(), "lr": 0.001},
        ],
        weight_decay=0.0004,
    )
    counts = np.bincount(masks[tr].numpy().reshape(-1), minlength=256)[:C]
    weights = (np.median(counts[counts > 0]) / np.maximum(counts, 1)) ** 0.23
    weight = torch.from_numpy(weights.clip(0.46, 2.2)).float().to(device)
    steps = (len(tr) + batch - 1) // batch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, [0.00016, 0.001], total_steps=steps * epochs, pct_start=0.22
    )
    train_frames = frames.to(device)
    train_masks = masks.to(device)
    best = -1
    for epoch in range(1, epochs + 1):
        started = time.monotonic()
        student.train()
        running = 0.0
        for step, idx in enumerate(np.array_split(rng.permutation(tr), steps), 1):
            idx_device = torch.from_numpy(idx).to(device)
            x = normalized(train_frames.index_select(0, idx_device), device)
            y = train_masks.index_select(0, idx_device).long()
            if rng.random() < 0.5:
                x, y = x.flip((-1,)), y.flip((-1,))
            with torch.no_grad():
                teacher_prediction = teacher(x)["out"].softmax(1)
                teacher_prediction = F.interpolate(
                    teacher_prediction,
                    (VAL_SIZE, VAL_SIZE),
                    mode="bilinear",
                    align_corners=False,
                )
                teacher_target = teacher_prediction[:, CLASSES]
                teacher_background = teacher_prediction[
                    :, [i for i in range(1, 21) if i not in CLASSES]
                ].sum(1)
                teacher_target[:, 0] += teacher_background
            x = (
                x * x.new_empty((len(x), 1, 1, 1)).uniform_(0.82, 1.18)
                + x.new_empty((len(x), 3, 1, 1)).uniform_(-0.26, 0.26)
            ).clamp_(-3, 3)
            logits = student(x)["out"]
            logits = F.interpolate(
                logits, (VAL_SIZE, VAL_SIZE), mode="bilinear", align_corners=False
            )
            label_loss = F.cross_entropy(
                logits, y, weight=weight, ignore_index=255, reduction="none"
            )
            label_loss = (
                label_loss * (1 - 0.95 * teacher_target[:, CLASSES.index(11)])
            ).mean()
            reliable = teacher_target[:, 1:].max(1).values
            distill = -(teacher_target * logits.log_softmax(1)).sum(1)
            loss = 0.77 * label_loss + ((0.34 + 1.1 * reliable) * distill).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            if step == 1 or step % 20 == 0:
                running = float(loss.item())
                if epoch == 1:
                    print(
                        f"Step {step}/{steps}, loss {running:.4f}, {time.monotonic() - started:.1f}s"
                    )
        probs = validation_probs(student, frames, val, device, "transfer", batch)
        print(
            f"Transfer epoch {epoch}/{epochs} ({time.monotonic() - started:.1f}s before threshold search)"
        )
        stats = thresholds(probs, masks[val].numpy(), True)
        if stats[0] > best:
            best = stats[0]
            save(student, "transfer", stats, epoch)


def choose_scale(device, batch):
    path = ROOT / "transfer.pt"
    saved = torch.load(path, map_location="cpu")
    model = lraspp_mobilenet_v3_large(
        weights=None, weights_backbone=None, num_classes=C
    )
    model = model.to(device=device, memory_format=torch.channels_last)
    model.load_state_dict(saved["state"])
    frames = torch.from_numpy(np.load(ROOT / "transfer-images.npy"))
    masks = np.load(ROOT / "transfer-masks.npy")
    val = np.load(ROOT / "validation.npy")
    scored = []
    for scale in (160, 224, 288):
        probs = validation_probs(model, frames, val, device, "transfer", batch, scale)
        print("Transfer inference size", scale)
        scored.append((thresholds(probs, masks[val], True), scale))
    stats, scale = max(scored)
    saved["stats"] = [float(value) for value in stats]
    saved["scale"] = scale
    torch.save(saved, path)
    print("Selected inference size", scale)


def scratch(device, batch):
    frames = torch.from_numpy(np.load(ROOT / "transfer-images.npy"))
    masks = np.load(ROOT / "transfer-masks.npy")
    val = np.load(ROOT / "validation.npy")
    model = UNet().to(device=device, memory_format=torch.channels_last)
    for name in ("checkpoint", "balanced"):
        state = torch.load(ROOT / f"{name}.pt", map_location="cpu")
        model.load_state_dict(state["state"])
        probs = validation_probs(model, frames, val, device, "scratch", batch)
        print("Scratch", name)
        save(
            model,
            f"scored-{name}",
            thresholds(probs, masks[val], False),
            state["epoch"],
        )


@torch.inference_mode()
def submit(device, batch, scratch_only):
    members = ["scored-checkpoint", "scored-balanced"]
    if not scratch_only:
        members.append("transfer")
    candidates = [
        (name, torch.load(ROOT / f"{name}.pt", map_location="cpu"))
        for name in members
        if (ROOT / f"{name}.pt").is_file()
    ]
    name, saved = max(candidates, key=lambda pair: pair[1]["stats"][0])
    is_transfer = name == "transfer"
    model = (
        lraspp_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=C)
        if is_transfer
        else UNet()
    ).to(device=device, memory_format=torch.channels_last)
    model.load_state_dict(saved["state"])
    model.eval()
    score, threshold, minimum, foreground = saved["stats"]
    paths = test_paths()
    names = sorted(paths)
    out = ROOT / (
        "scratch-submission.csv" if scratch_only else "correct-submission.csv"
    )
    with out.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(HEADER)
        for off in range(0, len(names), batch):
            keys = names[off : off + batch]
            frames, sizes = zip(*(rgb(paths[key]) for key in keys))
            frames = torch.from_numpy(np.stack(frames)).to(device)
            model_input = (
                normalized(frames, device, saved.get("scale", 160))
                if is_transfer
                else frames
            )
            probs = predict(
                model, model_input, "transfer" if is_transfer else "scratch"
            )
            probs = probs.cpu()
            reduced = F.interpolate(
                probs, (VAL_SIZE, VAL_SIZE), mode="bilinear", align_corners=False
            )
            for key, p, original, (width, height) in zip(keys, reduced, probs, sizes):
                masks = p[1:] >= threshold
                valid = masks.sum((1, 2)) >= minimum
                valid[CLASSES.index(11) - 1] &= (
                    is_transfer and p[CLASSES.index(11)].max() >= 0.76
                )
                full = F.interpolate(
                    original[None, 1:],
                    (height, width),
                    mode="bilinear",
                    align_corners=False,
                )[0].numpy()
                for i, cls in enumerate(CLASSES[1:]):
                    encoded = rle(full[i] >= threshold) if valid[i] else ""
                    writer.writerow((f"{key[:-4]}_{cls}", encoded or "-"))
    verify(out)
    print(
        f"Selected {name}, epoch {saved['epoch']}, local mean Dice {score:.5f}, present-pair Dice {foreground:.5f}"
    )


def verify(out):
    paths = test_paths()
    expected = {}
    for image, path in paths.items():
        with Image.open(path) as frame:
            size = frame.width * frame.height
        for cls in CLASSES[1:]:
            expected[f"{image[:-4]}_{cls}"] = size
    assert len(expected) == 8616
    observed = set()
    positive = 0
    with out.open(encoding="utf-8", newline="") as file:
        read = csv.DictReader(file)
        assert read.fieldnames == HEADER
        for row in read:
            key, s = row["Id"], row["EncodedPixel"]
            assert key in expected and key not in observed
            observed.add(key)
            if s == "-":
                continue
            runs = np.array(
                [int(value) for value in s.split(" ")], dtype=np.int64
            ).reshape(-1, 2)
            starts, lengths = runs.T
            ends = starts + lengths - 1
            assert len(starts) and (starts > 0).all() and (lengths > 0).all()
            assert (ends <= expected[key]).all() and (starts[1:] > ends[:-1] + 1).all()
            positive += 1
    assert observed == expected.keys()
    print(
        f"Verified {len(observed)} unique IDs, {positive} RLE masks and {len(observed) - positive} dashes"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command", choices=["prepare", "scratch", "fit", "scale", "submit", "verify"]
    )
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--scratch-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if args.command == "prepare":
        prepare()
    elif args.command == "scratch":
        scratch(device, args.batch)
    elif args.command == "fit":
        fit(device, args.epochs, args.batch)
    elif args.command == "scale":
        choose_scale(device, args.batch)
    elif args.command == "verify":
        verify(ROOT / "correct-submission.csv")
    else:
        submit(device, args.batch, args.scratch_only)


if __name__ == "__main__":
    main()
