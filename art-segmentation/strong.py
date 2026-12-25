import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.models.segmentation import (
    DeepLabV3_ResNet101_Weights,
    deeplabv3_resnet101,
    lraspp_mobilenet_v3_large,
)

from transfer import (
    C,
    CLASSES,
    DATA,
    HEADER,
    ROOT,
    VAL_SIZE,
    normalized,
    predict,
    rgb,
    rle,
    test_paths,
    verify,
)

TEACHER_SCALE = 320
TEACHER_SIZE = 56
TABLE = CLASSES.index(11)
CHECKPOINTS = ROOT / "torch/hub/checkpoints"


def teacher(device):
    model = deeplabv3_resnet101(weights=None, weights_backbone=None, aux_loss=True)
    path = CHECKPOINTS / Path(DeepLabV3_ResNet101_Weights.DEFAULT.url).name
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.aux_classifier = None
    return model.to(device=device, memory_format=torch.channels_last).eval()


def mobile(path, device):
    model = lraspp_mobilenet_v3_large(
        weights=None, weights_backbone=None, num_classes=C
    )
    model.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)["state"]
    )
    return model.to(device=device, memory_format=torch.channels_last).eval()


def teacher_maps(model, x, flipped, size):
    if flipped:
        logits = model(torch.cat((x, x.flip((-1,)))))["out"]
        a, b = logits.chunk(2)
        logits = (a + b.flip((-1,))) * 0.5
    else:
        logits = model(x)["out"]
    probabilities = logits.softmax(1)
    result = probabilities[:, CLASSES]
    result[:, 0] += probabilities[:, [i for i in range(1, 21) if i not in CLASSES]].sum(
        1
    )
    return F.interpolate(result, (size, size), mode="bilinear", align_corners=False)


@torch.inference_mode()
def cache_teacher(device, batch):
    frames = np.load(ROOT / "transfer-images.npy", mmap_mode="r")
    val = np.load(ROOT / "validation.npy")
    model = teacher(device)
    indices = np.arange(len(frames))
    target = ROOT / "teacher-train.tmp.npy"
    buffered = np.lib.format.open_memmap(
        target,
        mode="w+",
        dtype=np.float16,
        shape=(len(frames), C, TEACHER_SIZE, TEACHER_SIZE),
    )
    elapsed = time.monotonic()
    for offset in range(0, len(val), batch):
        ids = val[offset : offset + batch]
        x = normalized(torch.from_numpy(frames[ids]), device, TEACHER_SCALE)
        buffered[ids] = teacher_maps(model, x, True, TEACHER_SIZE).half().cpu().numpy()
    print(f"Teacher validation cached in {time.monotonic() - elapsed:.1f}s")
    buffered.flush()
    np.save(ROOT / "teacher-val.npy", buffered[val])
    remaining = np.setdiff1d(indices, val)
    for offset in range(0, len(remaining), batch):
        ids = remaining[offset : offset + batch]
        x = normalized(torch.from_numpy(frames[ids]), device, TEACHER_SCALE)
        buffered[ids] = teacher_maps(model, x, False, TEACHER_SIZE).half().cpu().numpy()
        if offset % (batch * 25) == 0:
            print(
                f"Teacher train {offset}/{len(remaining)}, {time.monotonic() - elapsed:.1f}s"
            )
    buffered.flush()
    target.replace(ROOT / "teacher-train.npy")


@torch.inference_mode()
def predict_val(model, frames, val, device, batch, size):
    result = []
    model.eval()
    for offset in range(0, len(val), batch):
        idx = val[offset : offset + batch]
        x = normalized(torch.from_numpy(frames[idx]), device, size)
        out = predict(model, x, "transfer")
        result.append(
            F.interpolate(
                out, (VAL_SIZE, VAL_SIZE), mode="bilinear", align_corners=False
            )
            .half()
            .cpu()
            .numpy()
        )
    return np.concatenate(result)


def measure(probs, y, settings):
    scores, positives = [], []
    winner = probs[:, 1:].argmax(1) + 1
    for index, (pixel, peak, min_area) in enumerate(settings, 1):
        truth = y == index
        expected = truth.sum((1, 2))
        mask = (probs[:, index] >= pixel) & (winner == index)
        area = mask.sum((1, 2))
        keep = (area >= min_area) & (probs[:, index].max((1, 2)) >= peak)
        total = np.where(keep, area, 0) + expected
        overlap = np.where(keep, (mask & truth).sum((1, 2)), 0)
        score = np.divide(2 * overlap, total, out=np.ones(len(y)), where=total > 0)
        scores.append(score)
        positives.append(expected > 0)
    scores = np.stack(scores, 1)
    return scores.mean(), scores[np.stack(positives, 1)].mean()


def curve_data(probs, y):
    pixels = (0.25, 0.35, 0.45, 0.55, 0.65, 0.75)
    peaks = (0.55, 0.65, 0.75, 0.85, 0.93)
    mins = (12, 48, 128, 320, 600)
    grid = [
        (pixel, peak, minimum) for pixel in pixels for peak in peaks for minimum in mins
    ]
    mins = np.array(mins)[None, :, None]
    peaks = np.array(peaks)[:, None, None]
    curves = []
    present = []
    winner = probs[:, 1:].argmax(1) + 1
    for index in range(1, C):
        val = probs[:, index]
        gt = y == index
        target_area = gt.sum((1, 2))
        present.append(target_area > 0)
        max_prob = val.max((1, 2))[None, None, :]
        scores = []
        for pixel in pixels:
            mask = (val >= pixel) & (winner == index)
            area = mask.sum((1, 2))
            overlap = (mask & gt).sum((1, 2))
            keep = (area[None, None, :] >= mins) & (max_prob >= peaks)
            total = np.where(keep, area, 0) + target_area
            dice = np.divide(
                2 * np.where(keep, overlap, 0),
                total,
                out=np.ones(total.shape, dtype=np.float32),
                where=total > 0,
            )
            scores.append(dice.reshape(-1, len(y)))
        curves.append(np.concatenate(scores))
    return grid, np.stack(curves), np.stack(present)


def calibrate(grid_data, fit, mode):
    grid, dice, present = grid_data
    curves = dice[:, :, fit].mean(-1)
    supports = present[:, fit].sum(-1)
    available = np.arange(1, C) != TABLE
    center = curves[available].mean(0)
    choice = np.argmax(center)
    settings = [grid[choice]] * (C - 1)
    if mode == "class":
        for k, support in enumerate(supports):
            if support < 15:
                continue
            mixed = (support * curves[k] + 34 * center) / (support + 34)
            settings[k] = grid[np.argmax(mixed)]
    settings[TABLE - 1] = (0.62, 0.92, 200)
    return settings


def artist_splits(val):
    masks = sorted((DATA / "train_labels").rglob("*.png"))
    artists = [
        "/".join(masks[i].relative_to(DATA / "train_labels").parts[:2]) for i in val
    ]
    names = sorted(set(artists))
    result = []
    for seed in (0, 3, 8):
        ordered = sorted(
            names, key=lambda name: hashlib.sha256(f"{seed}/{name}".encode()).digest()
        )
        group = set(ordered[::2])
        choose = np.array([artist in group for artist in artists])
        result.append(choose)
    return result


def smooth_cache(arr):
    return (
        F.interpolate(
            torch.from_numpy(arr.copy()).float(),
            (VAL_SIZE, VAL_SIZE),
            mode="bilinear",
            align_corners=False,
        )
        .half()
        .numpy()
    )


def cross_score(probs, y, splits, mode, data=None):
    data = curve_data(probs, y) if data is None else data
    check = []
    for fit in splits:
        settings = calibrate(data, fit, mode)
        check.append(measure(probs[~fit], y[~fit], settings))
    all_settings = calibrate(data, np.ones(len(y), dtype=bool), mode)
    return np.mean(check, axis=0).tolist(), all_settings


def frame_data():
    x = np.load(ROOT / "transfer-images.npy", mmap_mode="r")
    y = np.load(ROOT / "transfer-masks.npy", mmap_mode="r")
    val = np.load(ROOT / "validation.npy")
    return x, y, val


def fit(device, epochs, batch):
    torch.manual_seed(4699)
    rng = np.random.default_rng(4699)
    x, y, val = frame_data()
    train = np.setdiff1d(np.arange(len(x)), val)
    train_frames = torch.from_numpy(np.array(x)).to(device)
    concepts = torch.from_numpy(np.load(ROOT / "teacher-train.npy")).to(device)
    masks = torch.from_numpy(np.array(y)).to(device)
    student = mobile(ROOT / "transfer.pt", device)
    old = student.state_dict()
    prior_weights = {
        key: value.detach().clone()
        for key, value in old.items()
        if value.is_floating_point()
    }
    optimizer = torch.optim.AdamW(
        [
            {"params": student.backbone.parameters(), "lr": 0.00009},
            {"params": student.classifier.parameters(), "lr": 0.0007},
        ],
        weight_decay=0.001,
    )
    steps = (len(train) + batch - 1) // batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        [0.00009, 0.0007],
        epochs=epochs,
        steps_per_epoch=steps,
        pct_start=0.17,
    )
    pix = np.bincount(np.asarray(y[train]).ravel())[:C]
    weight = (
        torch.from_numpy((np.median(pix[pix > 0]) / np.maximum(pix, 1)) ** 0.14)
        .float()
        .to(device)
        .clamp_(0.64, 1.55)
    )
    slices = artist_splits(val)
    best = float("-inf")
    for epoch in range(1, epochs + 1):
        started = time.monotonic()
        student.train()
        for step, ids in enumerate(np.array_split(rng.permutation(train), steps), 1):
            index = torch.from_numpy(ids).to(device)
            frames = normalized(
                train_frames.index_select(0, index),
                device,
                160 if epoch < epochs else 192,
            )
            noisy = masks.index_select(0, index).long()
            teacher_targets = concepts.index_select(0, index).float()
            if rng.random() < 0.5:
                frames = frames.flip((-1,))
                noisy = noisy.flip((-1,))
                teacher_targets = teacher_targets.flip((-1,))
            frames = (
                frames * frames.new_empty((len(frames), 1, 1, 1)).uniform_(0.85, 1.17)
                + frames.new_empty((len(frames), 3, 1, 1)).uniform_(-0.22, 0.22)
            ).clamp_(-3, 3)
            seg = student(frames)["out"]
            seg = F.interpolate(
                seg, (VAL_SIZE, VAL_SIZE), mode="bilinear", align_corners=False
            )
            guide = F.interpolate(
                teacher_targets,
                (VAL_SIZE, VAL_SIZE),
                mode="bilinear",
                align_corners=False,
            )
            learned_ce = F.cross_entropy(
                seg, noisy, weight=weight, ignore_index=255, reduction="none"
            )
            teacher_fg = guide[:, 1:].max(1).values
            teacher_disagreement = (guide.argmax(1) != noisy) & (teacher_fg > 0.7)
            label_factor = (1.0 - 0.55 * teacher_disagreement.float()) * (
                1 - 0.93 * guide[:, TABLE]
            )
            distill = -(guide * seg.log_softmax(1)).sum(1)
            loss = (learned_ce * label_factor).mean() + (
                (0.22 + 1.05 * teacher_fg) * distill
            ).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            if step == 1 and epoch == 1:
                print(f"Started stronger student; loss {loss.item():.4f}")
        state = student.state_dict()
        averaged = {
            key: (0.87 * value + 0.13 * prior_weights[key])
            if key in prior_weights
            else value
            for key, value in state.items()
        }
        tmp = {key: value.detach().clone() for key, value in state.items()}
        student.load_state_dict(averaged)
        probs = predict_val(student, x, val, device, 32, 224)
        score, settings = cross_score(probs, y[val], slices[:1], "global")
        print(
            f"Student epoch {epoch}/{epochs}, {time.monotonic() - started:.1f}s, check Dice {score}"
        )
        if score[0] > best:
            best = score[0]
            torch.save(
                {"state": student.state_dict(), "epoch": epoch},
                ROOT / "strong-mobile.pt",
            )
        student.load_state_dict(tmp)


def select(device, batch):
    x, y, val = frame_data()
    truth = y[val]
    splits = artist_splits(val)
    baseline = mobile(ROOT / "transfer.pt", device)
    strong = mobile(ROOT / "strong-mobile.pt", device)
    old_predictions = predict_val(baseline, x, val, device, batch, 288)
    old_stat = torch.load(ROOT / "transfer.pt", map_location="cpu")["stats"]
    old_settings = [(old_stat[1], old_stat[1], old_stat[2])] * (C - 1)
    old_settings[TABLE - 1] = (old_stat[1], max(old_stat[1], 0.76), old_stat[2])
    old_score = measure(old_predictions, truth, old_settings)
    old_check = np.mean(
        [
            measure(old_predictions[~part], truth[~part], old_settings)
            for part in splits
        ],
        axis=0,
    ).tolist()
    fresh = predict_val(strong, x, val, device, batch, 256)
    candidates = [
        ("old-calibrated", old_predictions),
        ("strong", fresh),
        ("ensemble", (0.28 * old_predictions + 0.72 * fresh).astype(np.float16)),
    ]
    if (ROOT / "strong-adapter.pt").is_file():
        from refine import Adapter, adapter_probs

        adapter = Adapter().to(device, memory_format=torch.channels_last)
        adapter.load_state_dict(
            torch.load(ROOT / "strong-adapter.pt", map_location="cpu")["state"]
        )
        distilled = np.load(ROOT / "teacher-val.npy")
        refined = adapter_probs(adapter, x, distilled, val, batch, device)
        residual = adapter_probs(adapter, x, distilled, val, batch, device, 0.35)
        candidates.extend(
            [
                ("adapter", refined),
                ("light-adapter", residual),
                ("adapter-ensemble", (0.6 * refined + 0.4 * fresh).astype(np.float16)),
                (
                    "light-adapter-ensemble",
                    (0.78 * residual + 0.22 * fresh).astype(np.float16),
                ),
            ]
        )
    best = None
    for name, probs in candidates:
        data = curve_data(probs, truth)
        for mode in ("global", "class"):
            score, settings = cross_score(probs, truth, splits, mode, data)
            local = measure(probs, truth, settings)
            print(f"{name} {mode}: cross-calibrated {score}; full-val {local}")
            contender = (score[0], name, mode, settings, local, score[1])
            if best is None or best[0] < contender[0]:
                best = contender
    print(
        f"Previous file full-val {old_score}, same held-out groups {old_check}; selected {best[1:3]} cross-calibrated {best[0]:.6f}"
    )
    (ROOT / "selection.json").write_text(
        json.dumps(
            {
                "check_score": best[0],
                "variant": best[1],
                "mode": best[2],
                "settings": best[3],
                "local": best[4],
                "old_score": old_score,
                "old_check": old_check,
                "new_check_present": best[5],
            }
        )
    )


@torch.inference_mode()
def submit(device, batch):
    config = json.loads((ROOT / "selection.json").read_text())
    model_old = None
    model_new = None
    model_teacher = None
    adapter = None
    if config["variant"] in ("old-calibrated", "ensemble"):
        model_old = mobile(ROOT / "transfer.pt", device)
    if config["variant"] in (
        "strong",
        "ensemble",
        "adapter-ensemble",
        "light-adapter-ensemble",
    ):
        model_new = mobile(ROOT / "strong-mobile.pt", device)
    if "adapter" in config["variant"]:
        from refine import Adapter

        model_teacher = teacher(device)
        adapter = Adapter().to(device, memory_format=torch.channels_last).eval()
        adapter.load_state_dict(
            torch.load(ROOT / "strong-adapter.pt", map_location="cpu")["state"]
        )
    paths = test_paths()
    names = sorted(paths)
    destination = ROOT / "better-submission.csv"
    with destination.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        for offset in range(0, len(names), batch):
            keys = names[offset : offset + batch]
            frames, sizes = zip(*(rgb(paths[key]) for key in keys))
            frames = torch.from_numpy(np.stack(frames)).to(device)
            old = (
                predict(model_old, normalized(frames, device, 288), "transfer")
                if model_old
                else None
            )
            new = (
                predict(model_new, normalized(frames, device, 256), "transfer")
                if model_new
                else None
            )
            if model_teacher is not None:
                maps = teacher_maps(
                    model_teacher,
                    normalized(frames, device, TEACHER_SCALE),
                    True,
                    TEACHER_SIZE,
                )
                light = config["variant"].startswith("light")
                adapted = adapter(maps, frames, 0.35 if light else 1.0).softmax(1)
                if new is not None:
                    weight = 0.78 if light else 0.60
                    probs = (
                        weight
                        * F.interpolate(
                            adapted,
                            new.shape[-2:],
                            mode="bilinear",
                            align_corners=False,
                        )
                        + (1 - weight) * new
                    )
                else:
                    probs = adapted
            elif old is not None and new is not None:
                probs = (
                    0.28
                    * F.interpolate(
                        old, new.shape[-2:], mode="bilinear", align_corners=False
                    )
                    + 0.72 * new
                )
            else:
                probs = old if old is not None else new
            probs = probs.cpu()
            reduced = F.interpolate(
                probs, (VAL_SIZE, VAL_SIZE), mode="bilinear", align_corners=False
            ).numpy()
            for key, low_res, native, (width, height) in zip(
                keys, reduced, probs, sizes
            ):
                full = F.interpolate(
                    native[None, 1:],
                    (height, width),
                    mode="bilinear",
                    align_corners=False,
                )[0].numpy()
                winning_small = low_res[1:].argmax(0)
                winning_full = full.argmax(0)
                for i, (cls, (pixel, peak, area)) in enumerate(
                    zip(CLASSES[1:], config["settings"])
                ):
                    small = low_res[i + 1]
                    keep = (
                        small.max() >= peak
                        and np.count_nonzero((small >= pixel) & (winning_small == i))
                        >= area
                    )
                    value = (
                        (rle((full[i] >= pixel) & (winning_full == i)) or "-")
                        if keep
                        else "-"
                    )
                    writer.writerow((f"{key[:-4]}_{cls}", value))
    verify(destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["teacher", "fit", "select", "submit"])
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=6)
    opts = parser.parse_args()
    torch.set_num_threads(8)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if opts.command == "teacher":
        cache_teacher(device, opts.batch)
    elif opts.command == "fit":
        fit(device, opts.epochs, opts.batch)
    elif opts.command == "select":
        select(device, opts.batch)
    else:
        submit(device, opts.batch)


if __name__ == "__main__":
    main()
