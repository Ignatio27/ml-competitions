import json

import numpy as np
import torch
from torch.nn import functional as F

from train import CHANNELS, DATA, ROOT, UNet, normalize, predict


def mean_iou(y, prediction):
    matrix = np.bincount(y * CHANNELS + prediction, minlength=CHANNELS**2).reshape(
        CHANNELS, CHANNELS
    )
    true_positive = matrix.diagonal()
    union = matrix.sum(0) + matrix.sum(1) - true_positive
    classes = matrix.sum(1)[1:] > 0
    return (true_positive[1:][classes] / union[1:][classes]).mean()


@torch.inference_mode()
def score_inputs(device, images, model, weights):
    model.load_state_dict(weights)
    model.eval()
    result = []
    for batch in images.split(48):
        y = predict(model, normalize(batch, device))
        y = F.interpolate(y, (72, 72), mode="bilinear", align_corners=False)
        result.append(y.permute(0, 2, 3, 1).cpu().numpy().astype(np.float16))
    return np.concatenate(result)


def adjust(logits, truth, initial):
    offset = initial.copy()
    score = mean_iou(truth, (logits + offset).argmax(1))
    for _ in range(2):
        for cls in range(1, CHANNELS):
            values = logits + offset
            current = values[:, cls].copy()
            values[:, cls] = -np.inf
            best_else = values.argmax(1)
            margin = current - values[np.arange(len(values)), best_else]
            delta = 0
            for candidate in (-1.0, -0.5, 0.5, 1.0):
                if abs(offset[cls] + candidate) > 1.5:
                    continue
                pred = np.where(margin + candidate > 0, cls, best_else)
                gain = mean_iou(truth, pred) - score
                if gain > 0.0003:
                    score += gain
                    delta = candidate
            offset[cls] += delta
    return offset


def main():
    torch.set_num_threads(8)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    val = np.load(ROOT / "validation.npy")
    images = torch.from_numpy(np.load(ROOT / "images.npy", mmap_mode="r")[val])
    truth = np.load(ROOT / "masks.npy", mmap_mode="r")[val, 1::2, 1::2].astype(np.int32)
    model = UNet().to(device=device, memory_format=torch.channels_last)
    candidates = []
    labels = sorted((DATA / "train_labels").rglob("*.png"))
    artist = [labels[i].relative_to(DATA / "train_labels").parts[:2] for i in val]
    artists = sorted(set(artist))
    check_set = set(artists[::2])
    check = np.array([a in check_set for a in artist])
    # Use a 3x stride through 72px masks to select calibration on a modest pixel sample.
    fit_y = truth[~check, ::3, ::3].reshape(-1)
    check_y = truth[check, ::2, ::2].reshape(-1)
    for checkpoint in (ROOT / "checkpoint.pt", ROOT / "balanced.pt"):
        if not checkpoint.is_file():
            continue
        saved = torch.load(checkpoint, map_location="cpu")
        logits = score_inputs(device, images, model, saved["state"])
        fit_x = logits[~check, ::3, ::3].reshape(-1, CHANNELS)
        check_x = logits[check, ::2, ::2].reshape(-1, CHANNELS)
        offset = np.zeros(CHANNELS, dtype=np.float32)
        offset[0] = saved["bias"]
        baseline = mean_iou(check_y, (check_x + offset).argmax(1))
        calibrated = adjust(fit_x, fit_y, offset)
        after = mean_iou(check_y, (check_x + calibrated).argmax(1))
        if after > baseline + 0.001:
            offset = calibrated
        all_pred = np.concatenate(
            [
                (chunk + offset).argmax(-1).reshape(-1)
                for chunk in np.array_split(logits, 12, axis=0)
            ]
        )
        combined = mean_iou(truth.reshape(-1), all_pred)
        print(
            f"{checkpoint.name}, epoch {saved['epoch']}: calibration check {baseline:.4f} => {after:.4f}; validation fg-mIoU at 72px {combined:.4f}"
        )
        candidates.append((combined, checkpoint.name, offset.tolist()))
    score, name, offset = max(candidates)
    (ROOT / "calibration.json").write_text(
        json.dumps({"score": float(score), "name": name, "offset": offset})
    )


if __name__ == "__main__":
    main()
