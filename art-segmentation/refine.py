import argparse
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from strong import (
    C,
    ROOT,
    TABLE,
    TEACHER_SIZE,
    VAL_SIZE,
    artist_splits,
    cross_score,
    frame_data,
)


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.adjust = nn.Sequential(
            nn.Conv2d(C + 3, 40, 3, padding=1),
            nn.GroupNorm(5, 40),
            nn.SiLU(),
            nn.Conv2d(40, 48, 3, padding=2, dilation=2),
            nn.GroupNorm(6, 48),
            nn.SiLU(),
            nn.Conv2d(48, C, 1),
        )
        nn.init.zeros_(self.adjust[-1].weight)
        nn.init.zeros_(self.adjust[-1].bias)

    def forward(self, probabilities, images, amount=1.0):
        image_features = F.interpolate(
            images.float().permute(0, 3, 1, 2).div(127.5).sub(1),
            (TEACHER_SIZE, TEACHER_SIZE),
            mode="bilinear",
            align_corners=False,
        )
        logit = probabilities.clamp_min(1e-5).log()
        offsets = self.adjust(torch.cat((logit * 0.18, image_features), 1))
        return logit + (3 * amount) * offsets.tanh()


@torch.inference_mode()
def adapter_probs(model, all_images, source, indices, batch, device, amount=1.0):
    model.eval()
    parts = []
    for xi, qi in zip(
        np.array_split(indices, (len(indices) + batch - 1) // batch),
        np.array_split(np.arange(len(source)), (len(indices) + batch - 1) // batch),
    ):
        rgb = torch.from_numpy(all_images[xi]).to(device)
        p = torch.from_numpy(source[qi]).to(device, torch.float32)
        pred = model(p, rgb, amount).softmax(1)
        parts.append(
            F.interpolate(
                pred, (VAL_SIZE, VAL_SIZE), mode="bilinear", align_corners=False
            )
            .half()
            .cpu()
            .numpy()
        )
    return np.concatenate(parts)


def fit(device, epochs, batch):
    torch.manual_seed(30)
    rng = np.random.default_rng(30)
    frames, masks, validation = frame_data()
    train = np.setdiff1d(np.arange(len(frames)), validation)
    targets = np.load(ROOT / "teacher-train.npy", mmap_mode="r")
    check = np.load(ROOT / "teacher-val.npy")
    model = Adapter().to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0009, weight_decay=0.001)
    partitions = artist_splits(validation)
    best = 0
    for epoch in range(1, epochs + 1):
        model.train()
        started = time.monotonic()
        for ids in np.array_split(
            rng.permutation(train), (len(train) + batch - 1) // batch
        ):
            frame = torch.from_numpy(frames[ids]).to(device)
            p = torch.from_numpy(targets[ids]).to(device, torch.float32)
            truth = torch.from_numpy(masks[ids]).to(device, torch.long)[:, 1::2, 1::2]
            out = model(p, frame)
            ce = F.cross_entropy(out, truth, reduction="none")
            confident = p[:, 1:].max(1).values
            preserve = 0.08 + 0.65 * confident
            weak = (1 - 0.91 * p[:, TABLE]) * (
                1 - 0.48 * ((p.argmax(1) != truth) & (confident > 0.80)).float()
            )
            soft = -(p * out.log_softmax(1)).sum(1)
            loss = (ce * weak + preserve * soft).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch in (1, 2, epochs) or epoch % 2 == 0:
            probs = adapter_probs(model, frames, check, validation, batch, device)
            score, _ = cross_score(probs, masks[validation], partitions[:1], "global")
            print(
                f"DeepLab adapter epoch {epoch}/{epochs}: cross-calibrated {score}, {time.monotonic() - started:.1f}s"
            )
            if score[0] > best:
                best = score[0]
                torch.save(
                    {"state": model.state_dict(), "epoch": epoch},
                    ROOT / "strong-adapter.pt",
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(6)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    fit(device, args.epochs, args.batch)
