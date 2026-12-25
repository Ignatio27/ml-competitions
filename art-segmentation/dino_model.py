import argparse
import csv
import json
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from strong import (
    C,
    CLASSES,
    HEADER,
    ROOT,
    TABLE,
    VAL_SIZE,
    artist_splits,
    cross_score,
    curve_data,
    frame_data,
    measure,
    mobile,
    teacher,
    teacher_maps,
)
from transfer import normalized, predict, rgb, rle, test_paths, verify

DINO = ROOT / "dino"
SCALE = 280
WIDTH = 512
PATCH = 14


def up(value, size):
    return F.interpolate(value, (size, size), mode="bilinear", align_corners=False)


class VOCHead(nn.Module):
    def __init__(self, dimensions, name):
        super().__init__()
        self.bn = nn.BatchNorm2d(dimensions)
        self.conv_seg = nn.Conv2d(dimensions, 21, 1)
        weights = torch.load(
            DINO / f"dinov2_vits14_voc2012_{name}_head.pth",
            map_location="cpu",
            weights_only=True,
        )["state_dict"]
        self.load_state_dict(
            {key.removeprefix("decode_head."): value for key, value in weights.items()}
        )

    def forward(self, features):
        return self.conv_seg(self.bn(features)).softmax(1)


class DinoFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        sys.path.insert(0, str(DINO / "dinov2-main"))
        from dinov2.hub.backbones import dinov2_vits14

        self.encoder = dinov2_vits14(pretrained=False)
        weights = torch.load(
            DINO / "dinov2_vits14_pretrain.pth", map_location="cpu", weights_only=True
        )
        self.encoder.load_state_dict(weights)
        self.linear = VOCHead(384, "linear")
        self.multiscale = VOCHead(1536, "ms")
        rng = torch.Generator().manual_seed(472)
        projection, _ = torch.linalg.qr(torch.randn(384, 128, generator=rng))
        self.register_buffer("projection", projection.T[:, :, None, None].contiguous())

    def forward(self, frames):
        maps = self.encoder.get_intermediate_layers(
            frames, n=[8, 9, 10, 11], reshape=True
        )
        probs = 0.35 * self.linear(maps[-1]) + 0.65 * self.multiscale(
            torch.cat(maps, 1)
        )
        voc = probs[:, CLASSES]
        extra = [i for i in range(1, 21) if i not in CLASSES]
        voc[:, 0] += probs[:, extra].sum(1)
        features = torch.cat([F.conv2d(maps[0], self.projection), maps[-1]], 1)
        return features, voc


@torch.inference_mode()
def cache(device, batch):
    x, _, _ = frame_data()
    net = DinoFeatures().to(device).eval()
    side = SCALE // PATCH
    f_path = DINO / "features.tmp.npy"
    q_path = DINO / "voc.tmp.npy"
    f = np.lib.format.open_memmap(
        f_path, mode="w+", dtype=np.float16, shape=(len(x), WIDTH, side, side)
    )
    q = np.lib.format.open_memmap(
        q_path, mode="w+", dtype=np.float16, shape=(len(x), C, side, side)
    )
    started = time.monotonic()
    for off in range(0, len(x), batch):
        data = torch.from_numpy(np.array(x[off : off + batch]))
        feature, voc = net(normalized(data, device, SCALE))
        f[off : off + len(data)] = feature.half().cpu().numpy()
        q[off : off + len(data)] = voc.half().cpu().numpy()
        if not off or off % (batch * 24) == 0:
            print(
                f"DINO features {off + len(data)}/{len(x)}, {time.monotonic() - started:.1f}s"
            )
    f.flush()
    q.flush()
    f_path.replace(DINO / "features.npy")
    q_path.replace(DINO / "voc.npy")


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.semantic = nn.Sequential(
            nn.Conv2d(WIDTH, 112, 1),
            nn.GroupNorm(8, 112),
            nn.GELU(),
            nn.Dropout2d(0.08),
            nn.Conv2d(112, 80, 3, padding=1),
            nn.GroupNorm(8, 80),
            nn.GELU(),
        )
        self.rgb = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.GELU())
        self.details = nn.Sequential(
            nn.Conv2d(80 + 16 + C, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, C, 1),
        )
        nn.init.zeros_(self.details[-1].weight)
        nn.init.zeros_(self.details[-1].bias)

    def forward(self, features, voc, frames, strength=1.0):
        size = 56
        soft = up(voc, size).clamp_min(0.00005).log()
        semantic = up(self.semantic(features), size)
        rgb = up(frames.float().permute(0, 3, 1, 2).div(127.5).sub(1), size)
        detail = self.details(torch.cat([semantic, self.rgb(rgb), soft * 0.18], 1))
        return soft * 0.80 + 3.7 * strength * detail.tanh()


@torch.inference_mode()
def cached_predictions(decoder, features, voc, frames, val, device, batch):
    result = []
    decoder.eval()
    for off in range(0, len(val), batch):
        ids = val[off : off + batch]
        feats = torch.from_numpy(features[ids]).to(device, torch.float32)
        guidance = torch.from_numpy(voc[ids]).to(device, torch.float32)
        image = torch.from_numpy(frames[ids]).to(device)
        prediction = decoder(feats, guidance, image).softmax(1)
        result.append(up(prediction, VAL_SIZE).half().cpu().numpy())
    return np.concatenate(result)


def fit(device, epochs, batch):
    torch.manual_seed(21287)
    rng = np.random.default_rng(21287)
    x, y, val = frame_data()
    train = np.setdiff1d(np.arange(len(x)), val)
    feature = np.load(DINO / "features.npy", mmap_mode="r")
    voc = np.load(DINO / "voc.npy", mmap_mode="r")
    mentor = np.load(ROOT / "teacher-train.npy", mmap_mode="r")
    gpu_features = torch.from_numpy(np.load(DINO / "features.npy")).to(device)
    gpu_voc = torch.from_numpy(np.load(DINO / "voc.npy")).to(device)
    gpu_x = torch.from_numpy(np.array(x)).to(device)
    gpu_y = torch.from_numpy(np.array(y)[:, 1::2, 1::2].copy()).to(device)
    gpu_mentor = torch.from_numpy(np.array(mentor)).to(device)
    net = Decoder().to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0012, weight_decay=0.0012)
    steps = (len(train) + batch - 1) // batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.0012, total_steps=epochs * steps, pct_start=0.16
    )
    counts = np.bincount(y[train].reshape(-1), minlength=C)[:C]
    weights = torch.from_numpy(
        (np.median(counts[counts > 0]) / np.maximum(counts, 1)) ** 0.16
    )
    weights = weights.to(device, torch.float32).clamp(0.55, 2.1)
    splits = artist_splits(val)
    best = 0.0
    for epoch in range(1, epochs + 1):
        start = time.monotonic()
        net.train()
        for step, ids in enumerate(np.array_split(rng.permutation(train), steps), 1):
            idx = torch.from_numpy(ids).to(device)
            feats = gpu_features.index_select(0, idx).float()
            guide = gpu_voc.index_select(0, idx).float()
            frames = gpu_x.index_select(0, idx)
            target = gpu_y.index_select(0, idx).long()
            other = gpu_mentor.index_select(0, idx).float()
            if rng.random() < 0.5:
                feats, guide, frames, target, other = [
                    tensor.flip((-1,))
                    for tensor in (feats, guide, frames, target, other)
                ]
            logits = net(feats, guide, frames)
            voc_target = up(guide, 56)
            teacher_target = 0.60 * voc_target + 0.40 * other
            fg = teacher_target[:, 1:].max(1).values
            different = (teacher_target.argmax(1) != target) & (fg > 0.73)
            weight = (1 - 0.58 * different.float()) * (
                1 - 0.94 * teacher_target[:, TABLE]
            )
            ce = F.cross_entropy(logits, target, weight=weights, reduction="none")
            kl = -(teacher_target * logits.log_softmax(1)).sum(1)
            probs = logits.softmax(1)
            one_hot = F.one_hot(target, C).permute(0, 3, 1, 2)
            mass = one_hot.sum((0, 2, 3))[1:]
            inter = (one_hot * probs).sum((0, 2, 3))[1:]
            dice = (2 * inter + 1) / (mass + probs.sum((0, 2, 3))[1:] + 1)
            present = (mass > 0).float()
            loss = (ce * weight).mean() + ((0.24 + fg * 0.85) * kl).mean()
            loss = loss + 0.17 * ((1 - dice) * present).sum() / present.sum().clamp_min(
                1
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
            if step == 1 and epoch == 1:
                print(f"First DINO decoder step: {loss.item():.4f}")
        if epoch in (1, 2, epochs) or epoch % 2 == 0:
            prob = cached_predictions(net, feature, voc, x, val, device, batch)
            score, _ = cross_score(prob, y[val], splits[:2], "global")
            print(
                f"DINO epoch {epoch}/{epochs}: Dice {score}, {time.monotonic() - start:.1f}s"
            )
            if score[0] > best:
                best = score[0]
                torch.save(
                    {"state": net.state_dict(), "epoch": epoch}, DINO / "decoder.pt"
                )


def load_decoder(device):
    net = Decoder().to(device, memory_format=torch.channels_last)
    net.load_state_dict(
        torch.load(DINO / "decoder.pt", map_location="cpu", weights_only=True)["state"]
    )
    return net.eval()


@torch.inference_mode()
def dino_at_scale(encoder, net, frames, device, scale):
    inputs = normalized(frames, device, scale)
    features, guide = encoder(torch.cat((inputs, inputs.flip((-1,)))))
    rgb = torch.cat((frames, frames.flip((2,))))
    logits = net(features, guide, rgb)
    a, b = logits.chunk(2)
    return ((a + b.flip((-1,))) * 0.5).softmax(1)


def combine(semantics, objects, ratio, gated=False):
    # Object masks provide supplemental evidence where the detector has support.
    # At low detector confidence the residual version preserves semantic structure.
    if gated:
        positive = np.maximum(objects[:, 1:] - np.float16(0.17), 0)
        result = semantics.copy()
        result[:, 1:] += ratio * positive
        result[:, 0] = np.maximum(0, result[:, 0] - ratio * positive.max(1))
        return result
    return ((1 - ratio) * semantics + ratio * objects).astype(np.float16)


def compare(device, batch):
    from refine import Adapter, adapter_probs
    from strong import predict_val

    x, y, val = frame_data()
    truth = y[val]
    splits = artist_splits(val)
    net = load_decoder(device)
    encoder = DinoFeatures().to(device).eval()
    prior_config = json.loads((ROOT / "selection.json").read_text())
    prior_fast = mobile(ROOT / "strong-mobile.pt", device)
    adapter = Adapter().to(device, memory_format=torch.channels_last)
    adapter.load_state_dict(
        torch.load(ROOT / "strong-adapter.pt", map_location="cpu")["state"]
    )
    deep = adapter_probs(
        adapter, x, np.load(ROOT / "teacher-val.npy"), val, batch, device
    )
    fast = predict_val(prior_fast, x, val, device, batch, 256)
    prior_probs = (0.6 * deep + 0.4 * fast).astype(np.float16)
    old = [
        measure(prior_probs[~part], truth[~part], prior_config["settings"])
        for part in splits
    ]
    benchmark = np.mean(old, axis=0).tolist()
    print("Kaggle 0.91 submission on these local check groups:", benchmark)
    predictions = {}
    for scale in (280, 392):
        outputs = []
        for off in range(0, len(val), batch):
            idx = val[off : off + batch]
            frames = torch.from_numpy(x[idx]).to(device)
            out = dino_at_scale(encoder, net, frames, device, scale)
            outputs.append(up(out, VAL_SIZE).half().cpu().numpy())
        predictions[scale] = np.concatenate(outputs)
        print("DINO validation inference size", scale, "done")
    both = (0.45 * predictions[280] + 0.55 * predictions[392]).astype(np.float16)
    options = [
        ("dino280", predictions[280]),
        ("dino392", predictions[392]),
        ("dino-multiscale", both),
        ("fusion", (0.65 * both + 0.35 * prior_probs).astype(np.float16)),
        ("prior-plus-dino", (0.33 * both + 0.67 * prior_probs).astype(np.float16)),
    ]
    detector_path = ROOT / "detector" / "val.npy"
    if detector_path.is_file():
        objects = np.load(detector_path)
        options.extend(
            [
                ("object-prior", combine(prior_probs, objects, 0.26)),
                ("object-dino", combine(both, objects, 0.26)),
                (
                    "object-fusion",
                    combine(
                        (0.48 * both + 0.52 * prior_probs).astype(np.float16),
                        objects,
                        0.32,
                    ),
                ),
                (
                    "object-gated",
                    combine(
                        (0.48 * both + 0.52 * prior_probs).astype(np.float16),
                        objects,
                        0.28,
                        True,
                    ),
                ),
            ]
        )
    best = None
    for name, probs in options:
        data = curve_data(probs, truth)
        for mode in ("global", "class"):
            score, settings = cross_score(probs, truth, splits, mode, data)
            print(name, mode, "cross-calibrated", score)
            if best is None or score[0] > best["dice"]:
                best = {
                    "dice": score[0],
                    "present_dice": score[1],
                    "variant": name,
                    "mode": mode,
                    "settings": settings,
                    "baseline": benchmark,
                }
    print("Chosen DINO variant:", best)
    (DINO / "selected.json").write_text(json.dumps(best))


@torch.inference_mode()
def export(device, batch):
    from refine import Adapter

    config = json.loads((DINO / "selected.json").read_text())
    variant = config["variant"]
    encoder = DinoFeatures().to(device).eval()
    net = load_decoder(device)
    use_prior = variant in (
        "fusion",
        "prior-plus-dino",
        "object-prior",
        "object-fusion",
        "object-gated",
    )
    use_objects = variant.startswith("object-")
    if use_prior:
        deep = teacher(device)
        fast = mobile(ROOT / "strong-mobile.pt", device)
        adapter = Adapter().to(device, memory_format=torch.channels_last).eval()
        adapter.load_state_dict(
            torch.load(ROOT / "strong-adapter.pt", map_location="cpu")["state"]
        )
    paths = test_paths()
    names = sorted(paths)
    if use_objects:
        from detector import load_detector

        detector = load_detector()
    destination = DINO / "submission.csv"
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        for off in range(0, len(names), batch):
            keys = names[off : off + batch]
            values, sizes = zip(*(rgb(paths[k]) for k in keys))
            frames = torch.from_numpy(np.stack(values)).to(device)
            if variant == "object-prior":
                p = None
            elif variant in ("dino280", "dino392"):
                p = dino_at_scale(encoder, net, frames, device, int(variant[4:]))
            else:
                p = 0.45 * dino_at_scale(
                    encoder, net, frames, device, 280
                ) + 0.55 * dino_at_scale(encoder, net, frames, device, 392)
            if use_prior:
                a = adapter(
                    teacher_maps(deep, normalized(frames, device, 320), True, 56),
                    frames,
                ).softmax(1)
                b = predict(fast, normalized(frames, device, 256), "transfer")
                prior = 0.60 * up(a, VAL_SIZE) + 0.40 * up(b, VAL_SIZE)
                weight = {
                    "fusion": 0.65,
                    "prior-plus-dino": 0.33,
                    "object-fusion": 0.48,
                    "object-gated": 0.48,
                }.get(variant, 0)
                p = weight * up(p, VAL_SIZE) + (1 - weight) * prior if weight else prior
            p = p.cpu()
            if use_objects:
                from detector import detect

                objects = (
                    detect(detector, [paths[key] for key in keys], device)
                    .half()
                    .numpy()
                )
                ratio = {
                    "object-prior": 0.26,
                    "object-dino": 0.26,
                    "object-fusion": 0.32,
                    "object-gated": 0.28,
                }[variant]
                p = torch.from_numpy(
                    combine(
                        up(p, VAL_SIZE).half().numpy(),
                        objects,
                        ratio,
                        variant == "object-gated",
                    )
                ).float()
            reduced = up(p, VAL_SIZE).numpy()
            for key, small, raw, (w, h) in zip(keys, reduced, p, sizes):
                full = F.interpolate(
                    raw[None, 1:], (h, w), mode="bilinear", align_corners=False
                )[0].numpy()
                winner_low = small[1:].argmax(0)
                winner_full = full.argmax(0)
                for index, (cls, (pixel, peak, area)) in enumerate(
                    zip(CLASSES[1:], config["settings"])
                ):
                    slab = small[index + 1]
                    eligible = (
                        slab.max() >= peak
                        and np.count_nonzero((slab >= pixel) & (winner_low == index))
                        >= area
                    )
                    encoded = (
                        rle((full[index] >= pixel) & (winner_full == index))
                        if eligible
                        else ""
                    )
                    writer.writerow((f"{key[:-4]}_{cls}", encoded or "-"))
            if off % (batch * 24) == 0:
                print(f"DINO test {off + len(keys)}/{len(names)}")
    verify(destination)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["cache", "fit", "compare", "export"])
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--epochs", type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(8)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if args.command == "cache":
        cache(device, args.batch)
    elif args.command == "fit":
        fit(device, args.epochs, args.batch)
    elif args.command == "compare":
        compare(device, args.batch)
    else:
        export(device, args.batch)


if __name__ == "__main__":
    main()
