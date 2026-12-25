import argparse
import time
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile
from zlib import error as ZipDecodeError

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from train import map_at_3, rank

HERE = Path(__file__).parent


def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def read_inputs(archive):
    with ZipFile(archive) as z:
        train = pd.read_csv(z.open("train.csv"))
        test = pd.read_csv(z.open("test.csv"))
    genres = train.columns[4:]
    return pd.concat([train, test], ignore_index=True), train[genres].to_numpy(), genres


def metadata(data, training, modality):
    year = data.Year.to_numpy()
    year_features = np.exp(-0.5 * ((year[:, None] - np.arange(1920, 2006, 7)) / 8) ** 2)
    features = [year_features]
    if modality not in {"deit", "dino"}:
        posters = np.load(HERE / "poster.npy")
        mean = np.nanmean(posters[training], axis=0)
        sd = np.nanstd(posters[training], axis=0).clip(0.0001)
        visual = np.nan_to_num((posters - mean) / sd).clip(-4, 4)
        visual_cut = np.r_[0:3, 3:15, 50:62, 97:109, 144:156]
        features.append(0.5 * visual[:, visual_cut])
    return torch.from_numpy(np.column_stack(features).astype(np.float32))


class GenreHead(nn.Module):
    def __init__(self, width, meta_width, outcomes):
        super().__init__()
        self.meta = nn.Sequential(
            nn.Linear(meta_width, 48), nn.GELU(), nn.Dropout(0.22)
        )
        self.body = nn.Sequential(
            nn.LayerNorm(width),
            nn.Dropout(0.15),
            nn.Linear(width, 256),
            nn.GELU(),
            nn.Dropout(0.24),
        )
        self.classifier = nn.Linear(304, outcomes)

    def forward(self, features, meta):
        return self.classifier(torch.cat([self.body(features), self.meta(meta)], 1))


class TextEncoder(nn.Module):
    def __init__(self, model_name, meta_width, outcomes, train_layers):
        super().__init__()
        location = HERE / "weights" / model_name
        self.backbone = AutoModel.from_pretrained(
            location, local_files_only=True, attn_implementation="eager"
        )
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        for layer in self.backbone.encoder.layer[-train_layers:]:
            for p in layer.parameters():
                p.requires_grad_(True)
        self.head = GenreHead(
            2 * self.backbone.config.hidden_size, meta_width, outcomes
        )

    def forward(self, inputs, meta):
        ids, mask = inputs
        hidden = self.backbone(input_ids=ids, attention_mask=mask).last_hidden_state
        average = (hidden * mask.unsqueeze(2)).sum(1) / mask.sum(1, keepdim=True).clamp(
            min=1
        )
        features = torch.cat([hidden[:, 0], average], 1)
        return self.head(features, meta)


class ImageEncoder(nn.Module):
    def __init__(self, name, meta_width, outcomes, train_layers):
        super().__init__()
        import timm
        from safetensors.torch import load_file

        if name == "dino":
            self.backbone = timm.create_model(
                "vit_small_patch14_dinov2",
                pretrained=False,
                img_size=518,
                num_classes=0,
            )
            self.backbone.load_state_dict(
                load_file(str(HERE / "weights/dino/model.safetensors")), strict=True
            )
            self.backbone.set_input_size(img_size=(140, 112))
        else:
            self.backbone = timm.create_model(
                "deit_tiny_patch16_224", pretrained=False, img_size=224
            )
            self.backbone.load_state_dict(
                load_file(str(HERE / "weights/deit/model.safetensors")), strict=True
            )
            self.backbone.set_input_size(img_size=(144, 112))
        self.backbone.reset_classifier(0)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        for layer in self.backbone.blocks[-train_layers:]:
            for p in layer.parameters():
                p.requires_grad_(True)
        self.head = GenreHead(2 * self.backbone.num_features, meta_width, outcomes)

    def forward(self, inputs, meta):
        hidden = self.backbone.forward_features(inputs)
        features = torch.cat([hidden[:, 0], hidden[:, 1:].mean(1)], 1)
        return self.head(features, meta)


def text_inputs(name, descriptions, length):
    tokenizer = AutoTokenizer.from_pretrained(
        HERE / "weights" / name, local_files_only=True
    )
    corpus = (
        ["passage: " + desc for desc in descriptions] if name == "e5" else descriptions
    )
    encoded = tokenizer(
        corpus,
        padding="max_length",
        truncation=True,
        max_length=length,
        return_tensors="pt",
        return_token_type_ids=False,
    )
    return encoded["input_ids"], encoded["attention_mask"]


def image_inputs(archive, ids):
    file = HERE / "raw_img_deit_v3.npy"
    if file.exists():
        return torch.from_numpy(np.load(file))
    from concurrent.futures import ThreadPoolExecutor

    with ZipFile(archive) as z:

        def read(movie_id):
            try:
                with Image.open(
                    BytesIO(z.read(f"posters/posters/{movie_id}.jpg"))
                ) as image:
                    image = image.convert("RGB").resize(
                        (112, 144), Image.Resampling.BICUBIC
                    )
                    return np.asarray(image).transpose(2, 0, 1)
            except (OSError, BadZipFile, ZipDecodeError, KeyError):
                return np.broadcast_to(
                    np.array([124, 116, 104], dtype=np.uint8)[:, None, None],
                    (3, 144, 112),
                )

        with ThreadPoolExecutor(max_workers=5) as pool:
            array = np.stack(list(pool.map(read, ids)))
    np.save(file, array)
    return torch.from_numpy(array)


def outcome_data(y, training, n_pairs):
    left, right = np.triu_indices(y.shape[1], 1)
    pairs = (y[:, left] * y[:, right]).astype(np.float32)
    common = np.argsort(-pairs[training].sum(0), kind="stable")[:n_pairs]
    targets = torch.from_numpy(
        np.column_stack([y, pairs[:, common]]).astype(np.float32)
    )
    return targets, common


def batches(rows, batch_size):
    for offset in range(0, len(rows), batch_size):
        yield rows[offset : offset + batch_size]


def run(options, dev, data, y, train_rows, target_rows):
    seed_all(options.seed + options.job_seed)
    train_rng = np.random.default_rng(options.seed + options.job_seed)
    meta = metadata(data, train_rows, options.model)
    labels, selected_pairs = outcome_data(y, train_rows, 65)
    class_count = y.shape[1]
    weights = torch.from_numpy((1 / np.minimum(y.sum(1), 3)).astype(np.float32))
    train_weight_mean = weights[train_rows].mean().item()
    if options.model in {"deit", "dino"}:
        data_inputs = image_inputs(options.archive, data.Id)
        model = ImageEncoder(
            options.model, meta.shape[1], labels.shape[1], options.layers
        ).to(dev)
    else:
        data_inputs = text_inputs(
            options.model, data.Description.tolist(), options.length
        )
        model = TextEncoder(
            options.model, meta.shape[1], labels.shape[1], options.layers
        ).to(dev)
    print(
        f"Ready {options.model} on {dev}, {len(train_rows)} train, {len(target_rows)} prediction rows",
        flush=True,
    )

    def fetch(rows, aug):
        if isinstance(data_inputs, tuple):
            ids, mask = (val[rows].to(dev) for val in data_inputs)
            end = min(ids.shape[1], 8 * ((int(mask.sum(1).max().item()) + 7) // 8))
            return ids[:, :end], mask[:, :end]
        images = data_inputs[rows].to(dev).float().div_(255)
        if options.model == "dino":
            images = F.interpolate(
                images, size=(140, 112), mode="bilinear", align_corners=False
            )
        if aug and train_rng.random() < 0.35:
            images = torch.roll(
                images,
                (int(train_rng.integers(-4, 5)), int(train_rng.integers(-3, 4))),
                dims=(-2, -1),
            )
        shift = images.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        scale = images.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        return (images - shift) / scale

    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for p in model.backbone.parameters() if p.requires_grad],
                "lr": options.lr,
            },
            {"params": model.head.parameters(), "lr": options.head_lr},
        ],
        weight_decay=0.015,
    )
    n_steps = int(np.ceil(len(train_rows) / options.batch)) * options.epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            min(1.0, (step + 1) / max(1, int(n_steps * 0.065)))
            * (0.28 + 0.72 * (1 + np.cos(np.pi * min(1, step / n_steps))) / 2)
        ),
    )
    history = []
    for epoch in range(options.epochs):
        start = time.monotonic()
        model.train()
        losses = []
        for rows in batches(train_rng.permutation(train_rows), options.batch):
            optimizer.zero_grad(set_to_none=True)
            logits = model(fetch(rows, True), meta[rows].to(dev))
            values = labels[rows].to(dev)
            bce = F.binary_cross_entropy_with_logits(logits, values, reduction="none")
            univariate = bce[:, :class_count].mean(1)
            bivariate = bce[:, class_count:].mean(1)
            loss = (
                (univariate + 0.42 * bivariate) * weights[rows].to(dev)
            ).mean() / train_weight_mean
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()
            scheduler.step()
            losses.append(loss.detach())
        model.eval()
        parts = []
        with torch.no_grad():
            for rows in batches(target_rows, options.batch * 2):
                logits = model(fetch(rows, False), meta[rows].to(dev))
                parts.append(logits.sigmoid().cpu().numpy() * train_weight_mean)
        output = np.concatenate(parts)
        assert np.isfinite(output).all()
        history.append(output)
        loss_avg = torch.stack(losses).mean().item()
        summary = f"{options.model} epoch {epoch + 1} loss={loss_avg:.4f} time={time.monotonic() - start:.0f}s"
        if not options.full:
            pair = np.zeros(
                (len(output), class_count * (class_count - 1) // 2), dtype=np.float32
            )
            pair[:, selected_pairs] = output[:, class_count:]
            score = map_at_3(y[target_rows], rank(output[:, :class_count], pair, 1.0))
            summary += f" MAP@3={score:.6f}"
        print(summary, flush=True)
        np.savez(
            options.output,
            outputs=np.stack(history),
            pairs=selected_pairs,
            rows=target_rows,
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--model", choices=["rubert", "e5", "deit", "dino"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--length", type=int, default=152)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--head-lr", type=float, default=8e-4)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--job-seed", type=int, default=0)
    p.add_argument("--full", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    options = p.parse_args()
    torch.set_num_threads(options.threads)
    torch.set_num_interop_threads(1)
    device = torch.device(
        "mps" if torch.backends.mps.is_available() and not options.cpu else "cpu"
    )
    data, y, _ = read_inputs(options.archive)
    if options.full:
        train_rows, target_rows = np.arange(len(y)), np.arange(len(y), len(data))
    else:
        train_rows, target_rows = train_test_split(
            np.arange(len(y)),
            test_size=0.2,
            random_state=options.seed,
            stratify=y.sum(1),
        )
    run(options, device, data, y, train_rows, target_rows)


if __name__ == "__main__":
    main()
