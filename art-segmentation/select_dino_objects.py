import json
import numpy as np
import torch

from dino_model import (
    DINO,
    VAL_SIZE,
    DinoFeatures,
    combine,
    dino_at_scale,
    load_decoder,
    up,
)
from strong import ROOT, artist_splits, cross_score, frame_data


@torch.inference_mode()
def main():
    torch.set_num_threads(8)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    images, masks, val = frame_data()
    encoder = DinoFeatures().to(device).eval()
    head = load_decoder(device)
    data = []
    for ids in np.array_split(val, (len(val) + 15) // 16):
        batch = torch.from_numpy(images[ids]).to(device)
        a = (
            up(dino_at_scale(encoder, head, batch, device, 280), VAL_SIZE)
            .half()
            .cpu()
            .numpy()
        )
        b = (
            up(dino_at_scale(encoder, head, batch, device, 392), VAL_SIZE)
            .half()
            .cpu()
            .numpy()
        )
        data.append((0.45 * a + 0.55 * b).astype(np.float16))
    probs = combine(np.concatenate(data), np.load(ROOT / "detector" / "val.npy"), 0.26)
    score, settings = cross_score(probs, masks[val], artist_splits(val), "class")
    path = DINO / "selected.json"
    old = json.loads(path.read_text())
    assert score[0] >= old["dice"] - 0.0001, (score, old["dice"])
    path.write_text(
        json.dumps(
            {
                "dice": score[0],
                "present_dice": score[1],
                "variant": "object-dino",
                "mode": "class",
                "settings": settings,
                "baseline": old["baseline"],
            }
        )
    )
    print("Selected alternative", path.read_text())


if __name__ == "__main__":
    main()
