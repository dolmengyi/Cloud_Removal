"""Visualize the specific test-set image (index 33) identified by
debug_gate_holes.py as a persistently 'stuck' case -- gate stays closed on
~60-99% of its cloud pixels across epoch10 through epoch90, unlike other
heavy-cloud images which recover normally. What does this image actually
look like, and why might the gate be refusing to open there?
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from modules.smile_data import DATASET_ROOT, SmileDataset

MODEL_KWARGS = dict(sar_channels=2, hsi_channels=6, feat_channels=32, encoder_depth=2, aca_layers=16, alpha=0.1, return_decomposition=True)
MODULE_PATH = "modules.model.ACA_Net_DecompOcclusionGateSharedRawSmile"
IMG_IDX = 33
OUT_PNG = "artifacts/debug_image33_stuck_hole.png"


def normalize(x):
    x = x - x.min()
    m = x.max()
    return (x / m) if m > 0 else x


def main() -> None:
    import importlib

    mod = importlib.import_module(MODULE_PATH)
    dataset = SmileDataset(dataset_root=DATASET_ROOT, split="test", training=False, seed=0, epoch=0, crop_size=None, random_flip=False, random_rot90=False, max_samples=IMG_IDX + 1)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    item = None
    for i, b in enumerate(loader):
        if i == IMG_IDX:
            item = b
            break
    sar, cloudy, target = item["sar"], item["cloudy"], item["target"]

    model = mod.NEW_ACA_Net(**MODEL_KWARGS)
    ckpt = torch.load("artifacts/decomp_occlusion_gate_shared_raw_smile_stage1/best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"checkpoint epoch={ckpt.get('epoch')}")

    with torch.no_grad():
        out = model(sar, cloudy)

    cloudy_rgb = cloudy[0, [2, 1, 0]].permute(1, 2, 0).clamp(0, 1).numpy()
    target_rgb = target[0, [2, 1, 0]].permute(1, 2, 0).clamp(0, 1).numpy()
    pred_rgb = out["prediction"][0, [2, 1, 0]].permute(1, 2, 0).clamp(0, 1).numpy()
    gate_map = out["gate"][0, 0].numpy()
    occ_map = out["occlusion_feat"][0].mean(0).numpy()
    sar_map = sar[0].mean(0).numpy()
    hsi_feat_map = out["hsi_feat"][0].mean(0).numpy()
    diff = (cloudy - target).mean(dim=1)[0]
    mag = diff.abs()
    norm = (mag / mag.max().clamp_min(1e-6)).numpy()

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    panels = [
        ("Cloudy RGB", cloudy_rgb, None),
        ("Prediction RGB", pred_rgb, None),
        ("Target RGB", target_rgb, None),
        ("cloud significance (|diff| norm)", norm, "magma"),
        ("SAR mean", sar_map, "gray"),
        ("HSI Feat mean", hsi_feat_map, "gray"),
        ("Occlusion Feat mean", occ_map, "gray"),
        (f"Gate\nmean={gate_map.mean():.4f} min={gate_map.min():.4f} max={gate_map.max():.4f}", gate_map, "viridis"),
    ]
    for ax, (title, arr, cmap) in zip(axes.flat, panels):
        im = ax.imshow(arr, cmap=cmap)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=120)
    print(f"saved -> {OUT_PNG}")


if __name__ == "__main__":
    main()
