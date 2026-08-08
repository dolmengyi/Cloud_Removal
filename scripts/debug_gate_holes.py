"""Pooled severity-quantile analysis showed almost no fully-closed cloud
pixels globally (<1.3%), which doesn't match the visual 'holes' seen in
heavy-cloud examples (e.g. test_example_02: a big closed-gate blob inside an
otherwise-open cloud region). Hypothesis: holes are concentrated in a MINORITY
of images (likely ones with very large/opaque contiguous cloud cover, little
nearby clear context) rather than uniformly distributed by severity. This
computes PER-IMAGE stats (fraction of cloud pixels with gate<0.05, per-image
cloud coverage) to find which images have holes, then tracks those specific
images across checkpoints to see if the holes shrink with more training.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader

from modules.smile_data import DATASET_ROOT, SmileDataset

MODEL_KWARGS = dict(sar_channels=2, hsi_channels=6, feat_channels=32, encoder_depth=2, aca_layers=16, alpha=0.1, return_decomposition=True)
MODULE_PATH = "modules.model.ACA_Net_DecompOcclusionGateSharedRawSmile"
CHECKPOINTS = {
    10: "artifacts/decomp_occlusion_gate_shared_raw_smile_stage1/epoch-0010.pt",
    30: "artifacts/decomp_occlusion_gate_shared_raw_smile_stage1/epoch-0030.pt",
    50: "artifacts/decomp_occlusion_gate_shared_raw_smile_stage1/epoch-0050.pt",
    70: "artifacts/decomp_occlusion_gate_shared_raw_smile_stage1/epoch-0070.pt",
    85: "artifacts/decomp_occlusion_gate_shared_raw_smile_stage1/best.pt",
    90: "artifacts/decomp_occlusion_gate_shared_raw_smile_stage1/epoch-0090.pt",
}
N_IMAGES = 40


def build_images(n):
    dataset = SmileDataset(dataset_root=DATASET_ROOT, split="test", training=False, seed=0, epoch=0, crop_size=None, random_flip=False, random_rot90=False, max_samples=n)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    items = []
    for i, b in enumerate(loader):
        if i >= n:
            break
        items.append((b["sar"], b["cloudy"], b["target"]))
    return items


def per_image_stats(model, images):
    stats = []
    with torch.no_grad():
        for idx, (sar, cloudy, target) in enumerate(images):
            out = model(sar, cloudy)
            gate = out["gate"]
            diff = (cloudy - target).mean(dim=1, keepdim=True)
            mag = diff.abs()
            denom = mag.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
            norm = mag / denom
            is_cloud = (norm > 0.15) & (diff > 0)
            cloud_frac = is_cloud.float().mean().item()
            if is_cloud.sum() == 0:
                stats.append((idx, cloud_frac, 0.0, 0.0))
                continue
            cloud_gate = gate[is_cloud]
            hole_frac = (cloud_gate < 0.05).float().mean().item()
            stats.append((idx, cloud_frac, hole_frac, cloud_gate.mean().item()))
    return stats


def main() -> None:
    import importlib

    mod = importlib.import_module(MODULE_PATH)
    images = build_images(N_IMAGES)

    all_stats = {}
    for epoch, ckpt_path in CHECKPOINTS.items():
        model = mod.NEW_ACA_Net(**MODEL_KWARGS)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        model.eval()
        all_stats[epoch] = per_image_stats(model, images)

    ref_epoch = max(e for e in all_stats if e != 85) if 85 in all_stats else max(all_stats)
    ranked = sorted(all_stats[list(all_stats.keys())[-1]], key=lambda r: r[2], reverse=True)
    top_idx = [r[0] for r in ranked[:8] if r[1] > 0.05]

    print(f"top hole-affected images (by gate<0.05 fraction within cloud, at last checkpoint): {top_idx}\n")
    header = "img  cloud_frac  " + "  ".join(f"ep{e}_hole%/gate_mean" for e in sorted(all_stats))
    print(header)
    for idx in top_idx:
        row = [f"{idx:3d}"]
        cloud_frac = None
        for e in sorted(all_stats):
            rec = next(r for r in all_stats[e] if r[0] == idx)
            cloud_frac = rec[1]
            row.append(f"{rec[2]*100:5.1f}%/{rec[3]:.3f}")
        print(f"{row[0]}  {cloud_frac:.3f}       " + "  ".join(row[1:]))


if __name__ == "__main__":
    main()
