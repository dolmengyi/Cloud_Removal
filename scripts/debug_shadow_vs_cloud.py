"""Does the shared-gate DecompOcclusion model handle bright clouds and dark
cloud SHADOWS differently? Clouds make cloudy_hsi brighter than target
(cloudy - target > 0); shadows make it darker (cloudy - target < 0). Split
pixels into these two groups and compare gate value + post-correction error
in each, to test whether shadows are systematically under-corrected.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from scripts.debug_stage4_vs_stage2 import NUM_BATCHES, build_batches

MODEL_KWARGS = dict(sar_channels=2, hsi_channels=6, feat_channels=32, encoder_depth=2, aca_layers=16, alpha=0.1, return_decomposition=True)
import sys as _sys

CHECKPOINT = _sys.argv[1] if len(_sys.argv) > 1 else "artifacts/decomp_occlusion_gate_shared_smile_stage1/best.pt"
MODULE_PATH = _sys.argv[2] if len(_sys.argv) > 2 else "modules.model.ACA_Net_DecompOcclusionGateSharedSmile"


def main() -> None:
    torch.manual_seed(0)
    import importlib

    mod = importlib.import_module(MODULE_PATH)
    model = mod.NEW_ACA_Net(**MODEL_KWARGS)
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"checkpoint epoch={ckpt['epoch']}")

    batches = build_batches(NUM_BATCHES)

    cloud_gate, cloud_err_before, cloud_err_after = [], [], []
    shadow_gate, shadow_err_before, shadow_err_after = [], [], []
    clear_gate, clear_err_before, clear_err_after = [], [], []

    with torch.no_grad():
        for sar, cloudy, target in batches:
            out = model(sar, cloudy)
            pred = out["prediction"]
            gate = out["gate"]  # (B,1,H,W)

            diff = (cloudy - target).mean(dim=1, keepdim=True)  # (B,1,H,W), signed
            mag = diff.abs()
            norm = (mag - mag.amin(dim=(2, 3), keepdim=True)) / (
                mag.amax(dim=(2, 3), keepdim=True) - mag.amin(dim=(2, 3), keepdim=True) + 1e-8
            )
            significant = norm > 0.15
            is_cloud = significant & (diff > 0)   # cloudy brighter than target
            is_shadow = significant & (diff < 0)  # cloudy darker than target
            is_clear = ~significant

            err_before = (cloudy - target).abs().mean(dim=1, keepdim=True)
            err_after = (pred - target).abs().mean(dim=1, keepdim=True)

            for mask, g_list, eb_list, ea_list in (
                (is_cloud, cloud_gate, cloud_err_before, cloud_err_after),
                (is_shadow, shadow_gate, shadow_err_before, shadow_err_after),
                (is_clear, clear_gate, clear_err_before, clear_err_after),
            ):
                if mask.sum() == 0:
                    continue
                g_list.append(gate[mask])
                eb_list.append(err_before[mask])
                ea_list.append(err_after[mask])

    def summarize(name, g_list, eb_list, ea_list):
        if not g_list:
            print(f"  {name}: no pixels found")
            return
        g = torch.cat(g_list)
        eb = torch.cat(eb_list)
        ea = torch.cat(ea_list)
        improvement = (eb - ea).mean().item()
        pct_improved = (ea < eb).float().mean().item() * 100
        print(
            f"  {name:12s} n={g.numel():8d}  gate: mean={g.mean().item():.4f} std={g.std().item():.4f}  "
            f"|err| before={eb.mean().item():.4f} after={ea.mean().item():.4f}  "
            f"improvement={improvement:+.4f} ({pct_improved:.1f}% of pixels got better)"
        )

    print("\n== cloud (bright, cloudy>target) vs shadow (dark, cloudy<target) vs clear ==")
    summarize("CLOUD", cloud_gate, cloud_err_before, cloud_err_after)
    summarize("SHADOW", shadow_gate, shadow_err_before, shadow_err_after)
    summarize("CLEAR", clear_gate, clear_err_before, clear_err_after)


if __name__ == "__main__":
    main()
