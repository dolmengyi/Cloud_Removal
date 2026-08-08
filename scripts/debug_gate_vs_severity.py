"""Visualization showed round 'holes' inside otherwise-open cloud gate
regions -- localized spots where the gate stays near-0 even though the
surrounding cloud area is gated open, leaving visible cloud remnants in the
prediction. Hypothesis: those holes are the MOST OPAQUE/SEVERE cloud pixels,
where the model has learned that guessing (gate open, wrong residual) hurts
more than leaving cloudy as-is (gate closed) -- a "give up" behavior at the
extreme end of severity. This bins CLOUD-region pixels by severity quartile
and reports gate mean per bin, across several checkpoints, to see (a) if the
hole correlates with severity and (b) whether it's shrinking with more
training epochs.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from scripts.debug_stage4_vs_stage2 import NUM_BATCHES, build_batches

MODEL_KWARGS = dict(sar_channels=2, hsi_channels=6, feat_channels=32, encoder_depth=2, aca_layers=16, alpha=0.1, return_decomposition=True)
MODULE_PATH = "modules.model.ACA_Net_DecompOcclusionGateSharedRawSmile"
CHECKPOINTS = [
    "artifacts/decomp_occlusion_gate_shared_raw_smile_stage1/epoch-0010.pt",
    "artifacts/decomp_occlusion_gate_shared_raw_smile_stage1/epoch-0030.pt",
    "artifacts/decomp_occlusion_gate_shared_raw_smile_stage1/epoch-0050.pt",
    "artifacts/decomp_occlusion_gate_shared_raw_smile_stage1/epoch-0070.pt",
    "artifacts/decomp_occlusion_gate_shared_raw_smile_stage1/epoch-0090.pt",
    "artifacts/decomp_occlusion_gate_shared_raw_smile_stage1/best.pt",
]
NUM_BINS = 5


def main() -> None:
    import importlib

    mod = importlib.import_module(MODULE_PATH)
    batches = build_batches(NUM_BATCHES)

    header = f"{'checkpoint':>14s}  " + "  ".join(f"Q{i+1}(n)" for i in range(NUM_BINS)) + "   err_after Q5   pct_pixels_gate<0.05_in_Q5"
    print(header)

    for ckpt_path in CHECKPOINTS:
        model = mod.NEW_ACA_Net(**MODEL_KWARGS)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        model.eval()
        epoch = ckpt.get("epoch")

        gate_by_bin = [[] for _ in range(NUM_BINS)]
        err_after_by_bin = [[] for _ in range(NUM_BINS)]

        with torch.no_grad():
            for sar, cloudy, target in batches:
                out = model(sar, cloudy)
                pred = out["prediction"]
                gate = out["gate"]

                diff = (cloudy - target).mean(dim=1, keepdim=True)
                mag = diff.abs()
                denom = mag.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
                norm = mag / denom
                is_cloud = (norm > 0.15) & (diff > 0)

                err_after = (pred - target).abs().mean(dim=1, keepdim=True)

                # bin by severity WITHIN cloud pixels only, using quantile edges over this batch's cloud pixels
                cloud_severity = norm[is_cloud]
                if cloud_severity.numel() == 0:
                    continue
                edges = torch.quantile(cloud_severity, torch.linspace(0, 1, NUM_BINS + 1))
                bin_idx = torch.bucketize(norm, edges[1:-1])  # 0..NUM_BINS-1

                for b in range(NUM_BINS):
                    mask = is_cloud & (bin_idx == b)
                    if mask.sum() == 0:
                        continue
                    gate_by_bin[b].append(gate[mask])
                    err_after_by_bin[b].append(err_after[mask])

        row = [f"epoch{epoch:>4}" if epoch is not None else "?"]
        q5_gate = None
        for b in range(NUM_BINS):
            if not gate_by_bin[b]:
                row.append("n/a")
                continue
            g = torch.cat([x.reshape(-1) for x in gate_by_bin[b]])
            row.append(f"{g.mean().item():.3f}({g.numel()})")
            if b == NUM_BINS - 1:
                q5_gate = g
        q5_err = torch.cat([x.reshape(-1) for x in err_after_by_bin[NUM_BINS - 1]]) if err_after_by_bin[NUM_BINS - 1] else None
        err_str = f"{q5_err.mean().item():.4f}" if q5_err is not None else "n/a"
        pct_closed = (q5_gate < 0.05).float().mean().item() * 100 if q5_gate is not None else float("nan")
        print("  ".join(row) + f"   {err_str}   {pct_closed:.1f}%")


if __name__ == "__main__":
    main()
