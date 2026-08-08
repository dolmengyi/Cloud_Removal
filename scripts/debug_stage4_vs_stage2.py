"""Deep debug: why did TwoFeatEncStem (Stage4) get worse PSNR but better
SSIM/SAM than TwoFeat (Stage2)? Compares the two checkpoints on identical
batches across: participation ratio, linear-probe R^2, causal K/V ablation,
attention reflection ratio, AND (EncStem-only) whether the stem's new
sar_feat/hsi_feat input channels are actually used, plus a per-pixel error
breakdown to explain the PSNR-vs-SSIM/SAM split.
"""

from __future__ import annotations

import math
import sys
from contextlib import contextmanager
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from modules.smile_data import DATASET_ROOT, SmileDataset

DATA_RANGE = 5.0
BATCH_SIZE = 8
NUM_BATCHES = 3
CROSS_INDEX = 12
SELF_INDEX = 8

MODEL_KWARGS = dict(sar_channels=2, hsi_channels=6, feat_channels=32, encoder_depth=2, aca_layers=16, alpha=0.1, return_details=True)


def build_batches(n):
    dataset = SmileDataset(dataset_root=DATASET_ROOT, split="test", training=False, seed=0, epoch=0, crop_size=None, random_flip=False, random_rot90=False, max_samples=None)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    it = iter(loader)
    return [(b["sar"], b["cloudy"], b["target"]) for b, _ in zip(it, range(n))]


def compute_metrics(pred, target):
    pred_f, target_f = pred.float(), target.float()
    mae = (pred_f - target_f).abs().mean().item()
    rmse = torch.sqrt(((pred_f - target_f) ** 2).mean()).item()
    psnr = 20.0 * math.log10(DATA_RANGE / max(rmse, 1e-12))
    dot = (pred_f * target_f).sum(dim=1)
    denom = torch.linalg.vector_norm(pred_f, dim=1) * torch.linalg.vector_norm(target_f, dim=1)
    sam = torch.rad2deg(torch.acos(torch.clamp(dot / denom.clamp_min(1e-6), -1.0, 1.0))).mean().item()
    return {"mae": mae, "psnr": psnr, "sam": sam}


@contextmanager
def swap_attr(obj, name, value):
    original = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, original)


class ZeroOut(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, x):
        return torch.zeros_like(self.base(x))


class ShuffleOut(nn.Module):
    def __init__(self, base, shift=1):
        super().__init__()
        self.base = base
        self.shift = shift

    def forward(self, x):
        return torch.roll(self.base(x), shifts=self.shift, dims=0)


def run_over_batches(model, batches, mutate=None):
    per_batch = []
    for sar, cloudy, target in batches:
        with torch.no_grad():
            if mutate is None:
                out = model(sar, cloudy)
            else:
                with mutate():
                    out = model(sar, cloudy)
        per_batch.append(compute_metrics(out["prediction"], target))
    agg = {}
    for k in per_batch[0]:
        vals = np.array([m[k] for m in per_batch])
        agg[k] = float(vals.mean())
        agg[f"{k}_std"] = float(vals.std())
    return agg


def participation_ratio(feat, max_samples=8):
    b, c, h, w = feat.shape
    tokens = feat.flatten(2).transpose(1, 2).float()
    tokens = tokens - tokens.mean(dim=1, keepdim=True)
    ratios = []
    for i in range(min(b, max_samples)):
        s = torch.linalg.svdvals(tokens[i])
        s2 = s.pow(2)
        ratios.append((s2.sum().pow(2) / s2.pow(2).sum().clamp_min(1e-12)).item())
    return float(np.mean(ratios))


def sample_shared_indices(h, w, b, n):
    return [torch.randperm(h * w)[:n] for _ in range(b)]


def gather_pixels(feat, idx_per_image):
    flat = feat.flatten(2)
    return torch.cat([flat[i, :, idx].T for i, idx in enumerate(idx_per_image)], dim=0)


def ridge_fit(x, y, lam):
    x = torch.cat([x, torch.ones(x.shape[0], 1)], dim=1)
    c = x.shape[1]
    a = x.T @ x + lam * torch.eye(c)
    return torch.linalg.solve(a, x.T @ y)


def r2_score(x, y, beta):
    x = torch.cat([x, torch.ones(x.shape[0], 1)], dim=1)
    pred = x @ beta
    ss_res = ((y - pred) ** 2).sum().item()
    ss_tot = ((y - y.mean(dim=0, keepdim=True)) ** 2).sum().item()
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def linear_probe(model, batches, feature_names):
    per_batch_feats = {name: [] for name in feature_names}
    needed_by_batch = []
    with torch.no_grad():
        for sar, cloudy, target in batches:
            out = model(sar, cloudy)
            b, _, h, w = cloudy.shape
            idx = sample_shared_indices(h, w, b, 4096)
            needed_by_batch.append(gather_pixels(target - cloudy, idx))
            for name in feature_names:
                per_batch_feats[name].append(gather_pixels(out[name], idx))
    fit_idx, eval_idx = [0, 1], [2]
    results = {}
    for name in feature_names:
        x_fit = torch.cat([per_batch_feats[name][i] for i in fit_idx])
        y_fit = torch.cat([needed_by_batch[i] for i in fit_idx])
        x_eval = torch.cat([per_batch_feats[name][i] for i in eval_idx])
        y_eval = torch.cat([needed_by_batch[i] for i in eval_idx])
        beta = ridge_fit(x_fit, y_fit, 1.0)
        results[name] = r2_score(x_eval, y_eval, beta)
    return results


def attention_reflection_ratio(model, batches, cross_index, self_index):
    sar0, cloudy0, target0 = batches[0]
    captured = {}
    handles = [
        model.blocks[cross_index].register_forward_pre_hook(lambda m, i: captured.__setitem__("cross_in", i[0].detach())),
        model.blocks[self_index].register_forward_pre_hook(lambda m, i: captured.__setitem__("self_in", i[0].detach())),
    ]
    with torch.no_grad():
        out = model(sar0, cloudy0)
    for h in handles:
        h.remove()
    cross_ratio = (out["trunk_after_cross2"] - captured["cross_in"]).abs().mean().item() / captured["cross_in"].abs().mean().item()
    self_ratio = (out["trunk_after_self1"] - captured["self_in"]).abs().mean().item() / captured["self_in"].abs().mean().item()
    return cross_ratio, self_ratio


def error_breakdown(model, batches):
    errs = []
    biases = []
    for sar, cloudy, target in batches:
        with torch.no_grad():
            out = model(sar, cloudy)
        diff = (out["prediction"] - target).float()
        errs.append(diff.abs().flatten())
        biases.append(diff.flatten())
    err = torch.cat(errs)
    bias = torch.cat(biases)
    return {
        "abs_error_mean": err.mean().item(),
        "abs_error_std": err.std().item(),
        "abs_error_p99": torch.quantile(err, 0.99).item(),
        "abs_error_max": err.max().item(),
        "signed_bias_mean": bias.mean().item(),
    }


def debug_one(label, build_model, checkpoint, batches, *, is_encstem: bool):
    print(f"\n{'=' * 70}\n{label}\n{'=' * 70}")
    model = build_model(**MODEL_KWARGS)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"checkpoint epoch={ckpt['epoch']}")

    baseline = run_over_batches(model, batches)
    print(f"baseline: psnr={baseline['psnr']:.4f} mae={baseline['mae']:.5f} sam={baseline['sam']:.4f}")

    print("\n-- error breakdown --")
    err = error_breakdown(model, batches)
    for k, v in err.items():
        print(f"  {k:20s} {v:+.5f}")

    print("\n-- participation ratio --")
    feature_names = ("sar_feat", "hsi_feat", "common_feat", "hsi_complement_feat", "memory", "key", "value")
    sar0, cloudy0, target0 = batches[0]
    with torch.no_grad():
        out0 = model(sar0, cloudy0)
    pr = {}
    for name in feature_names:
        pr[name] = participation_ratio(out0[name])
        print(f"  {name:22s} {pr[name]:.2f} / 32")

    print("\n-- linear probe R^2 (target-cloudy from feature, held-out) --")
    probe = linear_probe(model, batches, feature_names)
    for name, r2 in probe.items():
        print(f"  {name:22s} {r2:+.4f}")

    print("\n-- attention reflection ratio (real update / state magnitude) --")
    cross_ratio, self_ratio = attention_reflection_ratio(model, batches, CROSS_INDEX, SELF_INDEX)
    print(f"  cross-attn: {cross_ratio:.4f} ({cross_ratio * 100:.1f}%)   self-attn: {self_ratio:.4f} ({self_ratio * 100:.1f}%)")

    print("\n-- causal ablation --")
    ablation = {}

    def variant(name, mutate):
        res = run_over_batches(model, batches, mutate=mutate)
        ablation[name] = res
        d = res["psnr"] - baseline["psnr"]
        print(f"  {name:20s} psnr={res['psnr']:.4f} (D{d:+.4f})")

    variant("key_zeroed", lambda: swap_attr(model, "key_projection", ZeroOut(model.key_projection)))
    variant("value_zeroed", lambda: swap_attr(model, "value_projection", ZeroOut(model.value_projection)))
    variant("value_shuffled", lambda: swap_attr(model, "value_projection", ShuffleOut(model.value_projection)))

    if is_encstem:
        print("\n-- EncStem-specific: does the stem actually use the encoder-feature channels? --")
        stem_conv = model.stem[0]
        weight = stem_conv.weight.detach()  # (out_c, in_c, k, k)
        raw_slice = weight[:, :8]
        enc_slice = weight[:, 8:]
        raw_norm = raw_slice.norm().item()
        enc_norm = enc_slice.norm().item()
        print(f"  stem conv weight L2 norm: raw-pixel channels(0:8)={raw_norm:.4f}  encoder channels(8:72)={enc_norm:.4f}  ratio enc/raw={enc_norm / raw_norm:.3f}")
        print(f"  (per-channel avg norm: raw={raw_norm / 8:.4f}, encoder={enc_norm / 64:.4f}, ratio={((enc_norm / 64) / (raw_norm / 8)):.3f})")

        class ZeroEncoderChannels(nn.Module):
            def __init__(self, base_stem):
                super().__init__()
                self.base_stem = base_stem

            def forward(self, x):
                x = x.clone()
                x[:, 8:] = 0.0
                return self.base_stem(x)

        variant("stem_encoder_channels_zeroed", lambda: swap_attr(model, "stem", ZeroEncoderChannels(model.stem)))

    return {"baseline": baseline, "participation_ratio": pr, "linear_probe": probe, "ablation": ablation, "error": err}


def main():
    batches = build_batches(NUM_BATCHES)

    from modules.model.ACA_Net_ConcatCrossAcMemoryDecomp3TwoFeatSmile import build_model as build_twofeat
    from modules.model.ACA_Net_ConcatCrossAcMemoryDecomp3TwoFeatEncStemSmile import build_model as build_encstem

    debug_one(
        "TwoFeat (Stage2) -- reference",
        build_twofeat,
        "artifacts/aca_concat_memory_decomp3_twofeat_smile_stage2_20ep/best.pt",
        batches,
        is_encstem=False,
    )
    debug_one(
        "TwoFeatEncStem (Stage4) -- this session's proposal",
        build_encstem,
        "artifacts/aca_concat_memory_decomp3_twofeat_encstem_smile_stage4_20ep/best.pt",
        batches,
        is_encstem=True,
    )


if __name__ == "__main__":
    main()
