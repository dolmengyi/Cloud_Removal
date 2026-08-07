"""SMILE runner: baseline-style concat(sar,hsi) trunk. Site 1 (index 8) is
flash-SDPA self-attention (Q=K=V=trunk state, no external memory). Site 2
(index 12) is cross-attention against a shared decomposition memory feeding
both K and V projections.

Derived from tmp_main_aca_concat_cross_ac_memory_decomp3_selfthencross_smile.py,
which used the baseline's own ResBlock_att + ConAttn at site 1 — a non-flash
patch-matching implementation that OOM'd at ~29GB by itself. This variant
replaces site 1 with SelfAttBlockFlash (flash-SDPA CrossConAttn called
self-referentially) instead. See
``modules/model/ACA_Net_ConcatCrossAcMemoryDecomp3TwoFeatBothCrossEncStemSmile/model.py``
for the full ASCII diagram and rationale.

Memory (site 2 only) = concat(common_feat, sar_complement_feat, hsi_complement_feat)
— all three FeatureDecomposition outputs. K = key_projection(memory),
V = value_projection(memory) — same input, two independent learned projections
decide what to keep/suppress.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime
import os
from pathlib import Path
from typing import Any

import main as shared_main
import numpy as np
import torch
import tmp_main_aca_baseline_smile as baseline_runner
from modules.metrics import MAE, PSNR
from modules.model.ACA_Net_ConcatCrossAcMemoryDecomp3TwoFeatBothCrossEncStemSmile import build_model
from modules.smile_data import DATASET_ROOT, SmileTrainer

_mae_metric = MAE()
_psnr_metric = PSNR()


def build_local_model():
    return build_model(
        sar_channels=2,
        hsi_channels=6,
        feat_channels=32,
        encoder_depth=2,
        aca_layers=16,
        alpha=0.1,
        return_details=True,
    )


def _mean_map(model_output, name: str, fallback: np.ndarray) -> np.ndarray:
    if not isinstance(model_output, dict):
        return np.zeros_like(fallback)
    value = model_output.get(name)
    if not isinstance(value, torch.Tensor):
        return np.zeros_like(fallback)
    return shared_main.normalize_map(value.detach().cpu().float().mean(dim=0))


def _tensor_stats(tensor: torch.Tensor | None) -> str:
    # Raw (pre-normalization) numbers next to the normalized image, so a collapsed
    # or exploding intermediate feature is visible without re-running the model.
    if not isinstance(tensor, torch.Tensor):
        return "n/a"
    values = tensor.detach().float()
    if not torch.isfinite(values).all():
        return "NaN/Inf!"
    return (
        f"mean {values.mean().item():.3f}  std {values.std().item():.3f}\n"
        f"min {values.min().item():.3f}  max {values.max().item():.3f}"
    )


def _feature_panel(
    model_output: Any,
    *,
    label: str,
    key: str,
    fallback: np.ndarray,
    cmap: str | None = "gray",
) -> tuple[str, np.ndarray, str | None]:
    # Key name is left out of the title (kept short so it doesn't overflow into the
    # neighboring column); see build_example_panels()'s in-order comments for the
    # label -> model_output key mapping.
    tensor = model_output.get(key) if isinstance(model_output, dict) else None
    image = _mean_map(model_output, key, fallback)
    return f"{label}\n{_tensor_stats(tensor)}", image, cmap


def build_example_panels(
    *,
    cloudy: torch.Tensor,
    prediction: torch.Tensor,
    target: torch.Tensor,
    sar: torch.Tensor,
    model_output=None,
):
    cloudy_rgb, prediction_rgb, target_rgb = shared_main.normalize_rgb_triplet(
        cloudy, prediction, target
    )
    sar_cpu = sar.detach().cpu().float()
    sar_map = shared_main.normalize_map(sar_cpu.mean(dim=0))
    prediction_cpu = prediction.detach().cpu().float()
    target_cpu = target.detach().cpu().float()
    abs_error = (prediction_cpu - target_cpu).abs()
    abs_error_map = shared_main.normalize_map(abs_error.mean(dim=0))

    # Same MAE/PSNR convention as training metrics (modules/metrics), so the number
    # on the panel is directly comparable to metrics.jsonl.
    example_mae = _mae_metric(prediction_cpu, target_cpu).item()
    example_psnr = _psnr_metric(prediction_cpu, target_cpu).item()

    def fp(label: str, key: str, cmap: str | None = "gray") -> tuple[str, np.ndarray, str | None]:
        return _feature_panel(model_output, label=label, key=key, fallback=sar_map, cmap=cmap)

    return (
        # -- inputs / final result -----------------------------------------------
        ("Cloudy RGB", cloudy_rgb, None),
        (f"Prediction RGB\nMAE {example_mae:.4f}  PSNR {example_psnr:.2f} dB", prediction_rgb, None),
        ("Target RGB", target_rgb, None),
        (f"Abs Error (all bands)\n{_tensor_stats(abs_error)}", abs_error_map, "magma"),
        # -- encoders --------------------------------------------------------------
        (f"SAR Input (raw)\n{_tensor_stats(sar_cpu)}", sar_map, "gray"),
        fp("SAR Feat (encoder out)", "sar_feat"),
        fp("HSI Feat (encoder out)", "hsi_feat"),
        # -- FeatureDecomposition(sar_feat, hsi_feat); see model docstring for which
        # -- of these three feed into the shared memory below ------------------------
        fp("Common Feat", "common_feat"),
        fp("SAR Complement", "sar_complement_feat"),
        fp("HSI Complement", "hsi_complement_feat"),
        # -- shared memory: K and V are two independent projections of the SAME tensor
        fp("Memory (2-feat, both sites cross-attn)", "memory"),
        fp("K (proj of memory)", "key"),
        fp("V (proj of memory)", "value"),
        # -- trunk, self-attention site 1 (index 8, baseline ResBlock_att/ConAttn) ----
        fp("Self-Attn Delta 1", "self_delta1"),
        fp("Trunk After Self 1", "trunk_after_self1"),
        # -- trunk, cross site 2 (index 12) -------------------------------------------
        fp("Cross-Attn 2 (half-res)", "cross_attended2_half"),
        fp("Cross Delta 2", "cross_delta2"),
        fp("Trunk After Cross 2", "trunk_after_cross2"),
        # -- output ------------------------------------------------------------------
        fp("Final Trunk Feat", "trunk_feat"),
        fp("Output Residual", "residual"),
    )


def save_examples_for_splits(
    trainer: SmileTrainer,
    *,
    splits: Sequence[str],
    max_samples_by_split: Mapping[str, int | None],
    epoch: int,
    output_dir: Path,
    num_examples: int,
    distributed_data: bool = True,
) -> dict[str, list[Path]]:
    # NOTE: baseline_runner.save_examples_for_splits hardcodes its output to
    # `.../examples/best/<split>`, discarding the per-epoch directory it's given.
    # That's fine for example_mode="best" (only the latest best matters) but it
    # silently overwrites every periodic snapshot onto the same 20 files, which
    # defeats a "20 images every 20 epochs" progress log. This copy keeps the
    # epoch-specific `output_dir` so each periodic save gets its own folder.
    del distributed_data
    saved_paths_by_split: dict[str, list[Path]] = {}
    for split in splits:
        loader, _ = trainer._build_loader(
            split=split,
            max_samples=max_samples_by_split[split],
            training=False,
            epoch_index=max(epoch - 1, 0),
        )
        population_size = len(loader.dataset)
        sample_indices = shared_main.select_example_sample_indices(
            population_size,
            num_examples=num_examples,
            seed=trainer.seed,
            split=split,
            epoch=epoch,
        )
        saved_paths_by_split[split] = shared_main.save_restoration_examples(
            trainer,
            dataloader=loader,
            split=split,
            epoch=epoch,
            output_dir=output_dir / split,
            num_examples=min(num_examples, population_size),
            sample_indices=sample_indices,
            distributed_data=False,
        )
    return saved_paths_by_split


@contextmanager
def use_local_builds():
    overrides = {
        "build_model": build_local_model,
        "build_trainer": baseline_runner.build_trainer,
        "build_optimizer": baseline_runner.build_optimizer,
        "build_loss": baseline_runner.build_loss,
        "build_metrics": baseline_runner.build_metrics,
        # PSNR-max selection is now the shared default (tmp_main_aca_baseline_smile.py).
        "build_best_epoch_selector": baseline_runner.build_best_epoch_selector,
        "build_scheduler": baseline_runner.build_scheduler,
        "build_scheduler_monitor": baseline_runner.build_scheduler_monitor,
        "build_example_output": baseline_runner.build_example_output,
        "build_example_prediction": baseline_runner.build_example_prediction,
        "build_example_panels": build_example_panels,
        "save_examples_for_splits": save_examples_for_splits,
    }
    originals = {name: getattr(shared_main, name) for name in overrides}
    original_rgb_channels = shared_main.RGB_CHANNELS
    for name, override in overrides.items():
        setattr(shared_main, name, override)
    shared_main.RGB_CHANNELS = (2, 1, 0)
    try:
        yield
    finally:
        for name, original in originals.items():
            setattr(shared_main, name, original)
        shared_main.RGB_CHANNELS = original_rgb_channels


def main() -> None:
    run_name = "aca_concat_memory_decomp3_twofeat_bothcross_encstem_smile"
    run_dir = Path(
        os.environ.get(
            "RUN_DIR",
            Path("artifacts") / f"{run_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        )
    )
    resume = baseline_runner.resolve_resume_path(run_dir)
    print("variant: concat_q_site1_self_flash_site2_cross_decomp3_twofeat_memory")
    print(f"output_dir: {run_dir}")
    if resume is not None:
        print(f"resume: {resume}")
    with use_local_builds():
        shared_main.main(
            batch_size=int(os.environ.get("ACA_BATCH_SIZE", "8")),
            accum_steps=int(os.environ.get("ACA_ACCUM_STEPS", "2")),
            seed=42,
            max_epochs=int(os.environ.get("ACA_MAX_EPOCHS", "50")),
            train_max_samples=53572,
            val_max_samples=3588,
            test_max_samples=3588,
            streaming=False,
            dataset_dir=DATASET_ROOT,
            num_workers=2,
            scheduler_timing="after_validation",
            output_dir=run_dir,
            resume=resume,
            save_every_n_epochs=int(os.environ.get("ACA_SAVE_EVERY_N_EPOCHS", "20")),
            run_test=True,
            num_examples=20,
            example_mode="after_test",
            example_splits=["test"],
        )


if __name__ == "__main__":
    main()
