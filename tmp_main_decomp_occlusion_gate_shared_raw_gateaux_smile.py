"""SMILE runner for ACA_Net_DecompOcclusionGateSharedRawSmile -- SAME
architecture as tmp_main_decomp_occlusion_gate_shared_raw_smile.py (no model
changes at all), but with an auxiliary weak-supervision term added to the
LOSS that directly targets the gate's own output.

Motivation: three separate architecture-level attempts to give the trunk
earlier/extra occlusion information (internal-attention gating, input-hint
channel, attention-score conditioning) all underperformed the plain
final-gate-only baseline -- diagnostics showed the trunk's own features
already implicitly encode cloud location, so more occlusion info fed INTO
the trunk added no new signal, just optimization difficulty.

This variant stays on the loss axis instead. It's already established (see
epoch-tracked gate stats on this same architecture) that the SHADOW gate
takes 30+ epochs to "wake up" -- purely from indirect gradient via the
prediction loss. Here the gate gets a cheap, DIRECT weak target: the
normalized |cloudy-target| significance mask (the same heuristic used in
scripts/debug_shadow_vs_cloud.py to classify cloud/shadow/clear), via an
auxiliary BCE term:

    gate_aux_loss = BCE(gate, normalized_significance.detach())
    loss = base_loss + GATE_AUX_WEIGHT * gate_aux_loss

This only uses `target`, so it's train-time only (never used at inference).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime
import main as shared_main
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from modules.loss_fn import make_clear_net_loss_fn
from modules.metrics import MAE, PSNR, SAM, SSIM
from modules.model.ACA_Net_DecompOcclusionGateSharedRawSmile import NEW_ACA_Net
from modules.smile_data import DATASET_ROOT, SmileTrainer

GATE_AUX_WEIGHT = float(os.environ.get("GATE_AUX_WEIGHT", "1.0"))

_DEFAULT_BUILD_SCHEDULER = shared_main.build_scheduler
_DEFAULT_BUILD_SCHEDULER_MONITOR = shared_main.build_scheduler_monitor
_DEFAULT_BUILD_EXAMPLE_OUTPUT = shared_main.build_example_output
_DEFAULT_BUILD_EXAMPLE_PREDICTION = shared_main.build_example_prediction


def build_model() -> nn.Module:
    return NEW_ACA_Net(
        sar_channels=2,
        hsi_channels=6,
        feat_channels=32,
        encoder_depth=2,
        aca_layers=16,
        alpha=0.1,
        return_decomposition=True,
    )


def build_optimizer(model: nn.Module) -> torch.optim.Optimizer:
    return torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)


def build_loss() -> shared_main.LossFn:
    base_loss_fn = make_clear_net_loss_fn(
        ssim_weight=0.0,
        prediction_weight=1.0,
        candidate_weight=0.0,
        aux_weight=0.0,
        route_balance_weight=0.0,
        data_range=5.0,
    )

    def loss_fn(model_output, batch: shared_main.Batch) -> torch.Tensor:
        base = base_loss_fn(model_output, batch)
        gate = model_output["gate"] if isinstance(model_output, dict) else None
        if gate is None:
            return base

        cloudy = batch["cloudy"].float()
        target = batch["target"].float()
        diff = (cloudy - target).mean(dim=1, keepdim=True)
        mag = diff.abs()
        denom = mag.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        significance = (mag / denom).clamp(0.0, 1.0)

        gate_clamped = gate.float().clamp(1e-6, 1.0 - 1e-6)
        with torch.autocast(device_type=gate.device.type, enabled=False):
            gate_aux_loss = F.binary_cross_entropy(gate_clamped, significance.detach())
        return base + GATE_AUX_WEIGHT * gate_aux_loss

    return loss_fn


def _prediction_from_output(model_output: Any) -> torch.Tensor:
    if isinstance(model_output, dict):
        return model_output["prediction"]
    if not isinstance(model_output, torch.Tensor):
        raise TypeError("model output must be a tensor or dict containing 'prediction'")
    return model_output


def build_metrics() -> dict[str, shared_main.MetricFn]:
    mae_metric = MAE()
    psnr_metric = PSNR()
    ssim_metric = SSIM()
    sam_metric = SAM()

    def mae(model_output, batch: shared_main.Batch) -> torch.Tensor:
        return mae_metric(_prediction_from_output(model_output), batch["target"])

    def psnr(model_output, batch: shared_main.Batch) -> torch.Tensor:
        return psnr_metric(_prediction_from_output(model_output), batch["target"])

    def ssim(model_output, batch: shared_main.Batch) -> torch.Tensor:
        return ssim_metric(_prediction_from_output(model_output), batch["target"])

    def sam(model_output, batch: shared_main.Batch) -> torch.Tensor:
        return sam_metric(_prediction_from_output(model_output), batch["target"])

    return {"mae": mae, "psnr": psnr, "ssim": ssim, "sam": sam}


def build_best_epoch_selector() -> shared_main.BestEpochSelector:
    return shared_main.BestEpochSelector(
        name="val_psnr",
        mode="max",
        score_fn=lambda record: float(record["val"]["metrics"]["psnr"]),
    )


def build_scheduler(optimizer: torch.optim.Optimizer) -> torch.optim.lr_scheduler.LRScheduler | None:
    return _DEFAULT_BUILD_SCHEDULER(optimizer)


def build_scheduler_monitor() -> str | None:
    return _DEFAULT_BUILD_SCHEDULER_MONITOR()


def build_example_panels(
    *,
    cloudy: torch.Tensor,
    prediction: torch.Tensor,
    target: torch.Tensor,
    sar: torch.Tensor,
    model_output=None,
):
    cloudy_rgb, prediction_rgb, target_rgb = shared_main.normalize_rgb_triplet(cloudy, prediction, target)
    sar_map = shared_main.normalize_map(sar.mean(dim=0))
    prediction_cpu = prediction.detach().cpu().float()
    target_cpu = target.detach().cpu().float()
    abs_error = (prediction_cpu - target_cpu).abs()
    abs_error_map = shared_main.normalize_map(abs_error.mean(dim=0))

    def mean_map(name: str) -> np.ndarray:
        value = model_output.get(name) if isinstance(model_output, dict) else None
        if not isinstance(value, torch.Tensor):
            return np.zeros_like(sar_map)
        return shared_main.normalize_map(value.detach().cpu().float().mean(dim=0))

    gate = model_output.get("gate") if isinstance(model_output, dict) else None
    gate_stats = "n/a"
    if isinstance(gate, torch.Tensor):
        g = gate.detach().float()
        gate_stats = f"mean {g.mean().item():.3f}  std {g.std().item():.3f}  min {g.min().item():.3f}  max {g.max().item():.3f}"

    return (
        ("Cloudy RGB", cloudy_rgb, None),
        ("Prediction RGB", prediction_rgb, None),
        ("Target RGB", target_rgb, None),
        (f"Abs Error\n{abs_error.mean().item():.4f} mean", abs_error_map, "magma"),
        ("SAR Mean", sar_map, "gray"),
        ("SAR Feat Mean", mean_map("sar_feat"), "gray"),
        ("HSI Feat Mean", mean_map("hsi_feat"), "gray"),
        ("ACA Input Mean (RAW sar+cloudy_hsi)", mean_map("aca_input"), "gray"),
        ("Common Feat Mean", mean_map("common_feat"), "gray"),
        ("SAR Comp Mean", mean_map("sar_complement_feat"), "gray"),
        ("HSI Comp Mean", mean_map("hsi_complement_feat"), "gray"),
        ("Occlusion Feat Mean", mean_map("occlusion_feat"), "gray"),
        ("Residual Mean (trunk out)", mean_map("residual"), "gray"),
        (f"Gate (SHARED, occlusion-driven, RAW input)\n{gate_stats}", mean_map("gate"), "viridis"),
    )


def build_example_output(trainer: shared_main.Trainer, batch: shared_main.Batch):
    return _DEFAULT_BUILD_EXAMPLE_OUTPUT(trainer, batch)


def build_example_prediction(model_output) -> torch.Tensor:
    return _DEFAULT_BUILD_EXAMPLE_PREDICTION(model_output)


def build_trainer(
    *,
    batch_size: int = 8,
    accum_steps: int = 1,
    seed: int = 42,
    max_epochs: int = 10,
    train_max_samples: int | None = None,
    val_max_samples: int | None = None,
    test_max_samples: int | None = None,
    output_dir: str | Path = Path("artifacts/decomp_occlusion_gate_shared_raw_gateaux_smile"),
    streaming: bool = False,
    dataset_dir: str | Path | None = DATASET_ROOT,
    num_workers: int | str = "auto",
    multiprocessing_context: str | None = None,
    scheduler_timing: shared_main.SchedulerTiming = "after_validation",
    train_crop_size: int | None = 256,
    train_random_flip: bool = True,
    train_random_rot90: bool = True,
    grad_clip_norm: float | None = 1.0,
    mixed_precision: shared_main.MixedPrecision = "bf16",
) -> SmileTrainer:
    del streaming
    output_dir = Path(output_dir)
    dataset_dir = DATASET_ROOT if dataset_dir is None else Path(dataset_dir)
    shared_main.seed_everything(seed)
    device = shared_main.resolve_device()
    output_dir.mkdir(parents=True, exist_ok=True)
    model = shared_main.build_model().to(device)
    optimizer = shared_main.build_optimizer(model)
    scheduler = shared_main.build_scheduler(optimizer)
    return SmileTrainer(
        model=model,
        optimizer=optimizer,
        loss=shared_main.build_loss(),
        metrics=shared_main.build_metrics(),
        scheduler=scheduler,
        scheduler_timing=scheduler_timing,
        scheduler_monitor=shared_main.build_scheduler_monitor(),
        max_train_samples=train_max_samples,
        max_val_samples=val_max_samples,
        max_test_samples=test_max_samples,
        output_dir=output_dir,
        streaming=False,
        dataset_dir=dataset_dir,
        batch_size=batch_size,
        accum_steps=accum_steps,
        epochs=max_epochs,
        seed=seed,
        num_workers=num_workers,
        multiprocessing_context=multiprocessing_context,
        train_crop_size=train_crop_size,
        train_random_flip=train_random_flip,
        train_random_rot90=train_random_rot90,
        grad_clip_norm=grad_clip_norm,
        mixed_precision=mixed_precision,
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
            output_dir=output_dir.parent / "best" / split,
            num_examples=min(num_examples, population_size),
            sample_indices=sample_indices,
            distributed_data=False,
        )
    return saved_paths_by_split


@contextmanager
def use_local_builds() -> Iterator[None]:
    overrides = {
        "build_model": build_model,
        "build_trainer": build_trainer,
        "build_optimizer": build_optimizer,
        "build_loss": build_loss,
        "build_metrics": build_metrics,
        "build_best_epoch_selector": build_best_epoch_selector,
        "build_scheduler": build_scheduler,
        "build_scheduler_monitor": build_scheduler_monitor,
        "build_example_output": build_example_output,
        "build_example_prediction": build_example_prediction,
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


def resolve_resume_path(run_dir: Path) -> Path | None:
    resume_path = os.environ.get("RESUME_PATH")
    if resume_path:
        resume = Path(resume_path)
    elif os.environ.get("RESUME_BEST") == "1":
        resume = run_dir / "best.pt"
    else:
        return None
    if not resume.exists():
        raise FileNotFoundError(f"resume checkpoint not found: {resume}")
    return resume


def main() -> None:
    run_dir = Path(
        os.environ.get(
            "RUN_DIR",
            Path("artifacts") / f"decomp_occlusion_gate_shared_raw_gateaux_smile_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        )
    )
    resume = resolve_resume_path(run_dir)
    print(f"variant: decomp_occlusion_gate_shared_raw_gateaux (same arch as shared_raw, + gate_aux BCE loss, weight={GATE_AUX_WEIGHT})")
    print(f"output_dir: {run_dir}")
    if resume is not None:
        print(f"resume: {resume}")
    with use_local_builds():
        shared_main.main(
            batch_size=int(os.environ.get("ACA_BATCH_SIZE", "8")),
            accum_steps=int(os.environ.get("ACA_ACCUM_STEPS", "2")),
            seed=42,
            max_epochs=int(os.environ.get("ACA_MAX_EPOCHS", "10")),
            train_max_samples=53572,
            val_max_samples=3588,
            test_max_samples=3588,
            streaming=False,
            dataset_dir=DATASET_ROOT,
            num_workers=2,
            scheduler_timing="after_validation",
            output_dir=run_dir,
            resume=resume,
            save_every_n_epochs=int(os.environ.get("ACA_SAVE_EVERY_N_EPOCHS", "10")),
            run_test=os.environ.get("ACA_RUN_TEST", "1") == "1",
            num_examples=int(os.environ.get("ACA_NUM_EXAMPLES", "20")),
            example_mode="after_test",
            example_splits=["test"],
        )


if __name__ == "__main__":
    main()
