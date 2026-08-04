"""SEN12MS-CR runner for fixed-memory 2-SAR + 13-band restoration."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

import main as shared_main
from modules.loss_fn import make_clear_net_loss_fn
from modules.metrics import MAE, PSNR, SAM, SSIM
from modules.model.ACA_Net_FdtCrossFixedJointValue_13Band import (
    FdtCrossFixedJointValue13BandNet,
)


_DEFAULT_BUILD_BEST_EPOCH_SELECTOR = shared_main.build_best_epoch_selector
_DEFAULT_BUILD_SCHEDULER = shared_main.build_scheduler
_DEFAULT_BUILD_SCHEDULER_MONITOR = shared_main.build_scheduler_monitor
_DEFAULT_BUILD_EXAMPLE_OUTPUT = shared_main.build_example_output
_DEFAULT_BUILD_EXAMPLE_PREDICTION = shared_main.build_example_prediction


def model_variant() -> str:
    return os.environ.get("FDT_CROSS_VARIANT", "fixed_joint_value").strip().lower()


def build_model() -> nn.Module:
    kwargs = {
        "sar_channels": 2,
        "hsi_channels": 13,
        "feat_channels": 32,
        "encoder_depth": 2,
        "return_details": True,
    }
    variant = model_variant()
    if variant in {
        "fixed_joint",
        "fixed_joint_value",
        "fixed_common_key_fixed_joint_value",
    }:
        return FdtCrossFixedJointValue13BandNet(**kwargs)
    raise ValueError(
        "FDT_CROSS_VARIANT must be one of: fixed_joint_value; "
        f"got {variant!r}"
    )


def build_optimizer(model: nn.Module) -> torch.optim.Optimizer:
    return torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)


def build_loss() -> shared_main.LossFn:
    return make_clear_net_loss_fn(
        ssim_weight=0.0,
        prediction_weight=1.0,
        candidate_weight=0.0,
        aux_weight=0.0,
        route_balance_weight=0.0,
        data_range=5.0,
    )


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

    return {
        "mae": mae,
        "psnr": psnr,
        "ssim": ssim,
        "sam": sam,
    }


def build_best_epoch_selector() -> shared_main.BestEpochSelector:
    return _DEFAULT_BUILD_BEST_EPOCH_SELECTOR()


def build_scheduler(optimizer: torch.optim.Optimizer) -> torch.optim.lr_scheduler.LRScheduler | None:
    return _DEFAULT_BUILD_SCHEDULER(optimizer)


def build_scheduler_monitor() -> str | None:
    return _DEFAULT_BUILD_SCHEDULER_MONITOR()


def _feature_map(value: Any, reference: np.ndarray) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return shared_main.normalize_map(value.detach().cpu().float().mean(dim=0))
    return np.zeros_like(reference)


def build_example_panels(
    *,
    cloudy: torch.Tensor,
    prediction: torch.Tensor,
    target: torch.Tensor,
    sar: torch.Tensor,
    model_output=None,
):
    cloudy_rgb, prediction_rgb, target_rgb = shared_main.normalize_rgb_triplet(
        cloudy,
        prediction,
        target,
    )
    sar_map = shared_main.normalize_map(sar.mean(dim=0))
    details = model_output if isinstance(model_output, dict) else {}

    panels = [
        ("Cloudy RGB", cloudy_rgb, None),
        ("Prediction RGB", prediction_rgb, None),
        ("Target RGB", target_rgb, None),
        ("SAR Mean", sar_map, "gray"),
        ("Common Mean", _feature_map(details.get("common_feat"), sar_map), "gray"),
        ("SAR Comp Mean", _feature_map(details.get("sar_complement_feat"), sar_map), "gray"),
        ("HSI Comp Mean", _feature_map(details.get("hsi_complement_feat"), sar_map), "gray"),
        ("Residual Mean", _feature_map(details.get("residual"), sar_map), "gray"),
    ]
    if "feature_after_sar" in details:
        panels.extend(
            [
                ("After SAR Cross", _feature_map(details.get("feature_after_sar"), sar_map), "gray"),
                ("After HSI Cross", _feature_map(details.get("feature_after_hsi"), sar_map), "gray"),
            ]
        )
    if "stage1" in details:
        stage1 = details["stage1"].detach().cpu().float()
        stage1_rgb, _, _ = shared_main.normalize_rgb_triplet(stage1, stage1, stage1)
        panels.extend(
            [
                ("Stage1 RGB", stage1_rgb, None),
                ("Cross1 Mean", _feature_map(details.get("cross_feature1"), sar_map), "gray"),
                ("Cross2 Mean", _feature_map(details.get("cross_feature2"), sar_map), "gray"),
            ]
        )
    return tuple(panels)


def build_example_output(trainer: shared_main.Trainer, batch: shared_main.Batch):
    return _DEFAULT_BUILD_EXAMPLE_OUTPUT(trainer, batch)


def build_example_prediction(model_output) -> torch.Tensor:
    return _DEFAULT_BUILD_EXAMPLE_PREDICTION(model_output)


@contextmanager
def use_local_builds() -> Iterator[None]:
    overrides = {
        "build_model": build_model,
        "build_optimizer": build_optimizer,
        "build_loss": build_loss,
        "build_metrics": build_metrics,
        "build_best_epoch_selector": build_best_epoch_selector,
        "build_scheduler": build_scheduler,
        "build_scheduler_monitor": build_scheduler_monitor,
        "build_example_output": build_example_output,
        "build_example_prediction": build_example_prediction,
        "build_example_panels": build_example_panels,
    }
    originals = {name: getattr(shared_main, name) for name in overrides}
    for name, override in overrides.items():
        setattr(shared_main, name, override)
    try:
        yield
    finally:
        for name, original in originals.items():
            setattr(shared_main, name, original)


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
    variant = model_variant()
    run_name = f"fdt_cross_13band_{variant}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = Path(os.environ.get("RUN_DIR", Path("artifacts") / run_name))
    resume = resolve_resume_path(run_dir)
    print(f"variant: {variant}")
    print(f"output_dir: {run_dir}")
    if resume is not None:
        print(f"resume: {resume}")
    with use_local_builds():
        shared_main.main(
            batch_size=8,
            accum_steps=2,
            seed=42,
            max_epochs=100,
            train_max_samples=9500,
            val_max_samples=1188,
            test_max_samples=1188,
            streaming=False,
            dataset_dir=Path("data/sen12mscr-v2"),
            num_workers=int(os.environ.get("ACA_NUM_WORKERS", "2")),
            scheduler_timing="after_validation",
            output_dir=run_dir,
            resume=resume,
            save_every_n_epochs=50,
            run_test=True,
            num_examples=10,
            example_mode="periodic",
            example_splits=["test"],
        )


if __name__ == "__main__":
    main()
