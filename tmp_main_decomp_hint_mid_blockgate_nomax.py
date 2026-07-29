from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
import main as shared_main
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from modules.loss_fn import make_clear_net_loss_fn
from modules.metrics import MAE, PSNR, SAM, SSIM
from modules.model.NEW_ACA_Net_DecompHintMidBlockGateNoMax import NEW_ACA_Net


# 공용 main의 기본 build 함수는 monkey patch 전에 미리 잡아 둔다.
# 그래야 아래에서 shared_main.build_loss/build_metrics를 덮어쓴 뒤에도
# 기본 구현을 재귀 없이 다시 호출할 수 있다.
_DEFAULT_BUILD_LOSS = shared_main.build_loss
_DEFAULT_BUILD_METRICS = shared_main.build_metrics
_DEFAULT_BUILD_BEST_EPOCH_SELECTOR = shared_main.build_best_epoch_selector
_DEFAULT_BUILD_SCHEDULER = shared_main.build_scheduler
_DEFAULT_BUILD_SCHEDULER_MONITOR = shared_main.build_scheduler_monitor
_DEFAULT_BUILD_EXAMPLE_OUTPUT = shared_main.build_example_output
_DEFAULT_BUILD_EXAMPLE_PREDICTION = shared_main.build_example_prediction
_DEFAULT_BUILD_EXAMPLE_PANELS = shared_main.build_example_panels


# 이 파일은 그대로 실행하는 용도가 아니라 개인 작업용 템플릿이다.
# 보통은 아래처럼 복사해서 `tmp_main.py`를 만든 뒤 그 파일을 수정해서 사용한다.
#
#   cp tmp_main_base.py tmp_main.py
#   uv run python tmp_main.py
#
# `tmp_main.py`는 gitignore에 들어 있으므로 공용 `main.py`를 건드리지 않고
# 각자 실험용 모델/옵티마이저/loss/metric을 자유롭게 연결할 수 있다.


def build_model() -> nn.Module:
    # cr-train 규약상 `forward(sar, cloudy)` 시그니처를 맞춘다.
    # Sentinel-1 SAR 2채널, Sentinel-2 HSI 13밴드 데이터셋 기준이다.
    return NEW_ACA_Net(
        sar_channels=2,
        hsi_channels=13,
        feat_channels=32,
        encoder_depth=2,
        aca_layers=16,
        alpha=0.1,
        hsi_hint_channels=8,
        mid_hint_blocks=(8, 12),
        return_decomposition=True,
    )


def build_optimizer(model: nn.Module) -> torch.optim.Optimizer:
    # ACA/CMT 계열 공식 코드들이 Adam 계열을 사용하므로 기본 실험은 AdamW로 둔다.
    return torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)


def build_loss() -> shared_main.LossFn:
    # ACA 원본 학습 방식에 맞춰 최종 prediction에 대한 L1만 사용한다.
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
        prediction = _prediction_from_output(model_output)
        return mae_metric(prediction, batch["target"])

    def psnr(model_output, batch: shared_main.Batch) -> torch.Tensor:
        prediction = _prediction_from_output(model_output)
        return psnr_metric(prediction, batch["target"])

    def ssim(model_output, batch: shared_main.Batch) -> torch.Tensor:
        prediction = _prediction_from_output(model_output)
        return ssim_metric(prediction, batch["target"])

    def sam(model_output, batch: shared_main.Batch) -> torch.Tensor:
        prediction = _prediction_from_output(model_output)
        return sam_metric(prediction, batch["target"])

    def output_scalar(name: str) -> shared_main.MetricFn:
        def metric(model_output, batch: shared_main.Batch) -> torch.Tensor:
            del batch
            if not isinstance(model_output, dict):
                raise TypeError(f"model output must contain '{name}'")
            value = model_output[name]
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"model output '{name}' must be a tensor")
            return value.float().mean()

        return metric

    return {
        "mae": mae,
        "psnr": psnr,
        "ssim": ssim,
        "sam": sam,
        "mid_scale8": output_scalar("mid_scale_block_8"),
        "mid_scale12": output_scalar("mid_scale_block_12"),
        "mid_raw8": output_scalar("mid_scale_raw_block_8"),
        "mid_raw12": output_scalar("mid_scale_raw_block_12"),
    }


def build_best_epoch_selector() -> shared_main.BestEpochSelector:
    # best epoch 기준도 기본 `main.py` 구현을 그대로 쓰거나,
    # 필요하면 `tmp_main.py`에서 이 함수를 덮어써서 loss 외 기준으로 바꿀 수 있다.
    return _DEFAULT_BUILD_BEST_EPOCH_SELECTOR()


def build_scheduler(optimizer: torch.optim.Optimizer) -> torch.optim.lr_scheduler.LRScheduler | None:
    # scheduler가 필요하면 `tmp_main.py`에서 이 함수를 덮어써서 optimizer 기준으로 붙이면 된다.
    # 기본 템플릿은 공용 `main.py`와 마찬가지로 scheduler 없이 둔다.
    return _DEFAULT_BUILD_SCHEDULER(optimizer)


def build_scheduler_monitor() -> str | None:
    # ReduceLROnPlateau를 쓸 때만 monitor 경로를 지정하면 된다.
    # 최신 cr-train에서는 scheduler_timing="after_validation"일 때만 사용된다.
    return _DEFAULT_BUILD_SCHEDULER_MONITOR()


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

    residual = None
    aca_input = None
    common_feat = None
    sar_complement_feat = None
    hsi_complement_feat = None
    hsi_hint = None
    mid_hint = None
    if isinstance(model_output, dict):
        residual = model_output.get("residual")
        aca_input = model_output.get("aca_input")
        common_feat = model_output.get("common_feat")
        sar_complement_feat = model_output.get("sar_complement_feat")
        hsi_complement_feat = model_output.get("hsi_complement_feat")
        hsi_hint = model_output.get("hsi_hint")
        mid_hint = model_output.get("mid_hint")

    if isinstance(residual, torch.Tensor):
        residual_rgb = shared_main.normalize_map(residual.detach().cpu().float().mean(dim=0))
    else:
        residual_rgb = np.zeros_like(sar_map)

    if isinstance(aca_input, torch.Tensor):
        aca_input_map = shared_main.normalize_map(aca_input.detach().cpu().float().mean(dim=0))
    else:
        aca_input_map = np.zeros_like(sar_map)

    if isinstance(common_feat, torch.Tensor):
        common_map = shared_main.normalize_map(common_feat.detach().cpu().float().mean(dim=0))
    else:
        common_map = np.zeros_like(sar_map)

    if isinstance(sar_complement_feat, torch.Tensor):
        sar_complement_map = shared_main.normalize_map(
            sar_complement_feat.detach().cpu().float().mean(dim=0)
        )
    else:
        sar_complement_map = np.zeros_like(sar_map)

    if isinstance(hsi_complement_feat, torch.Tensor):
        hsi_complement_map = shared_main.normalize_map(
            hsi_complement_feat.detach().cpu().float().mean(dim=0)
        )
    else:
        hsi_complement_map = np.zeros_like(sar_map)

    if isinstance(hsi_hint, torch.Tensor):
        hsi_hint_map = shared_main.normalize_map(hsi_hint.detach().cpu().float().mean(dim=0))
    else:
        hsi_hint_map = np.zeros_like(sar_map)

    if isinstance(mid_hint, torch.Tensor):
        mid_hint_map = shared_main.normalize_map(mid_hint.detach().cpu().float().mean(dim=0))
    else:
        mid_hint_map = np.zeros_like(sar_map)

    return (
        ("Cloudy RGB", cloudy_rgb, None),
        ("Prediction RGB", prediction_rgb, None),
        ("Target RGB", target_rgb, None),
        ("SAR Mean", sar_map, "gray"),
        ("Common Mean", common_map, "gray"),
        ("SAR Comp Mean", sar_complement_map, "gray"),
        ("HSI Comp Mean", hsi_complement_map, "gray"),
        ("HSI Hint8", hsi_hint_map, "gray"),
        ("Mid Hint Mean", mid_hint_map, "gray"),
        ("ACA Input Mean", aca_input_map, "gray"),
        ("Residual Mean", residual_rgb, "gray"),
    )


def build_example_output(trainer: shared_main.Trainer, batch: shared_main.Batch):
    return _DEFAULT_BUILD_EXAMPLE_OUTPUT(trainer, batch)


def build_example_prediction(model_output) -> torch.Tensor:
    return _DEFAULT_BUILD_EXAMPLE_PREDICTION(model_output)


@contextmanager
def use_local_builds() -> Iterator[None]:
    # 공용 러너는 `main.py`에 두고,
    # 이 템플릿은 교체 가능한 build 함수만 잠시 덮어쓴 뒤 실행을 위임한다.
    # 실행이 끝난 뒤 원래 함수를 복구해 두면 같은 프로세스에서 `main`을 다시 import해서 쓸 때
    # 개인용 build 함수가 전역 상태처럼 남아 버리는 문제를 막을 수 있다.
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
    run_dir = Path(
        os.environ.get(
            "RUN_DIR",
            Path("artifacts")
            / f"decomp_hint_mid_blockgate_nomax_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        )
    )
    resume = resolve_resume_path(run_dir)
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
            num_workers="auto",
            scheduler_timing="after_validation",
            output_dir=run_dir,
            # resume=Path("artifacts/epoch-0001.pt")처럼 지정하면 공용 main.py가
            # 기존 metrics.jsonl을 checkpoint epoch까지 복원해 history plot을 이어 그린다.
            resume=resume,
            save_every_n_epochs=0,
            run_test=True,
            num_examples=10,
            example_mode="best",
            example_splits=["test"],
        )


if __name__ == "__main__":
    main()
