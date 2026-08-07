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

from modules.loss_fn import make_clear_net_loss_fn
from modules.metrics import MAE, PSNR, SAM, SSIM
from modules.model.ACA_Net_BaselineSmile import ACA_BaselineNet
from modules.smile_data import DATASET_ROOT, SmileTrainer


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
    # 원본 ACA baseline: Sentinel-1 SAR 2채널 + Landsat-8 6밴드만 입력한다.
    return ACA_BaselineNet(
        sar_channels=2,
        hsi_channels=6,
        feat_channels=32,
        aca_layers=16,
        alpha=0.1,
        return_details=True,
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

    return {
        "mae": mae,
        "psnr": psnr,
        "ssim": ssim,
        "sam": sam,
    }


def build_best_epoch_selector() -> shared_main.BestEpochSelector:
    return shared_main.BestEpochSelector(
        name="val_psnr",
        mode="max",
        # finalize_summary() pops "loss" to the top level but leaves every
        # other metric (psnr, mae, ssim, sam) nested under "metrics".
        score_fn=lambda record: float(record["val"]["metrics"]["psnr"]),
    )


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
    if isinstance(model_output, dict):
        residual = model_output.get("residual")
        aca_input = model_output.get("aca_input")
        common_feat = model_output.get("common_feat")
        sar_complement_feat = model_output.get("sar_complement_feat")
        hsi_complement_feat = model_output.get("hsi_complement_feat")
        hsi_hint = model_output.get("hsi_hint")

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

    return (
        ("Cloudy RGB", cloudy_rgb, None),
        ("Prediction RGB", prediction_rgb, None),
        ("Target RGB", target_rgb, None),
        ("SAR Mean", sar_map, "gray"),
        ("Common Mean", common_map, "gray"),
        ("SAR Comp Mean", sar_complement_map, "gray"),
        ("HSI Comp Mean", hsi_complement_map, "gray"),
        ("HSI Hint8", hsi_hint_map, "gray"),
        ("ACA Input Mean", aca_input_map, "gray"),
        ("Residual Mean", residual_rgb, "gray"),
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
    output_dir: str | Path = Path("artifacts/aca_baseline_smile"),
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
) -> Trainer:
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
    # 공용 러너는 `main.py`에 두고,
    # 이 템플릿은 교체 가능한 build 함수만 잠시 덮어쓴 뒤 실행을 위임한다.
    # 실행이 끝난 뒤 원래 함수를 복구해 두면 같은 프로세스에서 `main`을 다시 import해서 쓸 때
    # 개인용 build 함수가 전역 상태처럼 남아 버리는 문제를 막을 수 있다.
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
            Path("artifacts") / f"aca_baseline_smile_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        )
    )
    resume = resolve_resume_path(run_dir)
    print(f"output_dir: {run_dir}")
    if resume is not None:
        print(f"resume: {resume}")
    with use_local_builds():
        shared_main.main(
            batch_size=int(os.environ.get("ACA_BATCH_SIZE", "8")),
            accum_steps=int(os.environ.get("ACA_ACCUM_STEPS", "2")),
            seed=42,
            max_epochs=1000,
            train_max_samples=53572,
            val_max_samples=3588,
            test_max_samples=3588,
            streaming=False,
            dataset_dir=DATASET_ROOT,
            num_workers=2,
            scheduler_timing="after_validation",
            output_dir=run_dir,
            # resume=Path("artifacts/epoch-0001.pt")처럼 지정하면 공용 main.py가
            # 기존 metrics.jsonl을 checkpoint epoch까지 복원해 history plot을 이어 그린다.
            resume=resume,
            save_every_n_epochs=50,
            run_test=True,
            num_examples=20,
            example_mode="after_test",
            example_splits=["test"],
        )


if __name__ == "__main__":
    main()
