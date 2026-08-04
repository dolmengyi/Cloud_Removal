"""SEN12MS-CR runner for fixed-memory 2-SAR + 13-band restoration."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import os
from pathlib import Path

import main as shared_main
import tmp_main_decomp_hint as sen_runner
from modules.model.ACA_Net_FdtCrossFixedJointValue_13Band import build_model


def build_local_model():
    return build_model(
        sar_channels=2,
        hsi_channels=13,
        feat_channels=32,
        encoder_depth=2,
        return_details=True,
    )


@contextmanager
def use_local_builds():
    overrides = {
        "build_model": build_local_model,
        "build_optimizer": sen_runner.build_optimizer,
        "build_loss": sen_runner.build_loss,
        "build_metrics": sen_runner.build_metrics,
        "build_best_epoch_selector": sen_runner.build_best_epoch_selector,
        "build_scheduler": sen_runner.build_scheduler,
        "build_scheduler_monitor": sen_runner.build_scheduler_monitor,
        "build_example_output": sen_runner.build_example_output,
        "build_example_prediction": sen_runner.build_example_prediction,
        "build_example_panels": sen_runner.build_example_panels,
    }
    originals = {name: getattr(shared_main, name) for name in overrides}
    for name, override in overrides.items():
        setattr(shared_main, name, override)
    try:
        yield
    finally:
        for name, original in originals.items():
            setattr(shared_main, name, original)


def main() -> None:
    run_name = "aca_fdt_cross_fixed_joint_value_13band"
    dataset_dir = Path(os.environ.get("DATASET_DIR", "data/sen12mscr-v2"))
    run_dir = Path(
        os.environ.get(
            "RUN_DIR",
            Path("artifacts") / f"{run_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        )
    )
    resume = sen_runner.resolve_resume_path(run_dir)
    print("variant: 2sar_13band_fixed_common_key_fixed_joint_value")
    print(f"output_dir: {run_dir}")
    if resume is not None:
        print(f"resume: {resume}")
    with use_local_builds():
        shared_main.main(
            batch_size=int(os.environ.get("ACA_BATCH_SIZE", "8")),
            accum_steps=int(os.environ.get("ACA_ACCUM_STEPS", "2")),
            seed=42,
            max_epochs=int(os.environ.get("ACA_MAX_EPOCHS", "1000")),
            train_max_samples=int(os.environ.get("ACA_TRAIN_MAX_SAMPLES", "107143")),
            val_max_samples=int(os.environ.get("ACA_VAL_MAX_SAMPLES", "7176")),
            test_max_samples=int(os.environ.get("ACA_TEST_MAX_SAMPLES", "7899")),
            streaming=False,
            dataset_dir=dataset_dir,
            num_workers=os.environ.get("ACA_NUM_WORKERS", "auto"),
            scheduler_timing="after_validation",
            output_dir=run_dir,
            resume=resume,
            save_every_n_epochs=int(os.environ.get("ACA_SAVE_EVERY_N_EPOCHS", "30")),
            run_test=True,
            num_examples=20,
            example_mode="after_test",
            example_splits=["test"],
        )


if __name__ == "__main__":
    main()
