from pathlib import Path
import json
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import main as shared_main
import tmp_main_decomp_hint_mid as run


RUN_DIR = Path("artifacts/decomp_hint_mid_20260729_112716")
CHECKPOINT = RUN_DIR / "best.pt"
BEST_JSON = RUN_DIR / "best.json"


def main() -> None:
    best_epoch = int(json.loads(BEST_JSON.read_text(encoding="utf-8"))["epoch"])
    with run.use_local_builds():
        shared_main.main(
            batch_size=8,
            accum_steps=2,
            seed=42,
            max_epochs=best_epoch,
            train_max_samples=9500,
            val_max_samples=1188,
            test_max_samples=1188,
            streaming=False,
            dataset_dir=Path("data/sen12mscr-v2"),
            num_workers=0,
            scheduler_timing="after_validation",
            output_dir=RUN_DIR,
            resume=CHECKPOINT,
            save_every_n_epochs=0,
            run_test=True,
            num_examples=0,
            example_mode="best",
            example_splits=["test"],
        )


if __name__ == "__main__":
    main()
