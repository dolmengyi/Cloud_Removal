# Decomp Hint Mid Experiments

This project uses `uv` for dependency management.

## Main Training Entry Points

- `tmp_main_decomp_hint.py`: Decomp hint baseline.
- `tmp_main_decomp_hint_mid.py`: Learnable scalar mid-feature injection at ACA blocks 8 and 12.
- `tmp_main_decomp_hint_mid_blockgate_nomax.py`: Separate learnable block gates without the `0.1` scale cap.
- `tmp_main_decomp_hint_mid_const02.py`: Fixed `0.02` mid-feature injection.
- `tmp_main_decomp_hint_common.py`: HSI complement hint plus common feature hint input.

## Run

```bash
uv sync
RUN_DIR=artifacts/decomp_hint_mid_$(date +%Y%m%d_%H%M%S) uv run python tmp_main_decomp_hint_mid.py
```

## Test Current Best

```bash
python scripts/test_decomp_hint_mid_best.py
```

## Data

Place the SEN12MS-CR-V2 local dataset at:

```text
data/sen12mscr-v2
```

The training scripts use:

```text
train_max_samples=9500
val_max_samples=1188
test_max_samples=1188
```
