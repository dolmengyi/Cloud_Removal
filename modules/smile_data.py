from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from cr_train import Trainer
from cr_train.data.dataset import seed_worker


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "data" / "smile-cr"

_SPLIT_DIRS = {
    "train": ("TrainData", "TrainData"),
    "validation": ("ValData", "ValData"),
    "test": ("TestData", "TestData"),
}
_CLOUDY_DIR = "CloudLandsat_2020"
_TARGET_DIR = "Landsat-8_2020"
_SAR_DIR = "Sentinel-1_2020-De"

# SMILE-CR은 모든 modality를 [0, 1]로 제공한다. 기존 SEN12MS-CR loader의
# optical [0, 5], SAR [0, 2] 범위와 맞춰 모델과 loss/metric 설정을 유지한다.
_OPTICAL_SCALE = 5.0
_SAR_SCALE = 2.0


class SmileDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        *,
        dataset_root: Path,
        split: str,
        training: bool,
        seed: int,
        epoch: int,
        crop_size: int | None,
        random_flip: bool,
        random_rot90: bool,
        max_samples: int | None,
    ) -> None:
        if split not in _SPLIT_DIRS:
            raise ValueError(f"unsupported SMILE split: {split}")
        split_root = dataset_root.joinpath(*_SPLIT_DIRS[split])
        self.cloudy_root = split_root / _CLOUDY_DIR
        self.target_root = split_root / _TARGET_DIR
        self.sar_root = split_root / _SAR_DIR
        self.split = split
        self.training = bool(training)
        self.seed = int(seed)
        self.epoch = int(epoch)
        # OS-MambaDiff의 SMILE-CR 프로토콜과 같이 전체 512x512 장면을
        # train/validation/test 모두 256x256으로 축소한다.
        del crop_size
        self.resize_size = 256
        self.random_flip = bool(random_flip and training)
        self.random_rot90 = bool(random_rot90 and training)

        for path in (self.cloudy_root, self.target_root, self.sar_root):
            if not path.is_dir():
                raise FileNotFoundError(f"missing SMILE modality directory: {path}")

        cloudy_names = {path.name for path in self.cloudy_root.glob("*.tif")}
        target_names = {path.name for path in self.target_root.glob("*.tif")}
        sar_names = {path.name for path in self.sar_root.glob("*.tif")}
        if not cloudy_names or cloudy_names != target_names or cloudy_names != sar_names:
            raise ValueError(
                f"SMILE modalities are not one-to-one for {split}: "
                f"cloudy={len(cloudy_names)}, target={len(target_names)}, sar={len(sar_names)}"
            )

        names = sorted(cloudy_names)
        if max_samples is not None:
            names = names[: min(len(names), int(max_samples))]
        self.names = names

    def __len__(self) -> int:
        return len(self.names)

    @staticmethod
    def _read_chw(path: Path, *, channels: int, scale: float) -> torch.Tensor:
        array = tifffile.imread(path)
        if array.shape != (512, 512, channels):
            raise ValueError(f"unexpected TIFF shape for {path}: {array.shape}")
        array = np.nan_to_num(array, nan=0.0, posinf=1.0, neginf=0.0)
        array = np.clip(array, 0.0, 1.0)
        chw = np.ascontiguousarray(array.transpose(2, 0, 1), dtype=np.float32)
        return torch.from_numpy(chw).mul_(scale)

    def _transform(
        self,
        sar: torch.Tensor,
        cloudy: torch.Tensor,
        target: torch.Tensor,
        *,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch * len(self) + index)
        tensors = [sar, cloudy, target]

        tensors = [
            F.interpolate(
                tensor.unsqueeze(0),
                size=(self.resize_size, self.resize_size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ).squeeze(0)
            for tensor in tensors
        ]

        if self.random_flip and bool(torch.randint(2, (1,), generator=generator)):
            tensors = [tensor.flip(-1) for tensor in tensors]
        if self.random_flip and bool(torch.randint(2, (1,), generator=generator)):
            tensors = [tensor.flip(-2) for tensor in tensors]
        if self.random_rot90:
            k = int(torch.randint(4, (1,), generator=generator))
            if k:
                tensors = [torch.rot90(tensor, k, (-2, -1)) for tensor in tensors]

        return tensors[0], tensors[1], tensors[2]

    def __getitem__(self, index: int) -> dict[str, Any]:
        name = self.names[index]
        sar = self._read_chw(self.sar_root / name, channels=2, scale=_SAR_SCALE)
        cloudy = self._read_chw(self.cloudy_root / name, channels=6, scale=_OPTICAL_SCALE)
        target = self._read_chw(self.target_root / name, channels=6, scale=_OPTICAL_SCALE)
        sar, cloudy, target = self._transform(sar, cloudy, target, index=index)
        return {
            "sar": sar,
            "cloudy": cloudy,
            "target": target,
            "meta": {"filename": name, "split": self.split},
        }


class SmileTrainer(Trainer):
    """Keep the cr-train loop and replace only its SEN12 block loader."""

    def _ensure_split_data(self, *, split: str, max_samples: int | None) -> None:
        del split, max_samples

    def _ensure_training_startup_data(self) -> None:
        return

    def _build_loader(
        self,
        *,
        split: str,
        max_samples: int | None,
        training: bool,
        epoch_index: int,
    ) -> tuple[DataLoader, int]:
        dataset = SmileDataset(
            dataset_root=self.dataset_root,
            split=split,
            training=training,
            seed=self.seed,
            epoch=epoch_index,
            crop_size=self.train_crop_size,
            random_flip=self.train_random_flip,
            random_rot90=self.train_random_rot90,
            max_samples=max_samples,
        )
        generator = torch.Generator().manual_seed(self.seed + epoch_index)
        loader_kwargs: dict[str, Any] = {
            "dataset": dataset,
            "batch_size": self.batch_size,
            "shuffle": training,
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "drop_last": self.drop_last if training else False,
            "worker_init_fn": seed_worker,
            "generator": generator,
        }
        if self.num_workers > 0:
            loader_kwargs.update(
                multiprocessing_context=self.multiprocessing_context,
                prefetch_factor=self.prefetch_factor,
                persistent_workers=self.persistent_workers,
            )
        loader = DataLoader(**loader_kwargs)
        total_batches = math.floor(len(dataset) / self.batch_size) if loader.drop_last else math.ceil(
            len(dataset) / self.batch_size
        )
        return loader, total_batches

