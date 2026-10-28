"""Four-view dataset and on-the-fly augmentation (Appendix A, Table 6)."""
from __future__ import annotations

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

_ALB_MAJOR = int(A.__version__.split(".")[0])


def build_augmentation(aug: dict) -> A.Compose:
    """Table 6: geometric (p=.5), intensity (p=.5), Gaussian noise (p=.3), CLAHE (p=.4).

    Works on uint8 images; written for albumentations 1.x and 2.x.
    """
    if _ALB_MAJOR >= 2:
        noise = A.GaussNoise(std_range=tuple(aug["noise_std"]), p=aug["noise_p"])
    else:
        lo, hi = (s * 255.0 for s in aug["noise_std"])
        noise = A.GaussNoise(var_limit=(lo ** 2, hi ** 2), p=aug["noise_p"])
    g = [int(round(x * 100)) for x in aug["gamma"]]          # RandomGamma uses percent
    return A.Compose([
        A.Affine(rotate=(-aug["rotation_deg"], aug["rotation_deg"]),
                 translate_percent=(-aug["shift_frac"], aug["shift_frac"]),
                 scale=(1 - aug["scale_frac"], 1 + aug["scale_frac"]), p=aug["geometric_p"]),
        A.Sequential([
            A.RandomBrightnessContrast(brightness_limit=aug["brightness"], contrast_limit=aug["contrast"], p=1.0),
            A.RandomGamma(gamma_limit=(g[0], g[1]), p=1.0),
        ], p=aug["intensity_p"]),
        noise,
        A.CLAHE(clip_limit=aug["clahe_clip"], p=aug["clahe_p"]),
    ])


class MultiViewMammoDataset(Dataset):
    """Returns (views (4,1,H,W) float in [0,1], label float, index)."""

    def __init__(self, cases: pd.DataFrame, views: list[str], image_size: int = 224, augment: A.Compose | None = None):
        self.paths = cases[views].to_numpy()
        self.labels = cases["label"].to_numpy(dtype=np.float32)
        self.size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def _load(self, path: str) -> np.ndarray:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(path)
        if img.shape != (self.size, self.size):
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        if self.augment is not None:
            img = self.augment(image=img)["image"]   # each view augmented independently
        return img

    def __getitem__(self, i: int):
        views = np.stack([self._load(p) for p in self.paths[i]]).astype(np.float32) / 255.0
        return torch.from_numpy(views).unsqueeze(1), torch.tensor(self.labels[i]), i
