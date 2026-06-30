import os

import numpy as np
import torch
from torch.utils.data import Dataset


class AMCA3DCubeDataset(Dataset):
    """
    Dataset for AMCA3D cubes stored as .npz files.

    Required keys in each file:
    - x: input cube, shape [C_in, D, H, W]
    - boundary: binary boundary target, shape [D, H, W] or [1, D, H, W]
    - quat: quaternion target, shape [4, D, H, W]

    Optional keys:
    - occupancy: binary occupancy target, shape [D, H, W] or [1, D, H, W]
    - valid: valid mask for quaternion loss, shape [D, H, W] or [1, D, H, W]
    - grain_id: integer grain IDs, shape [D, H, W]
    """

    def __init__(self, dataset_dir, transform=None):
        self.dataset_dir = dataset_dir
        self.transform = transform
        self.samples = sorted(
            [os.path.join(dataset_dir, p) for p in os.listdir(dataset_dir) if p.endswith(".npz")]
        )
        if not self.samples:
            raise ValueError("No .npz samples found in dataset_dir")

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _ensure_channel_first(arr):
        if arr.ndim == 3:
            return np.expand_dims(arr, axis=0)
        return arr

    def __getitem__(self, idx):
        data = np.load(self.samples[idx])

        x = data["x"].astype(np.float32)
        boundary = self._ensure_channel_first(data["boundary"]).astype(np.float32)
        quat = data["quat"].astype(np.float32)

        occupancy = data["occupancy"].astype(np.float32) if "occupancy" in data else np.ones_like(boundary)
        occupancy = self._ensure_channel_first(occupancy)

        valid = data["valid"].astype(np.float32) if "valid" in data else np.ones_like(boundary)
        valid = self._ensure_channel_first(valid)

        grain_id = data["grain_id"].astype(np.int64) if "grain_id" in data else np.zeros(boundary.shape[1:], dtype=np.int64)

        sample = {
            "x": torch.from_numpy(x),
            "occupancy": torch.from_numpy(occupancy),
            "boundary": torch.from_numpy(boundary),
            "quat": torch.from_numpy(quat),
            "valid": torch.from_numpy(valid),
            "grain_id": torch.from_numpy(grain_id),
        }

        if self.transform is not None:
            sample = self.transform(sample)

        return sample
