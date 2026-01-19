from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import zarr

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:
    torch = None
    Dataset = object


# -----------------------------
# Config container (from your .pkl)
# -----------------------------
@dataclass
class DatasetInfo:
    selected_features: List[str]                 # e.g. ["Zero Crossings", "Waveform Length", ...]
    feature_key_order: List[str]                 # enforced order (recommended)
    mean: Dict[str, float]                       # scalar per feature (computed on good channels)
    std: Dict[str, float]                        # scalar per feature
    bad_channels: List[int]                      # indices in [0..31]
    num_channels: int = 32

    @staticmethod
    def from_pkl(path: Union[str, Path]) -> "DatasetInfo":
        with open(path, "rb") as f:
            d = pickle.load(f)

        # Your dict may have "feature_key_order" or only "selected_features"
        order = d.get("feature_key_order", d["selected_features"])
        return DatasetInfo(
            selected_features=list(d["selected_features"]),
            feature_key_order=list(order),
            mean=dict(d["mean"]),
            std=dict(d["std"]),
            bad_channels=list(d.get("bad_channels", [])),
            num_channels=32,
        )


# -----------------------------
# Utilities
# -----------------------------
def open_zarr_any(zarr_path: Union[str, Path]) -> zarr.hierarchy.Group:
    """
    Opens:
    - a directory store like ".../dataset.zarr"
    - OR a zipped store like ".../dataset.zarr.zip" (ZipStore)
    """
    zarr_path = str(zarr_path)
    if zarr_path.endswith(".zip"):
        from zarr.storage import ZipStore
        store = ZipStore(zarr_path, mode="r")
        # Most of the time this is enough; if your zip has a top folder, unzip it (simplest).
        return zarr.open_group(store=store, mode="r")
    else:
        return zarr.open(zarr_path, mode="r")


def mask_bad_channels_(x: np.ndarray, bad_channels: List[int]) -> None:
    """
    x shape: (F, 32) or (32,) or (32,1) etc.
    We assume channels axis is the last dimension after we squeeze -> (F,32).
    """
    if not bad_channels:
        return
    bad = [c for c in set(bad_channels) if 0 <= c < x.shape[-1]]
    if bad:
        x[..., bad] = 0.0


def build_feature_vector(
    grp_split: zarr.hierarchy.Group,
    idx: int,
    info: DatasetInfo,
) -> np.ndarray:
    """
    Reads one sample from zarr and returns x shaped (32*F,).
    zarr feature arrays expected: (N, 32, 1)
    """
    feats = []
    emg_grp = grp_split["emg"]

    for key in info.feature_key_order:
        arr = emg_grp[key]  # zarr array
        v = arr[idx]        # shape (32,1)
        v = np.asarray(v)
        v = np.squeeze(v, axis=-1)  # -> (32,)

        # standardize using training mean/std for THIS feature
        mu = float(info.mean[key])
        sd = float(info.std[key]) if float(info.std[key]) > 0 else 1.0
        v = (v - mu) / (sd + 1e-12)

        feats.append(v)

    # stack -> (F, 32)
    X = np.stack(feats, axis=0)
    # mask bad channels -> 0
    mask_bad_channels_(X, info.bad_channels)

    # flatten to (32*F,)
    return X.reshape(-1).astype(np.float32)


def split_into_4_views(x_flat: np.ndarray, F: int) -> np.ndarray:
    """
    x_flat: (32*F,) representing stacked features per channel.
    Returns: (4, 8*F) -> 4 views, each view has 8 channels * F features.
    """
    x = x_flat.reshape(F, 32)  # (F, 32)

    views = []
    for v in range(4):
        ch0, ch1 = 8 * v, 8 * (v + 1)
        block = x[:, ch0:ch1]          # (F, 8)
        views.append(block.reshape(-1))  # (8*F,)
    return np.stack(views, axis=0)     # (4, 8*F)


# -----------------------------
# Torch Dataset
# -----------------------------
class ZarrFeatureDataset(Dataset):
    """
    Provides (x, y) for training.
    x is the standardized + masked feature vector, shape (32*F,)
    y is class id in [0..8]
    """
    def __init__(
        self,
        zarr_path: Union[str, Path],
        info: DatasetInfo,
        split: str = "training",  # "training" | "testing" | "validation"
        return_views: bool = False,
    ):
        super().__init__()
        self.root = open_zarr_any(zarr_path)

        if split not in self.root:
            raise KeyError(f"Split '{split}' not found. Available: {list(self.root.group_keys())}")

        self.split = split
        self.grp = self.root[split]
        self.info = info
        self.return_views = return_views

        # labels: MyoGestic commonly uses "label" (N,1)
        if "label" in self.grp:
            self.y_arr = self.grp["label"]
            self._len = int(self.y_arr.shape[0])
            self._label_mode = "label"
        elif "class" in self.grp:
            self.y_arr = self.grp["class"]
            self._len = int(self.y_arr.shape[0])
            self._label_mode = "class"
        elif "one_hot_class" in self.grp:
            self.y_arr = self.grp["one_hot_class"]
            self._len = int(self.y_arr.shape[0])
            self._label_mode = "one_hot"
        else:
            raise KeyError(
                f"No labels found in split '{split}'. Keys: {list(self.grp.array_keys())}"
            )

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, idx: int) -> Tuple[Any, Any]:
        x = build_feature_vector(self.grp, idx, self.info)  # (32*F,)

        if self._label_mode in ("label", "class"):
            y = int(np.asarray(self.y_arr[idx]).reshape(-1)[0])  # works for (1,), (1,1), etc.
        else:
            oh = np.asarray(self.y_arr[idx])
            y = int(np.argmax(oh))

        if self.return_views:
            F = len(self.info.feature_key_order)
            v = split_into_4_views(x, F=F)  # (4, 8*F)
            if torch is not None:
                return torch.from_numpy(v), torch.tensor(y, dtype=torch.long)
            return v, y

        if torch is not None:
            return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)
        return x, y


# -----------------------------
# Quick sanity check
# -----------------------------
if __name__ == "__main__":
    # Example usage:
    # info = DatasetInfo.from_pkl("VHI_Dataset_..._default.pkl")
    # ds = ZarrFeatureDataset("data/datasets/VHI_Dataset_....zarr", info, split="training", return_views=True)
    # x, y = ds[0]
    # print(x.shape, y)

    pass
