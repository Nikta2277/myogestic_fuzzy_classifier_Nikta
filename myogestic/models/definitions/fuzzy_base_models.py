"""
Fuzzy Base model functions for MyoGestic.
This file is an adapter layer, makes my model to behave similar to the models, used in MyoGestic.Save, Load, Predict.

CHANGES MADE :
1) NEW helper: load_dataset_info_pkl()
   - Loads dataset_information from a dataset .pkl (the one created by MyoGestic dataset creation).
   - Extracts feature_key_order/selected_features from that .pkl.

2) save():
   - If model.dataset_information is missing OR missing feature order,
     it tries to populate/override it from:
       a) model.dataset_info_pkl_path (if you set it in your training script), OR
       b) environment variable MYOGESTIC_DATASET_INFO_PKL (optional)
   - Ensures bundle.dataset_information contains:
       "selected_features" and "feature_key_order" in the dataset .pkl order.
   - Also updates model_config["in_dim_per_view"] accordingly (8 * F).

3) load():
   - Keeps your existing F inference logic.
   - Additionally, if env var MYOGESTIC_DATASET_INFO_PKL is set, it can override
     the loaded bundle's dataset_information feature order (useful if you have an old bundle).

4) predict():
   - Unchanged from your fixed version (returns int, uses feature-major -> view conversion).

IMPORTANT:
- This file ALONE cannot "remove hardcoded feature list" from training, because this module
  does not know your training args.
- What it DOES: makes the bundle robust by injecting the correct feature order at save time,
  provided you give it the dataset info pkl path (best) or set an env var (fallback).
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import torch

from myogestic.models.definitions.fuzzy_base_model import MultiViewFuzzyNet

REGISTRY_NAME = "Fuzzy Base Classifier"


# ----------------------------
# NEW: dataset-info pkl loader
# ----------------------------
def load_dataset_info_pkl(dataset_info_pkl_path: str) -> dict:
    """
    Load dataset information from a MyoGestic-created dataset .pkl.

    Expected keys commonly include:
      - selected_features
      - feature_key_order (preferred if present)
      - mean/std/bad_channels/device_information/visual_interface/zarr_file_path/etc.
    """
    p = Path(dataset_info_pkl_path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset info pkl not found: {p}")

    with p.open("rb") as f:
        data = pickle.load(f)

    if not isinstance(data, dict):
        raise TypeError(f"Dataset info pkl must contain a dict. Got: {type(data)}")

    # Some MyoGestic pkls might store dataset info nested; handle both.
    # Preferred: top-level has 'feature_key_order' / 'selected_features'
    if "feature_key_order" in data or "selected_features" in data:
        return data

    # Fallback: some bundles store under dataset_information
    if "dataset_information" in data and isinstance(data["dataset_information"], dict):
        return data["dataset_information"]

    raise KeyError(
        "Could not find 'feature_key_order' or 'selected_features' in dataset info pkl."
    )


def _get_feature_order_from_dsinfo(dsinfo: dict) -> list[str]:
    order = dsinfo.get("feature_key_order") or dsinfo.get("selected_features")
    if not order:
        raise KeyError("Dataset info missing feature_key_order/selected_features.")
    # ensure list[str]
    return list(order)


def _infer_F_from_dataset_info(dataset_information: Optional[dict]) -> Optional[int]:
    """
    Infer number of features F from dataset_information.
    If order exists, F = len(feature_key_order or selected_features).
    """
    if not dataset_information:
        return None
    order = dataset_information.get("feature_key_order") or dataset_information.get("selected_features")
    if not order:
        return None
    return int(len(order))


def save(model_path: str, model: torch.nn.Module) -> str:
    """
    Save model bundle.

    CHANGED:
    - Inject/override dataset_information feature order from dataset .pkl if provided.
      Priority:
        1) model.dataset_info_pkl_path attribute (recommended to set in your training script)
        2) env var MYOGESTIC_DATASET_INFO_PKL (fallback)
        3) existing model.dataset_information (as-is)
    """
    p = Path(model_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    # Start from whatever training attached
    ds_info = getattr(model, "dataset_information", None)

    # (CHANGED) allow save-time injection from dataset .pkl
    dataset_info_pkl_path = getattr(model, "dataset_info_pkl_path", None) or os.getenv(
        "MYOGESTIC_DATASET_INFO_PKL", ""
    )

    if dataset_info_pkl_path:
        try:
            ds_from_pkl = load_dataset_info_pkl(dataset_info_pkl_path)
            feature_order = _get_feature_order_from_dsinfo(ds_from_pkl)

            # Merge: keep existing ds_info but force order keys to match dataset .pkl
            if not isinstance(ds_info, dict):
                ds_info = {}
            ds_info = {**ds_info, **ds_from_pkl}
            ds_info["selected_features"] = list(feature_order)
            ds_info["feature_key_order"] = list(feature_order)

            # Also ensure in_dim_per_view reflects this feature count
            F = len(feature_order)
            cfg = getattr(model, "model_config", None)
            if isinstance(cfg, dict):
                cfg = dict(cfg)
                cfg["in_dim_per_view"] = 8 * F
                model.model_config = cfg
        except Exception as e:
            # Don't hard fail saving; but keep info in bundle
            # (you'll see this if something goes wrong)
            if not isinstance(ds_info, dict):
                ds_info = {}
            ds_info["_dataset_info_pkl_injection_error"] = str(e)

    bundle = {
        # ✅ this MUST match CONFIG_REGISTRY key
        "model_name": REGISTRY_NAME,
        "model_type": REGISTRY_NAME,  # keep for backward compatibility

        "model_config": getattr(model, "model_config", None),
        "state_dict": model.state_dict(),

        # used by dataset.set_online_parameters()
        "dataset_information": ds_info,

        "metrics": getattr(model, "metrics", None),
    }
    with open(p, "wb") as f:
        pickle.dump(bundle, f)
    return str(p)


def load(model_path: str, model: Any) -> torch.nn.Module:
    """
    Load fuzzy base bundle.

    CHANGED (optional behavior):
    - If env var MYOGESTIC_DATASET_INFO_PKL is set, it can override bundle's
      dataset_information["feature_key_order"/"selected_features"] (useful for old bundles).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(model_path, "rb") as f:
        bundle = pickle.load(f)

    cfg = bundle.get("model_config", {}) or {}
    ds_info = bundle.get("dataset_information", None)

    # (CHANGED) optional: override ds_info order from a dataset .pkl if user sets env var
    override_pkl = os.getenv("MYOGESTIC_DATASET_INFO_PKL", "")
    if override_pkl:
        try:
            ds_from_pkl = load_dataset_info_pkl(override_pkl)
            feature_order = _get_feature_order_from_dsinfo(ds_from_pkl)
            if not isinstance(ds_info, dict):
                ds_info = {}
            ds_info = {**ds_info, **ds_from_pkl}
            ds_info["selected_features"] = list(feature_order)
            ds_info["feature_key_order"] = list(feature_order)
        except Exception:
            # ignore override if it fails
            pass

    # ✅ if in_dim_per_view is placeholder, recompute it from dataset features
    F = _infer_F_from_dataset_info(ds_info)
    if F is not None:
        cfg["in_dim_per_view"] = 8 * F  # 8 channels per view

    required = ["num_views", "num_classes", "in_dim_per_view", "hidden_dim"]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise KeyError(f"Bundle model_config missing keys: {missing}. Got: {list(cfg.keys())}")

    net = MultiViewFuzzyNet(
        num_views=int(cfg["num_views"]),
        in_dim_per_view=int(cfg["in_dim_per_view"]),
        hidden_dim=int(cfg["hidden_dim"]),
        num_classes=int(cfg["num_classes"]),
        dropout=float(cfg.get("dropout", 0.0)),
    ).to(device)

    net.load_state_dict(bundle["state_dict"], strict=True)
    net.eval().requires_grad_(False)

    # attach metadata for MyoGesticModelInterface to read
    net.model_config = cfg
    net.dataset_information = ds_info
    net.metrics = bundle.get("metrics", None)

    #  MyoGestic has what it expects
    net.model_path = model_path
    net.model_name = REGISTRY_NAME
    net.model_config = cfg
    net.dataset_information = ds_info
    net.metrics = bundle.get("metrics", None)

    net.model_path = model_path
    net.model_name = REGISTRY_NAME
    net.is_classifier = True

    return net


def train(*args, **kwargs) -> None:
    raise NotImplementedError(
        "Fuzzy Base training is done via Step-3 (train_fuzzy_optuna.py). "
        "Use the exported bundle .pkl and load it in the GUI."
    )


def _flat_to_views_feature_major(x_flat: np.ndarray, F: int) -> np.ndarray:
    """
    Convert a single flat feature-major vector to view-major (4, 8*F).

    x_flat: (D,) where D = 32*F in FEATURE-MAJOR order:
        [feat1 ch0..31 | feat2 ch0..31 | ... | featF ch0..31]

    returns: (4, 8*F) with each view containing its 8 channels across all features.
    """
    x = x_flat.reshape(F, 32)  # (F, 32)
    views = []
    for v in range(4):
        ch0, ch1 = 8 * v, 8 * (v + 1)
        block = x[:, ch0:ch1]            # (F, 8)
        views.append(block.reshape(-1))  # (8*F,)
    return np.stack(views, axis=0)       # (4, 8*F)


def predict(model: torch.nn.Module, input: np.ndarray, is_classifier: bool):
    """
    Predict using the fuzzy base classifier.

    IMPORTANT:
    - Returns ONLY int class id (hashable), not [pred, probs].
      This fixes: TypeError: unhashable type: 'list' in output systems.

    - Correctly interprets FEATURE-MAJOR flat vectors by converting them to (B,4,8*F)
      using _flat_to_views_feature_major().
    """
    if not is_classifier:
        return None

    x = np.asarray(input)

    # robust squeeze: handle (1,128,1), (128,1), etc.
    x = np.squeeze(x)

    # Accept either:
    # - flat vector(s): (D,) or (B,D)
    # - already view-shaped: (B,4,dim)
    if x.ndim == 1:
        x = x[None, :]  # (B=1, D)

    if x.ndim == 3:
        # Assume already (B,4,dim). (No conversion needed.)
        x_views = x
    elif x.ndim == 2:
        B, D = x.shape
        # FEATURE-MAJOR flat vectors must be multiple of 32 channels
        if D % 32 != 0:
            raise ValueError(
                f"Expected flat feature vector length D to be multiple of 32 (channels). Got D={D}"
            )
        F = D // 32  # number of features
        # convert feature-major flat -> (B,4,8*F)
        x_views = np.stack([_flat_to_views_feature_major(x[i], F) for i in range(B)], axis=0)
    else:
        raise ValueError(f"Unexpected input shape after squeeze: {x.shape}")

    device = next(model.parameters()).device
    xt = torch.from_numpy(x_views).to(device=device, dtype=torch.float32)

    with torch.inference_mode():
        p = model(xt)

    pred = int(torch.argmax(p, dim=-1)[0].item())
    return pred


def predict_proba(
    model: torch.nn.Module, input: np.ndarray, is_classifier: bool
) -> Union[np.ndarray, None]:
    """
    Get prediction probabilities from the fuzzy classifier.

    Parameters
    ----------
    model : torch.nn.Module
        The fuzzy model.
    input : np.ndarray
        Input array. Shape (1, D, 1) flat feature-major where D = 32*F,
        or (B, 4, 8*F) pre-shaped view-major. Returns None if shape is invalid.
    is_classifier : bool
        Whether the model is a classifier.

    Returns
    -------
    Union[np.ndarray, None]
        Probability vector of shape (num_classes,), or None if not a classifier
        or input shape is invalid.
    """
    if not is_classifier:
        return None

    x = np.asarray(input)
    x = np.squeeze(x)
    if x.ndim == 1:
        x = x[None, :]

    if x.ndim == 3:
        x_views = x
    elif x.ndim == 2:
        B, D = x.shape
        if D % 32 != 0:
            return None
        F = D // 32
        x_views = np.stack(
            [_flat_to_views_feature_major(x[i], F) for i in range(B)], axis=0
        )
    else:
        return None

    device = next(model.parameters()).device
    xt = torch.from_numpy(x_views).to(device=device, dtype=torch.float32)

    #with torch.inference_mode():
        #logits = model(xt)

    #probs = torch.softmax(logits, dim=-1)
    #return probs[0].cpu().numpy()

    with torch.inference_mode():
        probs = model(xt)

    return probs[0].cpu().numpy()