"""
Patch a Fuzzy Base Classifier bundle so that MyoGestic can load it.

This script replaces the PowerShell patch_bundle.py workflow.

It:
1. Creates a backup: bundle.pkl.bak
2. Ensures model_name/model_type/model_path exist
3. Ensures model_config and model_params are both present
4. Checks required model parameters
5. Keeps selected_features and feature_key_order consistent
"""

from __future__ import annotations

import pickle
from pathlib import Path


REGISTRY_NAME = "Fuzzy Base Classifier"
REQUIRED_MODEL_KEYS = ["num_views", "num_classes", "in_dim_per_view", "hidden_dim"]


# -------------------------------------------------
# Change this path to your trained bundle
# -------------------------------------------------
BUNDLE_PATH = Path(
    r"C:\Users\yh02ymyr\Desktop\myogestic2\MyoGestic\myogestic\data\models\fuzzy_base\VHI_20260630_101503_fuzzy_base_bundle.pkl"
)


def patch_bundle(bundle_path: Path) -> None:
    if not bundle_path.exists():
        raise FileNotFoundError(f"Bundle file not found: {bundle_path}")

    # Backup
    backup_path = bundle_path.with_suffix(bundle_path.suffix + ".bak")
    backup_path.write_bytes(bundle_path.read_bytes())

    print("\n==============================")
    print("Loading bundle")
    print("==============================")
    print("Bundle:", bundle_path)
    print("Backup:", backup_path)

    with bundle_path.open("rb") as f:
        bundle = pickle.load(f)

    if not isinstance(bundle, dict):
        raise TypeError(f"Bundle must be a dict, got {type(bundle)}")

    # -------------------------------------------------
    # Patch top-level keys expected by MyoGestic
    # -------------------------------------------------
    bundle.setdefault("model_name", REGISTRY_NAME)
    bundle.setdefault("model_type", bundle.get("model_name", REGISTRY_NAME))
    bundle.setdefault("model_path", str(bundle_path))

    # -------------------------------------------------
    # Patch model_config / model_params naming differences
    # -------------------------------------------------
    cfg = bundle.get("model_config") or bundle.get("model_params") or {}

    if not isinstance(cfg, dict):
        cfg = dict(cfg)

    bundle["model_config"] = cfg
    bundle["model_params"] = dict(cfg)

    # -------------------------------------------------
    # Check required fields
    # -------------------------------------------------
    missing = [k for k in REQUIRED_MODEL_KEYS if k not in bundle["model_params"]]

    if missing:
        raise KeyError(
            f"Model params missing keys: {missing}\n"
            f"Available model_params keys: {list(bundle['model_params'].keys())}"
        )

    # -------------------------------------------------
    # Keep dataset feature order consistent
    # -------------------------------------------------
    dataset_info = bundle.get("dataset_information")

    if isinstance(dataset_info, dict):
        order = dataset_info.get("feature_key_order") or dataset_info.get("selected_features")

        if order:
            dataset_info["feature_key_order"] = list(order)
            dataset_info["selected_features"] = list(order)

        bundle["dataset_information"] = dataset_info

    # -------------------------------------------------
    # Save patched bundle
    # -------------------------------------------------
    with bundle_path.open("wb") as f:
        pickle.dump(bundle, f)

    print("\n==============================")
    print("Patched OK")
    print("==============================")
    print("Bundle:", bundle_path)
    print("Backup:", backup_path)
    print("model_name:", bundle.get("model_name"))
    print("model_type:", bundle.get("model_type"))
    print("model_path:", bundle.get("model_path"))
    print("model_params keys:", sorted(bundle["model_params"].keys()))

    dataset_info = bundle.get("dataset_information")
    if isinstance(dataset_info, dict):
        print("dataset_information keys:", sorted(dataset_info.keys()))

        order = dataset_info.get("feature_key_order") or dataset_info.get("selected_features")
        if order:
            print("Feature order:", list(order))
        else:
            print("Warning: No feature_key_order or selected_features found.")
    else:
        print("Warning: No dataset_information found.")


def main() -> None:
    patch_bundle(BUNDLE_PATH)


if __name__ == "__main__":
    main()