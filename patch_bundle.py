import sys, pickle
from pathlib import Path

REGISTRY_NAME = "Fuzzy Base Classifier"
REQ = ["num_views","num_classes","in_dim_per_view","hidden_dim"]

def main(bundle_path: str):
    p = Path(bundle_path)
    if not p.exists():
        raise SystemExit(f"File not found: {p}")

    # Backup
    bak = p.with_suffix(p.suffix + ".bak")
    bak.write_bytes(p.read_bytes())

    # Load
    with p.open("rb") as f:
        b = pickle.load(f)
    if not isinstance(b, dict):
        raise SystemExit(f"Bundle must be a dict, got {type(b)}")

    # --- Patch top-level keys MyoGestic expects ---
    b.setdefault("model_name", REGISTRY_NAME)
    b.setdefault("model_type", b.get("model_name", REGISTRY_NAME))
    b.setdefault("model_path", str(p))

    # --- Patch model params/config naming differences ---
    cfg = b.get("model_config") or b.get("model_params") or {}
    if not isinstance(cfg, dict):
        cfg = dict(cfg)

    b["model_config"] = cfg
    b["model_params"] = dict(cfg)  # MyoGestic sometimes reads model_params

    # --- Ensure required fields exist ---
    missing = [k for k in REQ if k not in b["model_params"]]
    if missing:
        raise SystemExit(
            f"Model params missing keys: {missing}. "
            f"model_params keys={list(b['model_params'].keys())}"
        )

    # --- Keep dataset info consistent (feature order) ---
    ds = b.get("dataset_information")
    if isinstance(ds, dict):
        order = ds.get("feature_key_order") or ds.get("selected_features")
        if order:
            ds["feature_key_order"] = list(order)
            ds["selected_features"] = list(order)
        b["dataset_information"] = ds

    # Save back
    with p.open("wb") as f:
        pickle.dump(b, f)

    print("Patched OK")
    print("  bundle     =", p)
    print("  backup     =", bak)
    print("  model_name =", b.get("model_name"))
    print("  model_type =", b.get("model_type"))
    print("  model_path =", b.get("model_path"))
    print("  model_params keys =", sorted(b["model_params"].keys()))

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: patch_bundle.py <bundle.pkl>")
    main(sys.argv[1])
