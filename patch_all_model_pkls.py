import os, pickle
from pathlib import Path

root = Path("myogestic/data")
patched = 0
scanned = 0

for p in root.rglob("*.pkl"):
    try:
        obj = pickle.load(open(p, "rb"))
    except Exception:
        continue

    if not isinstance(obj, dict):
        continue

    # only touch things that look like model bundles / model-info dicts
    if ("model_name" not in obj) and ("model_type" not in obj):
        continue

    scanned += 1
    changed = False

    # 1) model_path
    if "model_path" not in obj:
        obj["model_path"] = str(p.resolve())
        changed = True

    # 2) model_params (what MyoGestic complains about now)
    if "model_params" not in obj:
        # best guess: GUI expects the hyperparams/config dict here
        obj["model_params"] = obj.get("model_config", {}) or {}
        changed = True

    if changed:
        # backup once
        bak = p.with_suffix(p.suffix + ".bak")
        if not bak.exists():
            bak.write_bytes(p.read_bytes())

        with open(p, "wb") as f:
            pickle.dump(obj, f)

        patched += 1
        print("PATCHED:", p)

print(f"\nScanned model-like pkls: {scanned}")
print(f"Patched: {patched}")
