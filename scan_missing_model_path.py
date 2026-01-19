import pickle
from pathlib import Path

root = Path("myogestic/data")
bad = []

for p in root.rglob("*.pkl"):
    try:
        obj = pickle.load(open(p, "rb"))
    except Exception:
        continue

    if isinstance(obj, dict):
        # looks like a model bundle / model-info dict but missing model_path
        if ("model_name" in obj or "model_type" in obj) and ("model_path" not in obj):
            bad.append(p)

print("Found", len(bad), "pkl(s) that look like models but miss 'model_path':")
for p in bad:
    print(" -", p)
