import pickle, sys
from pathlib import Path

p = Path(sys.argv[1])
if not p.exists():
    raise SystemExit(f"File not found: {p}")

bak = Path(str(p) + ".bak")
bak.write_bytes(p.read_bytes())

with p.open("rb") as f:
    b = pickle.load(f)

b.setdefault("model_name", "Fuzzy Base Classifier")
b.setdefault("model_type", b.get("model_name", "Fuzzy Base Classifier"))
b["model_path"] = str(p)

ds = b.get("dataset_information")
if isinstance(ds, dict):
    order = ds.get("feature_key_order") or ds.get("selected_features")
    if order:
        ds["feature_key_order"] = list(order)
        ds["selected_features"] = list(order)
    b["dataset_information"] = ds

with p.open("wb") as f:
    pickle.dump(b, f)

print("Patched OK")
print(" bundle :", p)
print(" backup :", bak)
print(" model_path:", b.get("model_path"))
