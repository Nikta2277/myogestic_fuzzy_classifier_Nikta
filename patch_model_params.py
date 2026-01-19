import pickle, sys
from pathlib import Path

p = Path(sys.argv[1])
if not p.exists():
    raise SystemExit("File not found: " + str(p))

bak = Path(str(p) + ".bak2")
bak.write_bytes(p.read_bytes())

with p.open("rb") as f:
    b = pickle.load(f)

# Required top-level keys
b.setdefault("model_name", "Fuzzy Base Classifier")
b.setdefault("model_type", b.get("model_name", "Fuzzy Base Classifier"))
b.setdefault("model_path", str(p))

# Alias: some MyoGestic versions expect model_params
cfg = b.get("model_config") or b.get("model_params") or {}
b["model_config"] = cfg
b["model_params"] = dict(cfg)

# Sanity check required fields
req = ["num_views", "num_classes", "in_dim_per_view", "hidden_dim"]
missing = [k for k in req if k not in b["model_params"]]
if missing:
    raise SystemExit("Model params missing keys: " + str(missing) +
                     " ; model_params keys=" + str(list(b["model_params"].keys())))

with p.open("wb") as f:
    pickle.dump(b, f)

print("Patched OK")
print(" bundle:", p)
print(" backup:", bak)
print(" model_params keys:", sorted(b["model_params"].keys()))
