import os, pickle

p = r"myogestic\data\models\fuzzy_base\VHI_20260115_160722_fuzzy_base_bundle.pkl"

with open(p, "rb") as f:
    d = pickle.load(f)

# 1) model_path (you already did this once, but keep it consistent)
d["model_path"] = os.path.abspath(p)

# 2) visual_interface: move it to top-level (online.py expects it here)
ds_info = d.get("dataset_information", {}) or {}
if "visual_interface" not in d:
    d["visual_interface"] = ds_info.get("visual_interface", "VHI")  # default VHI

# 3) model_params: some loaders expect this key
if "model_params" not in d:
    d["model_params"] = d.get("model_config", {})  # alias

# Optional: sometimes code expects output_system name too
if "output_system" not in d:
    d["output_system"] = d.get("visual_interface", "VHI")

with open(p, "wb") as f:
    pickle.dump(d, f)

print("Patched bundle:")
print(" - model_path      =", d.get("model_path"))
print(" - visual_interface=", d.get("visual_interface"))
print(" - output_system   =", d.get("output_system"))
print(" - model_params keys:", list((d.get("model_params") or {}).keys()))
print("Bundle keys now:", list(d.keys()))
