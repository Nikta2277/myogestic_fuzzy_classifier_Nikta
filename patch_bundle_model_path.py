import os, pickle

p = r"myogestic\data\models\fuzzy_base\VHI_20251217_160309_fuzzy_base_bundle.pkl"

with open(p, "rb") as f:
    d = pickle.load(f)

d["model_path"] = os.path.abspath(p)

with open(p, "wb") as f:
    pickle.dump(d, f)

print("Patched bundle. model_path =", d["model_path"])
print("Keys now:", list(d.keys()))
