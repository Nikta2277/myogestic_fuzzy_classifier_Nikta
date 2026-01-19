import zarr, numpy as np
from collections import Counter

zarr_path = r".\myogestic\data\datasets\VHI_Dataset_20251217_100044570028_default.zarr"
z = zarr.open(zarr_path, mode="r")

for split in ["training","validation","testing"]:
    g = z[split]
    y = np.asarray(g["class"]).reshape(-1).astype(int)
    c = Counter(y.tolist())
    print("\n==", split, "==")
    for k in sorted(c):
        print(f"class {k}: {c[k]}")
    print("unique:", sorted(set(y.tolist())), "total:", len(y))
