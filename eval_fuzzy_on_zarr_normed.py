import pickle
import numpy as np

from myogestic.models.definitions import fuzzy_base_models
from myogestic.models.core.zarr_feature_dataset import DatasetInfo, ZarrFeatureDataset

BUNDLE = r"myogestic\data\models\fuzzy_base\VHI_20251217_160309_fuzzy_base_bundle.pkl"
ZARR   = r"myogestic\data\datasets\VHI_Dataset_20251217_100044570028_default.zarr"
INFO   = r"myogestic\data\datasets\VHI_Dataset_20251217_100044570028_default.pkl"
SPLIT  = "testing"

print("Bundle:", BUNDLE)
print("Zarr  :", ZARR)
print("Info  :", INFO)
print("Split :", SPLIT)

bundle = pickle.load(open(BUNDLE, "rb"))
dsinfo_from_bundle = bundle.get("dataset_information", {})

mean = np.asarray(dsinfo_from_bundle.get("mean", []), dtype=np.float32).reshape(-1)
std  = np.asarray(dsinfo_from_bundle.get("std",  []), dtype=np.float32).reshape(-1)

print("mean shape:", mean.shape, "std shape:", std.shape)

model = fuzzy_base_models.load(BUNDLE, None)
info = DatasetInfo.from_pkl(INFO)
ds = ZarrFeatureDataset(ZARR, info, split=SPLIT, return_views=False)

y_true = np.zeros(len(ds), dtype=np.int32)
y_pred = np.zeros(len(ds), dtype=np.int32)

pred_hist = {}

for i in range(len(ds)):
    x, y = ds[i]
    x = x.numpy() if hasattr(x, "numpy") else np.asarray(x)
    x = x.astype(np.float32).reshape(-1)

    # --- IMPORTANT: normalize if shapes match ---
    if mean.size == x.size and std.size == x.size:
        x = (x - mean) / (std + 1e-8)
    else:
        # If mean/std are missing or different shape, print once and continue raw
        if i == 0:
            print("WARNING: mean/std do not match x size -> running without normalization!")

    out = fuzzy_base_models.predict(model, x, True)
    if isinstance(out, (list, tuple)):
        pred = int(out[0])
    else:
        pred = int(out)

    y_true[i] = int(y)
    y_pred[i] = pred
    pred_hist[pred] = pred_hist.get(pred, 0) + 1

acc = (y_true == y_pred).mean()
print("\nAccuracy:", acc)

print("\nPredicted class histogram:")
for k in sorted(pred_hist):
    print(f"  pred {k}: {pred_hist[k]}")

n_classes = int(max(y_true.max(), y_pred.max())) + 1
cm = np.zeros((n_classes, n_classes), dtype=np.int32)
for t, p in zip(y_true, y_pred):
    cm[t, p] += 1

print("\nConfusion matrix (rows=true, cols=pred):")
print(cm)

print("\nPer-class recall:")
for c in range(n_classes):
    denom = cm[c, :].sum()
    rec = (cm[c, c] / denom) if denom > 0 else float("nan")
    print(f"  class {c}: recall={rec:.3f}  (support={denom})")
