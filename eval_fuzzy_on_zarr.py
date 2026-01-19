import numpy as np
from pathlib import Path

from myogestic.models.definitions import fuzzy_base_models
from myogestic.models.core.zarr_feature_dataset import DatasetInfo, ZarrFeatureDataset

BUNDLE = r"myogestic\data\models\fuzzy_base\VHI_20251217_160309_fuzzy_base_bundle.pkl"
ZARR   = r"myogestic\data\datasets\VHI_Dataset_20251217_100044570028_default.zarr"
INFO   = r"myogestic\data\datasets\VHI_Dataset_20251217_100044570028_default.pkl"
SPLIT  = "testing"   # "training" | "validation" | "testing"

print("Bundle:", BUNDLE)
print("Zarr  :", ZARR)
print("Info  :", INFO)
print("Split :", SPLIT)

model = fuzzy_base_models.load(BUNDLE, None)
info = DatasetInfo.from_pkl(INFO)

ds = ZarrFeatureDataset(ZARR, info, split=SPLIT, return_views=False)

y_true = np.zeros(len(ds), dtype=np.int32)
y_pred = np.zeros(len(ds), dtype=np.int32)

# also track how often each class is predicted (collapse check)
pred_hist = {}

for i in range(len(ds)):
    x, y = ds[i]               # x: (128,) typically
    x = x.numpy() if hasattr(x, "numpy") else np.asarray(x)
    y = int(y)

    out = fuzzy_base_models.predict(model, x, True)
    # predict() sometimes returns int, sometimes [int, probs]
    if isinstance(out, (list, tuple)):
        pred = int(out[0])
        probs = out[1] if len(out) > 1 else None
    else:
        pred = int(out)
        probs = None

    y_true[i] = y
    y_pred[i] = pred
    pred_hist[pred] = pred_hist.get(pred, 0) + 1

acc = (y_true == y_pred).mean()
print("\nAccuracy:", acc)

print("\nPredicted class histogram:")
for k in sorted(pred_hist):
    print(f"  pred {k}: {pred_hist[k]}")

# Confusion matrix (no sklearn needed)
n_classes = int(max(y_true.max(), y_pred.max())) + 1
cm = np.zeros((n_classes, n_classes), dtype=np.int32)
for t, p in zip(y_true, y_pred):
    cm[t, p] += 1

print("\nConfusion matrix (rows=true, cols=pred):")
print(cm)

# Per-class recall (how many of each true class are recovered)
print("\nPer-class recall:")
for c in range(n_classes):
    denom = cm[c, :].sum()
    rec = (cm[c, c] / denom) if denom > 0 else float("nan")
    print(f"  class {c}: recall={rec:.3f}  (support={denom})")
