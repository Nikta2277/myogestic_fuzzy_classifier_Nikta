import pickle
import numpy as np

from myogestic.models.definitions import fuzzy_base_models
from myogestic.models.core.zarr_feature_dataset import DatasetInfo, ZarrFeatureDataset

BUNDLE = r"myogestic\data\models\fuzzy_base\VHI_20251217_160309_fuzzy_base_bundle.pkl"
ZARR   = r"myogestic\data\datasets\VHI_Dataset_20251217_100044570028_default.zarr"
INFO   = r"myogestic\data\datasets\VHI_Dataset_20251217_100044570028_default.pkl"
SPLIT  = "testing"

print("Bundle:", BUNDLE)
bundle = pickle.load(open(BUNDLE, "rb"))
dsinfo = bundle.get("dataset_information", {})

mean = np.asarray(dsinfo.get("mean"), dtype=np.float32).reshape(-1)  # expecting (4,)
std  = np.asarray(dsinfo.get("std"),  dtype=np.float32).reshape(-1)  # expecting (4,)
print("mean shape:", mean.shape, "std shape:", std.shape)

model_cfg = bundle.get("model_config", {})
num_views = int(model_cfg.get("num_views", 4))
in_dim_per_view = int(model_cfg.get("in_dim_per_view", 32))
D = num_views * in_dim_per_view
print("num_views:", num_views, "in_dim_per_view:", in_dim_per_view, "D:", D)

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

    # --- IMPORTANT: per-view normalization ---
    if x.size == D and mean.size == num_views and std.size == num_views:
        x2 = x.reshape(num_views, in_dim_per_view)  # (4,32) same as return_views=True
        x2 = (x2 - mean[:, None]) / (std[:, None] + 1e-8)
        x = x2.reshape(-1)
    else:
        if i == 0:
            print("WARNING: shapes unexpected -> no normalization applied!",
                  "x.size=", x.size, "mean.size=", mean.size, "std.size=", std.size)

    out = fuzzy_base_models.predict(model, x, True)
    pred = int(out[0]) if isinstance(out, (list, tuple, np.ndarray)) else int(out)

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
