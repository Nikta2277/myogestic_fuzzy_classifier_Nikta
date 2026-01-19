import pickle
import numpy as np

from myogestic.models.definitions import fuzzy_base_models
from myogestic.models.core.zarr_feature_dataset import DatasetInfo, ZarrFeatureDataset

BUNDLE = r"myogestic\data\models\fuzzy_base\VHI_20251217_160309_fuzzy_base_bundle.pkl"
ZARR   = r"myogestic\data\datasets\VHI_Dataset_20251217_100044570028_default.zarr"
INFO   = r"myogestic\data\datasets\VHI_Dataset_20251217_100044570028_default.pkl"
SPLIT  = "testing"

def to_vec(stats_obj, feature_order=None):
    # Case A: already array-like
    if isinstance(stats_obj, (list, tuple, np.ndarray)):
        arr = np.asarray(stats_obj, dtype=np.float32)
        return arr.reshape(-1)

    # Case B: dict keyed by feature names -> concatenate in correct order
    if isinstance(stats_obj, dict):
        if feature_order and all(k in stats_obj for k in feature_order):
            parts = [np.asarray(stats_obj[k], dtype=np.float32).reshape(-1) for k in feature_order]
            return np.concatenate(parts, axis=0)

        # fallback: concatenate values in insertion order (less safe, but better than nothing)
        parts = []
        for k in stats_obj.keys():
            v = stats_obj[k]
            if isinstance(v, dict):
                # one more level deep
                for kk in v.keys():
                    parts.append(np.asarray(v[kk], dtype=np.float32).reshape(-1))
            else:
                parts.append(np.asarray(v, dtype=np.float32).reshape(-1))
        return np.concatenate(parts, axis=0)

    # Unknown type
    return None

print("Bundle:", BUNDLE)
bundle = pickle.load(open(BUNDLE, "rb"))
dsinfo = bundle.get("dataset_information", {})

feature_order = dsinfo.get("feature_key_order") or dsinfo.get("selected_features")
print("feature_order:", feature_order)

mean_vec = to_vec(dsinfo.get("mean"), feature_order)
std_vec  = to_vec(dsinfo.get("std"), feature_order)

print("mean_vec shape:", None if mean_vec is None else mean_vec.shape)
print("std_vec  shape:", None if std_vec  is None else std_vec.shape)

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

    # normalize only if we have matching shapes
    if mean_vec is not None and std_vec is not None and mean_vec.size == x.size and std_vec.size == x.size:
        x = (x - mean_vec) / (std_vec + 1e-8)
    elif i == 0:
        print("WARNING: mean/std vector missing or wrong size -> running WITHOUT normalization!")

    out = fuzzy_base_models.predict(model, x, True)

    # robustly extract class id
    if isinstance(out, (list, tuple, np.ndarray)):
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
