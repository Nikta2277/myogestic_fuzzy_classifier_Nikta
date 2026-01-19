import pickle
import numpy as np

from myogestic.models.definitions import fuzzy_base_models
from myogestic.models.core.zarr_feature_dataset import DatasetInfo, ZarrFeatureDataset

BUNDLE = r"myogestic\data\models\fuzzy_base\VHI_20251217_160309_fuzzy_base_bundle.pkl"
ZARR   = r"myogestic\data\datasets\VHI_Dataset_20251217_100044570028_default.zarr"
INFO   = r"myogestic\data\datasets\VHI_Dataset_20251217_100044570028_default.pkl"
SPLIT  = "testing"

def to_vec(x, feature_order):
    if x is None:
        return None
    if isinstance(x, (list, tuple, np.ndarray)):
        return np.asarray(x, dtype=np.float32).reshape(-1)
    if isinstance(x, dict):
        parts = []
        for k in feature_order:
            v = x.get(k, None)
            if v is None:
                return None
            vv = np.asarray(v, dtype=np.float32).reshape(-1)
            parts.append(vv[:1])
        return np.concatenate(parts, axis=0)
    return None

bundle = pickle.load(open(BUNDLE, "rb"))
dsinfo_bundle = bundle.get("dataset_information", {})
feature_order = dsinfo_bundle.get("feature_key_order") or dsinfo_bundle.get("selected_features")

mean_vec = to_vec(dsinfo_bundle.get("mean"), feature_order)
std_vec  = to_vec(dsinfo_bundle.get("std"),  feature_order)

model_cfg = bundle.get("model_config", {})
num_views = int(model_cfg.get("num_views", 4))
in_dim_per_view = int(model_cfg.get("in_dim_per_view", 32))
D = num_views * in_dim_per_view

print("feature_order:", feature_order)
print("mean_vec:", mean_vec)
print("std_vec :", std_vec)
print("num_views:", num_views, "in_dim_per_view:", in_dim_per_view, "D:", D)

model = fuzzy_base_models.load(BUNDLE, None)
info = DatasetInfo.from_pkl(INFO)
ds = ZarrFeatureDataset(ZARR, info, split=SPLIT, return_views=False)

def run(mode):
    y_true = np.zeros(len(ds), dtype=np.int32)
    y_pred = np.zeros(len(ds), dtype=np.int32)

    for i in range(len(ds)):
        x, y = ds[i]
        x = x.numpy() if hasattr(x, "numpy") else np.asarray(x)
        x = x.astype(np.float32).reshape(-1)

        if mode == "no_norm":
            x_use = x

        elif mode == "norm_feature_major":  # (4,32)
            x2 = x.reshape(num_views, in_dim_per_view)
            x2 = (x2 - mean_vec[:, None]) / (std_vec[:, None] + 1e-8)
            x_use = x2.reshape(-1)

        elif mode == "norm_channel_major":  # (32,4)
            x2 = x.reshape(in_dim_per_view, num_views)
            x2 = (x2 - mean_vec[None, :]) / (std_vec[None, :] + 1e-8)
            x_use = x2.reshape(-1)

        else:
            raise ValueError(mode)

        out = fuzzy_base_models.predict(model, x_use, True)
        pred = int(out[0]) if isinstance(out, (list, tuple, np.ndarray)) else int(out)

        y_true[i] = int(y)
        y_pred[i] = pred

    acc = (y_true == y_pred).mean()
    return acc

for mode in ["no_norm", "norm_feature_major", "norm_channel_major"]:
    try:
        acc = run(mode)
        print(f"{mode}: accuracy={acc:.6f}")
    except Exception as e:
        print(f"{mode}: FAILED -> {e}")
