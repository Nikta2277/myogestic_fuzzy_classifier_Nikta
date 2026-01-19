import numpy as np
from myogestic.models.definitions import fuzzy_base_models
from myogestic.models.core.zarr_feature_dataset import DatasetInfo, ZarrFeatureDataset

bundle = r"myogestic\data\models\fuzzy_base\VHI_20251217_160309_fuzzy_base_bundle.pkl"
print("Using bundle:", bundle)

model = fuzzy_base_models.load(bundle, None)
print("Loaded model OK")

info = DatasetInfo.from_pkl(r"myogestic\data\datasets\VHI_Dataset_20251217_100044570028_default.pkl")

ds_flat  = ZarrFeatureDataset(r"myogestic\data\datasets\VHI_Dataset_20251217_100044570028_default.zarr",
                             info, split="testing", return_views=False)
x_flat, y = ds_flat[0]
x_flat = x_flat.numpy() if hasattr(x_flat,"numpy") else np.asarray(x_flat)
print("x_flat shape:", x_flat.shape, "y:", int(y))

ds_view  = ZarrFeatureDataset(r"myogestic\data\datasets\VHI_Dataset_20251217_100044570028_default.zarr",
                             info, split="testing", return_views=True)
x_view, y2 = ds_view[0]
x_view = x_view.numpy() if hasattr(x_view,"numpy") else np.asarray(x_view)
print("x_view shape:", x_view.shape, "y2:", int(y2))

print("\nTrying predict() with x_flat ...")
try:
    out1 = fuzzy_base_models.predict(model, x_flat, True)
    print("predict(x_flat) ->", out1)
except Exception as e:
    print("predict(x_flat) FAILED:", repr(e))

print("\nTrying predict() with x_view ...")
try:
    out2 = fuzzy_base_models.predict(model, x_view, True)
    print("predict(x_view) ->", out2)
except Exception as e:
    print("predict(x_view) FAILED:", repr(e))
