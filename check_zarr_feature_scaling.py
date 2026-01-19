import numpy as np
from myogestic.models.core.zarr_feature_dataset import DatasetInfo, ZarrFeatureDataset

ZARR = r"myogestic\data\datasets\VHI_Dataset_20251217_100044570028_default.zarr"
INFO = r"myogestic\data\datasets\VHI_Dataset_20251217_100044570028_default.pkl"
SPLIT = "testing"
N = 200

info = DatasetInfo.from_pkl(INFO)
ds = ZarrFeatureDataset(ZARR, info, split=SPLIT, return_views=False)

Xs = []
for i in range(min(N, len(ds))):
    x, y = ds[i]
    x = x.numpy() if hasattr(x, "numpy") else np.asarray(x)
    Xs.append(x.astype(np.float32).reshape(-1))

X = np.stack(Xs, axis=0)  # (N,128)

# assume channel-major: (32,4)
X2 = X.reshape(X.shape[0], 32, 4)

names = ["ZC","WL","MAV","RMS"]
for j,name in enumerate(names):
    v = X2[:,:,j].reshape(-1)
    print(f"{name}: mean={v.mean():.4f}, std={v.std():.4f}, min={v.min():.4f}, max={v.max():.4f}")
