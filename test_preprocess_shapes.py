import pickle
import numpy as np
from myogestic.models.core.dataset import MyoGesticDataset

bundle = r"myogestic\data\models\fuzzy_base\VHI_20251217_160309_fuzzy_base_bundle.pkl"
info = pickle.load(open(bundle,"rb"))["dataset_information"]

device_info = info.get("device_information", {})
ds = MyoGesticDataset(device_information=device_info, logger=None, parent=None)
ds.set_online_parameters(info)

selected_features = info["selected_features"]

# Try common streaming shapes:
# 1) (32, N)
# 2) (N, 32)
# 3) (1, 32, N)
# Use N=360 as typical chunk length in MyoGestic, but any N>1 works.
N = 360

candidates = {
    "(32,N)": np.random.randn(32, N).astype(np.float32),
    "(N,32)": np.random.randn(N, 32).astype(np.float32),
    "(1,32,N)": np.random.randn(1, 32, N).astype(np.float32),
}

for name, x in candidates.items():
    try:
        out = ds.preprocess_data(x, bad_channels=[], selected_features=selected_features)
        if out is None:
            print(name, "-> preprocess_data returned None")
        else:
            arr = np.asarray(out)
            print(name, "-> out shape:", arr.shape, "dtype:", arr.dtype, "min/max:", arr.min(), arr.max())
    except Exception as e:
        print(name, "-> FAILED:", repr(e))
