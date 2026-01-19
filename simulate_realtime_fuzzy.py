import pickle
import numpy as np

from myogestic.models.core.dataset import MyoGesticDataset
from myogestic.models.definitions import fuzzy_base_models
from myogestic.user_config import CHANNELS

bundle = r"myogestic\data\models\fuzzy_base\VHI_20251217_160309_fuzzy_base_bundle.pkl"
ds_info = pickle.load(open(bundle, "rb"))["dataset_information"]

device_info = ds_info.get("device_information", {})
selected_features = ds_info["selected_features"]

ds = MyoGesticDataset(device_information=device_info, logger=None, parent=None)
ds.set_online_parameters(ds_info)

model = fuzzy_base_models.load(bundle, None)

n_signals = max(CHANNELS) + 1
T = ds.samples_per_frame

print("samples_per_frame:", T)
print("buffer_size__chunks:", ds.buffer_size__chunks)

for i in range(ds.buffer_size__chunks + 30):
    raw = np.random.randn(n_signals, T).astype(np.float32)
    feats = ds.preprocess_data(raw, bad_channels=[], selected_features=selected_features)
    if feats is None:
        print(f"{i:03d} warmup")
        continue

    pred = fuzzy_base_models.predict(model, feats, True)
    print(f"{i:03d} pred:", pred, "feats shape:", np.asarray(feats).shape)
