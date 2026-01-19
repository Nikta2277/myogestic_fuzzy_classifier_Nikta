import pickle
import numpy as np

from myogestic.models.core.dataset import MyoGesticDataset
from myogestic.user_config import CHANNELS

bundle = r"myogestic\data\models\fuzzy_base\VHI_20251217_160309_fuzzy_base_bundle.pkl"
ds_info = pickle.load(open(bundle, "rb"))["dataset_information"]

device_info = ds_info.get("device_information", {})
selected_features = ds_info["selected_features"]

ds = MyoGesticDataset(device_information=device_info, logger=None, parent=None)
ds.set_online_parameters(ds_info)

print("samples_per_frame:", ds.samples_per_frame)
print("buffer_size__chunks:", ds.buffer_size__chunks)
print("buffer_size__samples:", ds.buffer_size__samples)
print("len(CHANNELS):", len(CHANNELS), "max(CHANNELS):", max(CHANNELS))

n_signals = max(CHANNELS) + 1
T = ds.samples_per_frame

out = None
for i in range(ds.buffer_size__chunks + 3):
    raw = np.random.randn(n_signals, T).astype(np.float32)  # (signals, samples_per_frame)
    out = ds.preprocess_data(raw, bad_channels=[], selected_features=selected_features)
    if out is None:
        print(f"{i:03d} warmup -> None")
    else:
        arr = np.asarray(out)
        print(f"{i:03d} OK -> out shape {arr.shape}, dtype {arr.dtype}, first10 {arr.reshape(-1)[:10]}")
        break

if out is None:
    print("Still None after loop — increase loop length or check buffer_size__chunks.")
