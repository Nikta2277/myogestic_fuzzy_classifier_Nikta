import pickle, numpy as np
from myogestic.models.core.dataset import MyoGesticDataset

bundle = r"myogestic\data\models\fuzzy_base\VHI_20251217_160309_fuzzy_base_bundle.pkl"
model_info = pickle.load(open(bundle,"rb"))
ds_info = model_info["dataset_information"]

# create dataset object (needs device_information)
device_info = ds_info.get("device_information", {})
ds = MyoGesticDataset(device_information=device_info, logger=None, parent=None)

# set online params (mean/std/bad_channels/feature_key_order)
ds.set_online_parameters(ds_info)

# fake one EMG window like MyoGestic would provide:
# you must adapt shape to your device stream; common is (32, Nsamples)
# Here we just load ONE training sample and invert the feature process is not possible,
# so instead we just check output dimensions by calling preprocess_data on "input" that MyoGestic uses.
print("Online params set. Selected features:", ds_info["selected_features"])
print("Bad channels:", ds_info["bad_channels"])
