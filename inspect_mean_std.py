import pickle
from pprint import pprint

BUNDLE = r"myogestic\data\models\fuzzy_base\VHI_20251217_160309_fuzzy_base_bundle.pkl"
b = pickle.load(open(BUNDLE,"rb"))
di = b["dataset_information"]

print("mean type:", type(di["mean"]))
print("std  type:", type(di["std"]))
print("feature_key_order:", di.get("feature_key_order"))
print("selected_features:", di.get("selected_features"))

if isinstance(di["mean"], dict):
    print("mean keys (first 30):", list(di["mean"].keys())[:30])
    k = list(di["mean"].keys())[0]
    print("example mean[key] type:", type(di["mean"][k]))

if isinstance(di["std"], dict):
    print("std keys (first 30):", list(di["std"].keys())[:30])
