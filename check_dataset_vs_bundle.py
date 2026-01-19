import pickle
import numpy as np

DATA_INFO = r"myogestic\data\datasets\VHI_Dataset_20260112_143933981558_default.pkl"
BUNDLE    = r"myogestic\data\models\fuzzy_base\VHI_20251217_160309_fuzzy_base_bundle.pkl"

ds = pickle.load(open(DATA_INFO, "rb"))
bd = pickle.load(open(BUNDLE, "rb"))

print("=== DATASET ===")
print("emg shape:", ds["emg"].shape)
print("classes shape:", ds["classes"].shape)
print("selected_features:", ds.get("selected_features"))
print("feature_key_order:", ds.get("feature_key_order"))

print("\n=== BUNDLE ===")
mc = bd.get("model_config", {})
print("model_config:", mc)
print("bundle selected_features:", bd.get("dataset_information", {}).get("selected_features"))
print("bundle feature_key_order:", bd.get("dataset_information", {}).get("feature_key_order"))

# expected dimension from model config
num_views = int(mc.get("num_views", 4))
in_dim = int(mc.get("in_dim_per_view", 32))
D_expected = num_views * in_dim
D_found = ds["emg"].shape[1]

print("\nExpected D:", D_expected, "Found D:", D_found)
if D_expected != D_found:
    print("❌ DIMENSION MISMATCH")
else:
    print("✅ Dimension match")

# feature-order check
ds_order = ds.get("feature_key_order") or ds.get("selected_features")
bd_order = bd.get("dataset_information", {}).get("feature_key_order") or bd.get("dataset_information", {}).get("selected_features")

if ds_order != bd_order:
    print("\n❌ FEATURE ORDER MISMATCH")
    print("Dataset order:", ds_order)
    print("Bundle  order:", bd_order)
    print("=> Retrain OR rebuild dataset using bundle's order.")
else:
    print("\n✅ Feature order match")
