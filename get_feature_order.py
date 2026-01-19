import pickle

DATASET_INFO = r"myogestic\data\datasets\VHI_Dataset_20260112_143933981558_default.pkl"

d = pickle.load(open(DATASET_INFO, "rb"))
order = d.get("feature_key_order") or d.get("selected_features")
print("feature order:", order)
