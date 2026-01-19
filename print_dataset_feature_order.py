import pickle
p = r"myogestic\data\datasets\VHI_Dataset_20260112_143933981558_default.pkl"
d = pickle.load(open(p,"rb"))
print("selected_features :", d.get("selected_features"))
print("feature_key_order :", d.get("feature_key_order"))
