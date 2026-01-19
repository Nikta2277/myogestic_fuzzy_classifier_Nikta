import pickle
p = r"myogestic\data\models\fuzzy_base\VHI_20251217_160309_fuzzy_base_bundle.pkl"
d = pickle.load(open(p,"rb"))
print("bundle keys:", d.keys())
print("model_name:", d.get("model_name"))
print("model_type:", d.get("model_type"))
print("has dataset_information:", "dataset_information" in d)
print("dataset_information keys:", list(d.get("dataset_information", {}).keys())[:30])
