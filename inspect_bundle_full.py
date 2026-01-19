import pickle
from pprint import pprint

p = r"myogestic\data\models\fuzzy_base\VHI_20251217_160309_fuzzy_base_bundle.pkl"
d = pickle.load(open(p,"rb"))

print("TOP LEVEL KEYS:", list(d.keys()))
print("model_name:", d.get("model_name"))
print("model_type:", d.get("model_type"))
print("model_path:", d.get("model_path"))

print("\nmodel_config:")
pprint(d.get("model_config", {}))

di = d.get("dataset_information", {})
print("\ndataset_information keys:", list(di.keys()))
print("visual_interface:", di.get("visual_interface"))
print("classes:", di.get("classes"))
print("selected_features:", di.get("selected_features"))
