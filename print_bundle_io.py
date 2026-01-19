import pickle
p = r"myogestic\data\models\fuzzy_base\VHI_20251217_160309_fuzzy_base_bundle.pkl"
d = pickle.load(open(p,"rb"))
print("visual_interface:", d.get("visual_interface"))
print("output_system   :", d.get("output_system"))
print("dataset visual_interface:", d.get("dataset_information",{}).get("visual_interface"))
