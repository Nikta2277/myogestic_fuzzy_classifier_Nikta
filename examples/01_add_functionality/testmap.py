import pickle
from pathlib import Path
import pprint

pkl_path = Path(r"C:\Users\yh02ymyr\Desktop\myogestic2\MyoGestic\myogestic\data\predictions\VHI_Prediction_20260227_165224677710_bundle.pkl")

with pkl_path.open("rb") as f:
    d = pickle.load(f)

print("output_system:", d.get("output_system"))
print("visual_interface:", d.get("visual_interface"))
print("label:", d.get("label"))

print("\nTop-level keys:")
print(list(d.keys()))

print("\nmodel_information keys:")
mi = d.get("model_information", {})
print(list(mi.keys()) if isinstance(mi, dict) else mi)

print("\nmodel_information:")
pprint.pprint(mi)