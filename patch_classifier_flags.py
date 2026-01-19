import pickle, sys
from pathlib import Path

p = Path(sys.argv[1])
with p.open("rb") as f:
    b = pickle.load(f)

# Add common classifier flags used in different MyoGestic versions
b["is_classifier"] = True
b["prediction_is_classification"] = True
b["task_type"] = "classification"

with p.open("wb") as f:
    pickle.dump(b, f)

print("Patched classifier flags into bundle.")
