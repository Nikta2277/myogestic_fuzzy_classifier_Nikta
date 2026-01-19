import pickle
from pathlib import Path
import numpy as np

rec_dir = Path(r"myogestic/data/recordings")
pkls = sorted(rec_dir.glob("*.pkl"), key=lambda x: x.stat().st_mtime)
if not pkls:
    raise SystemExit(f"No .pkl found in {rec_dir.resolve()}")

p = pkls[-1]
print("Using:", p.resolve())

d = pickle.load(open(p, "rb"))
print("\nTOP keys:", list(d.keys()))

# show common keys
common = ["emg","biosignal","timings_emg","biosignal_timings","ground_truth","label",
          "device_information","bad_channels","channels","classes","task","model_information"]
print("\nCommon keys present:")
for k in common:
    print(f"  {k:22s}", "OK" if k in d else "-")

# find EMG array
x = None
x_key = None
for k in ["emg","biosignal"]:
    if k in d:
        x = d[k]
        x_key = k
        break

print("\nEMG container key:", x_key)
if x is not None:
    if hasattr(x, "shape"):
        print("EMG shape:", x.shape, "dtype:", getattr(x, "dtype", None))
        # quick stats
        arr = np.asarray(x)
        print("EMG min/max:", float(arr.min()), float(arr.max()))
    else:
        print("EMG type:", type(x))

# timings
for k in ["timings_emg","biosignal_timings"]:
    if k in d:
        t = d[k]
        print("\nTimings key:", k, "shape:", getattr(t, "shape", None))
        break

# if there are labels/gt
if "ground_truth" in d:
    gt = np.asarray(d["ground_truth"])
    print("\nGround truth shape:", gt.shape, "dtype:", gt.dtype)
