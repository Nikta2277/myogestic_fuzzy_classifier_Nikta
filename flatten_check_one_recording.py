import pickle
from pathlib import Path
import numpy as np

p = Path(r"myogestic/data/recordings").glob("*.pkl")
p = sorted(p, key=lambda x: x.stat().st_mtime)[-1]

d = pickle.load(open(p, "rb"))
x = np.asarray(d["biosignal"], dtype=np.float32)   # (C, S_per_frame, N_frames)

C, S, N = x.shape
print("Original biosignal shape:", x.shape, "(C, S_per_frame, N_frames)")

# Convert to continuous time: frame0[0..S-1], frame1[0..S-1], ...
x_cont = x.transpose(0, 2, 1).reshape(C, N*S)

print("Continuous shape:", x_cont.shape, "(C, total_samples)")
print("total_samples =", N*S)

# sanity check: first frame should match first S samples
ok = np.allclose(x[:, :, 0], x_cont[:, :S])
print("Sanity check (frame0 == first S samples):", ok)

# print device info keys + sampling freq
dev = d.get("device_information", {})
print("\nDevice info keys:", list(dev.keys())[:50])
for k in ["sampling_frequency", "fs", "sample_rate", "nr_of_channels"]:
    if k in dev:
        print(k, "=", dev[k])

print("\nTask:", d.get("task"))
print("Visual interface:", d.get("visual_interface"))
print("use_as_classification:", d.get("use_as_classification"))
print("bad_channels:", d.get("bad_channels"))
