import pickle
from pathlib import Path
import numpy as np
from collections import Counter

rec_dir = Path(r"myogestic/data/recordings")
files = sorted(rec_dir.glob("*.pkl"))

print("Recording count:", len(files))
if not files:
    raise SystemExit("No recordings found.")

task_counts = Counter()
shapes = Counter()
sfreqs = Counter()
biosig_ch = Counter()
aux_ch = Counter()
vis = Counter()

for p in files:
    d = pickle.load(open(p, "rb"))
    task = d.get("task", "UNKNOWN")
    x = np.asarray(d["biosignal"])
    dev = d.get("device_information", {})
    task_counts[task] += 1
    shapes[str(x.shape)] += 1
    sfreqs[str(dev.get("sampling_frequency"))] += 1
    biosig_ch[str(dev.get("number_of_biosignal_channels"))] += 1
    aux_ch[str(dev.get("number_of_auxiliary_channels"))] += 1
    vis[str(d.get("visual_interface"))] += 1

print("\nTasks (counts):")
for k,v in task_counts.most_common():
    print(f"  {k:25s} {v}")

print("\nBiosignal shapes (counts):")
for k,v in shapes.most_common():
    print(f"  {k:20s} {v}")

print("\nSampling frequencies:", dict(sfreqs))
print("Biosignal channels  :", dict(biosig_ch))
print("Aux channels        :", dict(aux_ch))
print("Visual interface    :", dict(vis))
