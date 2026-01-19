import pickle
from pathlib import Path
from datetime import datetime
import numpy as np
import zarr

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QObject

from myogestic.dataset import MyoGesticDataset
from myogestic.utils.config import CONFIG_REGISTRY

RECORDINGS_DIR = Path(r"myogestic\data\recordings")
OUT_DIR = Path(r"data\datasets")  # <-- dataset.py saves here (NO change)
OUT_DIR.mkdir(parents=True, exist_ok=True)

SELECTED_FEATURES = ["Zero Crossings", "Waveform Length", "Mean Absolute Value", "Root Mean Square"]

class DummyLogger:
    def print(self, msg, level=None):
        print(msg)

class DummyMainWindow(QObject):
    def __init__(self):
        super().__init__()
        self.selected_visual_interface = None  # force dataset.py to use CONFIG_REGISTRY maps

def main():
    # 1) load recordings
    rec_paths = sorted(RECORDINGS_DIR.glob("*.pkl"))
    if not rec_paths:
        raise FileNotFoundError(f"No recordings found in: {RECORDINGS_DIR.resolve()}")

    recordings = []
    for p in rec_paths:
        try:
            d = pickle.load(open(p, "rb"))
        except Exception as e:
            print(f"Skipping (cannot load): {p.name} -> {e}")
            continue
        recordings.append((p, d))

    print(f"Loaded recordings: {len(recordings)}")
    if len(recordings) == 0:
        raise RuntimeError("No readable recordings.")

    # 2) consistency checks + build dataset dict
    vis_set = {d.get("visual_interface") for _, d in recordings}
    if len(vis_set) != 1:
        raise ValueError(f"Mixed visual_interface in recordings: {vis_set}")
    recording_interface = list(vis_set)[0]
    print("Recording interface:", recording_interface)

    device_info = recordings[0][1].get("device_information")
    if not device_info:
        raise ValueError("device_information missing in the first recording.")

    dataset = {}
    for p, d in recordings:
        task = d.get("task")
        if not task:
            print(f"Skipping (no task): {p.name}")
            continue
        dataset[task] = d  # contains biosignal/ground_truth/bad_channels/etc

    print("Tasks found:", sorted(dataset.keys()))

    # 3) create dataset (Qt object needs an app)
    app = QApplication.instance() or QApplication([])
    parent = DummyMainWindow()
    logger = DummyLogger()

    ds_builder = MyoGesticDataset(device_information=device_info, logger=logger, parent=parent)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_name = f"{recording_interface}_Dataset_{stamp}_rebuild"

    print("\nCreating Zarr:", (OUT_DIR / (file_name + ".zarr")).resolve())
    info = ds_builder.create_dataset(
        dataset=dataset,
        selected_features=SELECTED_FEATURES,
        file_name=file_name,
        recording_interface_from_recordings=recording_interface,
    )

    # 4) save info pkl (handy for later)
    info_pkl = OUT_DIR / (file_name + ".pkl")
    with open(info_pkl, "wb") as f:
        pickle.dump(info, f)

    print("\nSaved:")
    print("  Zarr:", (OUT_DIR / (file_name + ".zarr")).resolve())
    print("  Info:", info_pkl.resolve())

    # 5) quick Zarr sanity check
    z = zarr.open(str(OUT_DIR / (file_name + ".zarr")), mode="r")
    for split in ["training", "validation", "testing"]:
        if split not in z:
            continue
        labs = z[split]["label"][:, 0].astype(int)
        uniq, cnt = np.unique(labs, return_counts=True)
        print(f"\n[{split}] label counts:", dict(zip(uniq.tolist(), cnt.tolist())))
        emg_keys = list(z[split]["emg"].keys())
        print(f"[{split}] emg keys:", emg_keys)
        if emg_keys:
            k0 = emg_keys[0]
            arr = z[split]["emg"][k0]
            print(f"[{split}] emg['{k0}'] shape:", arr.shape)

if __name__ == "__main__":
    main()
