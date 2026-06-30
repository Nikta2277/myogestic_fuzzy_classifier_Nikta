"""
Run Fuzzy Base Optuna training from PyCharm.

This script replaces the PowerShell command:

python examples/01_add_functionality/multiParallelOptuna.py
    --zarr ...
    --info_pkl ...
    --out_dir ...
    --trials ...
    --epochs ...
    --patience ...
    --final_epochs ...
    --final_patience ...
    --seed ...

Run this script from the MyoGestic root directory:
C:/Users/yh02ymyr/Desktop/myogestic2/MyoGestic
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


# -------------------------------------------------
# 1. MyoGestic root folder
# -------------------------------------------------
MYOGESTIC_ROOT = Path(r"C:\Users\yh02ymyr\Desktop\myogestic2\MyoGestic")


# -------------------------------------------------
# 2. Dataset paths
# Change these when you create a new dataset
# -------------------------------------------------
ZARR_PATH = MYOGESTIC_ROOT / r"myogestic\data\datasets\VHI_Dataset_20260605_123046599047_default.zarr"
INFO_PKL_PATH = MYOGESTIC_ROOT / r"myogestic\data\datasets\VHI_Dataset_20260605_123046599047_default.pkl"


# -------------------------------------------------
# 3. Output folder for trained fuzzy base models
# -------------------------------------------------
OUT_DIR = MYOGESTIC_ROOT / r"myogestic\data\models\fuzzy_base"


# -------------------------------------------------
# 4. Training / Optuna settings
# -------------------------------------------------
TRIALS = 10
EPOCHS = 30
PATIENCE = 4
FINAL_EPOCHS = 100
FINAL_PATIENCE = 12
SEED = 42


def main() -> None:
    if not MYOGESTIC_ROOT.exists():
        raise FileNotFoundError(f"MyoGestic root not found: {MYOGESTIC_ROOT}")

    if not ZARR_PATH.exists():
        raise FileNotFoundError(f"Zarr dataset not found: {ZARR_PATH}")

    if not INFO_PKL_PATH.exists():
        raise FileNotFoundError(f"Dataset info pkl not found: {INFO_PKL_PATH}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    script_path = MYOGESTIC_ROOT / r"examples\01_add_functionality\multiParallelOptuna.py"

    if not script_path.exists():
        raise FileNotFoundError(f"Training script not found: {script_path}")

    # Make sure Python can import myogestic from the project root
    env = os.environ.copy()
    env["PYTHONPATH"] = str(MYOGESTIC_ROOT)

    # Use the current interpreter from PyCharm venv
    python_exe = sys.executable

    command = [
        python_exe,
        str(script_path),
        "--zarr",
        str(ZARR_PATH),
        "--info_pkl",
        str(INFO_PKL_PATH),
        "--out_dir",
        str(OUT_DIR),
        "--trials",
        str(TRIALS),
        "--epochs",
        str(EPOCHS),
        "--patience",
        str(PATIENCE),
        "--final_epochs",
        str(FINAL_EPOCHS),
        "--final_patience",
        str(FINAL_PATIENCE),
        "--seed",
        str(SEED),
    ]

    print("\n==============================")
    print("Running Fuzzy Base Optuna Training")
    print("==============================")
    print("Python:", python_exe)
    print("Working directory:", MYOGESTIC_ROOT)
    print("Zarr:", ZARR_PATH)
    print("Info pkl:", INFO_PKL_PATH)
    print("Output dir:", OUT_DIR)
    print("\nCommand:")
    print(" ".join(command))
    print("==============================\n")

    result = subprocess.run(
        command,
        cwd=str(MYOGESTIC_ROOT),
        env=env,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(f"Training failed with exit code {result.returncode}")

    print("\n==============================")
    print("Training finished successfully.")
    print("==============================")


if __name__ == "__main__":
    main()