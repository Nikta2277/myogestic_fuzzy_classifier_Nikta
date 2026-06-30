# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install dependencies (Python 3.12+ required)
uv sync
uv sync --group dev        # includes prospector linter and matplotlib

# Run the application
python -m myogestic.main

# Lint
prospector

# Run tests
pytest tests/

# Run a single test file
pytest tests/test_dataset.py

# Compile to standalone executable (requires compile group)
uv sync --group compile
python compiler.py
```

## Architecture

MyoGestic is a PySide6 GUI framework for real-time myocontrol (EMG-based gesture recognition). It has four interconnected layers:

### 1. GUI Layer (`myogestic/gui/`)
`myogestic.py` is the root `QMainWindow`. Three protocol tabs drive the workflow in order:
- **Record** (`protocols/record.py`) — streams EMG + kinematics from the device into `.pkl` recordings
- **Training** (`protocols/training.py`) — creates a Zarr dataset from recordings, then trains a model bundle
- **Online** (`protocols/online.py`) — loads a bundle, runs real-time prediction, optionally records the session

### 2. Model Layer (`myogestic/models/`)
`models/interface.py` (`MyoGesticModelInterface`) is the single object the Online protocol talks to. It owns the preprocessing pipeline and dispatches to the correct model via function pointers from `CONFIG_REGISTRY`.

`models/core/dataset.py` handles offline feature extraction and Zarr store creation. `models/core/zarr_feature_dataset.py` provides the PyTorch `Dataset` wrapper used by custom training scripts (e.g., `train_fuzzy_optuna.py`).

### 3. CONFIG_REGISTRY (`myogestic/utils/config.py`)
The central extensibility hub. It holds six maps:
- `models_map` / `models_functions_map` / `models_parameters_map` — ML model registry
- `features_map` — EMG feature extractors (myoverse `FilterBaseClass` subclasses)
- `real_time_filters_map` — post-prediction smoothers (Gaussian, Savgol, Identity)
- `visual_interfaces_map` / `output_systems_map` — UI + output device registry

**All user extensions belong in `myogestic/user_config.py`**, not in `default_config.py`. `user_config.py` is loaded after `default_config.py`, so it can override or extend anything without touching the core.

Registering a model requires four callables (`save`, `load`, `train`, `predict`) and two parameter dicts (`changeable_parameters` auto-populate GUI spinners/sliders at runtime):
```python
CONFIG_REGISTRY.register_model(
    name="My Model",
    model_class=MyModel,
    is_classifier=True,
    save_function=..., load_function=..., train_function=..., predict_function=...,
    changeable_parameters={"lr": FloatParameter(...)},
    unchangeable_parameters={},
)
```

### 4. Visual Interface Layer (`myogestic/gui/widgets/visual_interfaces/`)
Two interfaces ship by default: VirtualHandInterface (VHI, 9-DOF hand) and VirtualCursorInterface (VCI, 2-DOF cursor). Each has three parts: `SetupInterface` (UDP socket management), `RecordingInterface` (cue display during data collection), and `OutputSystem` (converts model output → UDP command string).

## Online Prediction Pipeline

Understanding this end-to-end is essential for debugging latency or accuracy issues:

1. Hardware → `biosignal_data_arrived` signal → `OnlineProtocol.online_emg_update(data)`
2. `MyoGesticModelInterface.predict()` → `dataset.preprocess_data()`:
   - Buffers raw frames into a rolling window (`BUFFER_SIZE__CHUNKS` chunks × `samples_per_frame`)
   - Applies 50 Hz notch filter
   - Extracts features listed in `feature_key_order` (order is canonical — mismatch = wrong predictions)
   - Standardises each feature using **training-time** mean/std from `DatasetInfo`
   - Masks `bad_channels` to 0
3. Flattened vector → model `.predict()` → class label or regression array
4. Optional post-prediction filter (5-second history window)
5. Class label → `PREDICTION2INTERFACE_MAP` string → UDP → Visual Interface
6. VHI sends the interpolated displayed pose back on port 1234 (`VHI_PREDICTION__UDP_PORT`)

The offline dataset pipeline (`dataset.create_dataset()`) mirrors steps 2–3 exactly so that training and inference see the same representation.

## Key Data Structures

**`DatasetInfo`** (in `zarr_feature_dataset.py`) is the bridge between training and inference. It stores `feature_key_order`, per-feature `mean`/`std`, `bad_channels`, and `num_channels` (always 32). It is serialised into every model bundle so the online pipeline can reconstruct the exact same preprocessing.

**`ZarrFeatureDataset`** wraps a `.zarr` store for PyTorch training. When `return_views=True`, the 32-channel feature vector is split into 4 views × 8 channels → shape `(4, 8 * F)`. This split is hardcoded in `split_into_4_views()`.

**Model bundle** (`.pkl`) structure:
```python
{
    "model_name": str,           # key into CONFIG_REGISTRY
    "state_dict" / "model": ..., # weights
    "model_config": {...},       # architecture hyperparams
    "dataset_information": dict, # raw DatasetInfo fields
    "metrics": {...},
}
```

## UDP Ports

| Port | Direction | Purpose |
|------|-----------|---------|
| 1233 | In → MyoGestic | Device biosignal stream |
| 1235 | In → MyoGestic | VHI status / ground truth |
| 1234 | In → MyoGestic | VHI interpolated pose (recorded as `predicted_hand`) |
| 1236 | Out → VHI | Model prediction commands |

## Examples

`examples/01_add_functionality/` contains runnable templates for adding models, features, filters, and output systems. `examples/02_add_visual_interface/` shows how to register a completely new visual interface. These are the canonical reference when extending the framework.
