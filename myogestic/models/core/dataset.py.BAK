from __future__ import annotations

import math
from pathlib import Path
from typing import Any, TYPE_CHECKING

import numpy as np
import zarr
from myoverse.datasets.filters.generic import ApplyFunctionFilter, IndexDataFilter
from myoverse.datasets.filters.temporal import SOSFrequencyFilter
from myoverse.datasets.supervised import EMGDataset
from myoverse.datatypes import EMGData
from scipy.signal import butter

from myogestic.gui.widgets.logger import LoggerLevel
from myogestic.utils.config import CONFIG_REGISTRY

if TYPE_CHECKING:
    from myogestic.gui.widgets.logger import CustomLogger

from PySide6.QtCore import QObject

from myogestic.user_config import (
    CHANNELS,
    BUFFER_SIZE__CHUNKS,
    BUFFER_SIZE__SAMPLES,
    GROUND_TRUTH_INDICES_TO_KEEP,
)


def standardize_data(data: np.ndarray, mean: float, std: float) -> np.ndarray:
    return (data - mean) / std


def _channel_axis_guess(x: np.ndarray) -> int:
    """
    Feature arrays are typically (N, C) or (N, C, ...). In your code you concatenate on axis=1,
    so C is usually axis=1. We keep it robust.
    """
    if x.ndim >= 2:
        return 1
    raise ValueError("Unexpected feature array shape (no channel axis).")


def _mask_bad_channels_inplace(x: np.ndarray, bad_channels: list[int]) -> None:
    """Set bad channel(s) to 0 along the channel axis (assumed axis=1)."""
    if not bad_channels:
        return
    ch_ax = _channel_axis_guess(x)
    sl = [slice(None)] * x.ndim
    sl[ch_ax] = bad_channels
    x[tuple(sl)] = 0.0


def _mean_std_over_good_channels(x: np.ndarray, bad_channels: list[int]) -> tuple[float, float]:
    """
    Compute scalar mean/std excluding bad channels.
    Assumes channel axis is 1: (N, C) or (N, C, ...).
    """
    ch_ax = _channel_axis_guess(x)
    C = x.shape[ch_ax]

    if not bad_channels:
        mean = float(np.mean(x))
        std = float(np.std(x)) + 1e-12
        return mean, std

    bad = np.array(sorted(set([c for c in bad_channels if 0 <= c < C])), dtype=int)
    good_mask = np.ones(C, dtype=bool)
    good_mask[bad] = False

    # Slice good channels
    sl = [slice(None)] * x.ndim
    sl[ch_ax] = good_mask
    x_good = x[tuple(sl)]

    mean = float(np.mean(x_good))
    std = float(np.std(x_good)) + 1e-12
    return mean, std


class MyoGesticDataset(QObject):
    def __init__(self, device_information: dict[str, Any], logger: CustomLogger, parent) -> None:
        super().__init__(parent)

        from myogestic.gui.myogestic import MyoGestic
        self._main_window: MyoGestic = parent

        self.logger = logger
        self.device_information = device_information
        self.sampling_frequency: int = self.device_information["sampling_frequency"]
        self.samples_per_frame: int = self.device_information["samples_per_frame"]

        # Offline processing
        self.buffer_size__chunks: int = (
            BUFFER_SIZE__CHUNKS
            if BUFFER_SIZE__SAMPLES == -1
            else math.ceil(BUFFER_SIZE__SAMPLES / self.samples_per_frame)
        )
        self.buffer_size__samples: int = self.buffer_size__chunks * self.samples_per_frame

        # Online processing
        self.emg_buffer: list[np.ndarray] | None = None
        self.dataset_bad_channels: list[int] | None = None
        self.dataset_mean: dict[str, float] = {}
        self.dataset_std: dict[str, float] = {}
        self.dataset_feature_key_order: list[str] = []

    def create_dataset(
        self,
        dataset: dict[str, dict],
        selected_features: list[str],
        file_name: str,
        recording_interface_from_recordings: str,
    ) -> dict:
        # UNION of bad channels across all recordings (keep them, do NOT delete)
        bad_channels_union: set[int] = set()

        if self._main_window.selected_visual_interface is None:
            visual_interface_to_use = CONFIG_REGISTRY.visual_interfaces_map[recording_interface_from_recordings]
            ground_truth__task_map = visual_interface_to_use[1].ground_truth__task_map
            ground_truth__nr_of_recording_values = visual_interface_to_use[1].ground_truth__nr_of_recording_values
        else:
            visual_interface_to_use = self._main_window.selected_visual_interface
            ground_truth__task_map = visual_interface_to_use.recording_interface_ui.ground_truth__task_map
            ground_truth__nr_of_recording_values = visual_interface_to_use.recording_interface_ui.ground_truth__nr_of_recording_values

            if visual_interface_to_use.name != recording_interface_from_recordings:
                self.logger.print(
                    f"Warning: Selected interface differs from recording interface. "
                    f"Using {recording_interface_from_recordings} instead of {visual_interface_to_use.name}.",
                    LoggerLevel.WARNING,
                )

        biosignal_data: dict[str, np.ndarray] = {}
        ground_truth_data: dict[str, np.ndarray] = {}

        for task, recording in dataset.items():
            if task.lower() not in ground_truth__task_map.keys():
                self.logger.print(f"Task not recognized: {task.lower()}", LoggerLevel.WARNING)
                continue

            task_label: str = str(ground_truth__task_map[task.lower()])

            recording_bad_channels = recording.get("bad_channels", [])
            bad_channels_union.update(recording_bad_channels)

            # IMPORTANT: keep ALL channels (no deletion) so you keep 4 views × 8 channels
            biosignal = np.concatenate(recording["biosignal"][CHANNELS].T).T  # (C=32, T)

            if not recording["use_as_classification"]:
                ground_truth = recording["ground_truth"]
                ground_truth = np.array(
                    [
                        np.interp(
                            np.linspace(0, 1, biosignal.shape[1]),
                            np.linspace(0, 1, ground_truth.shape[1]),
                            k,
                        )
                        for k in ground_truth
                    ]
                )
                ground_truth_data[task_label] = ground_truth
            else:
                ground_truth_data[task_label] = np.zeros((ground_truth__nr_of_recording_values, biosignal.shape[-1]))

            biosignal_data[task_label] = biosignal

        # Build EMG pipeline: notch after chunking + feature extraction
        biosignal_filter_pipeline_after_chunking = []
        for feature in selected_features:
            pipe = [
                SOSFrequencyFilter(
                    sos_filter_coefficients=butter(
                        4, (47, 53), "bandstop", output="sos", fs=self.sampling_frequency
                    ),
                    input_is_chunked=True,
                    forwards_and_backwards=False,
                )
            ]
            try:
                pipe.append(
                    CONFIG_REGISTRY.features_map[feature](
                        is_output=True,
                        window_size=self.buffer_size__samples,
                        input_is_chunked=True,
                    )
                )
            except TypeError:
                pipe.append(CONFIG_REGISTRY.features_map[feature](is_output=True, input_is_chunked=True))
            biosignal_filter_pipeline_after_chunking.append(pipe)

        ground_truth_indices_to_keep = (
            tuple(np.arange(ground_truth__nr_of_recording_values))
            if GROUND_TRUTH_INDICES_TO_KEEP == "all"
            else tuple(GROUND_TRUTH_INDICES_TO_KEEP[recording_interface_from_recordings])
        )

        ds = EMGDataset(
            emg_data=biosignal_data,
            ground_truth_data=ground_truth_data,
            ground_truth_data_type="virtual_hand",
            save_path=Path(f"data/datasets/{file_name}.zarr"),
            sampling_frequency=self.sampling_frequency,
            tasks_to_use=list(biosignal_data.keys()),
            chunk_size=self.buffer_size__samples,
            chunk_shift=self.samples_per_frame,
            emg_filter_pipeline_after_chunking=biosignal_filter_pipeline_after_chunking,
            emg_representations_to_filter_after_chunking=[["EMG_Chunkizer"]] * len(selected_features),
            ground_truth_filter_pipeline_before_chunking=[
                [IndexDataFilter(indices=(ground_truth_indices_to_keep,), input_is_chunked=False)]
            ],
            ground_truth_representations_to_filter_before_chunking=[["Input"]],
            ground_truth_filter_pipeline_after_chunking=[
                [ApplyFunctionFilter(is_output=True, function=np.mean, axis=-1, input_is_chunked=True)]
            ],
            ground_truth_representations_to_filter_after_chunking=[["Last"]],
            debug_level=1,
        )
        ds.create_dataset()

        z = zarr.open(f"data/datasets/{file_name}.zarr", mode="r")

        # IMPORTANT: enforce feature order = selected_features (stable)
        available_feature_keys = list(z["training"]["emg"])
        feature_key_order = [k for k in selected_features if k in available_feature_keys]
        if len(feature_key_order) != len(selected_features):
            missing = [k for k in selected_features if k not in available_feature_keys]
            self.logger.print(
                f"Warning: Some selected features not found in zarr keys: {missing}. "
                f"Available: {available_feature_keys}",
                LoggerLevel.WARNING,
            )
            # fallback: whatever exists
            feature_key_order = available_feature_keys

        training_class = z["training"]["label"][:, 0].astype(int)
        training_kinematics = z["training"]["ground_truth"]["ApplyFunctionFilter"][()]

        bad_channels = sorted(bad_channels_union)

        training_means: dict[str, float] = {}
        training_stds: dict[str, float] = {}
        training_emg_parts: list[np.ndarray] = []

        for key in feature_key_order:
            emg_per_key = z["training"]["emg"][key][()]  # (N, C, ...) typically
            mean_k, std_k = _mean_std_over_good_channels(emg_per_key, bad_channels)
            training_means[key] = mean_k
            training_stds[key] = std_k

            emg_std = (emg_per_key - mean_k) / std_k
            _mask_bad_channels_inplace(emg_std, bad_channels)  # bad channels → 0
            training_emg_parts.append(emg_std)

        training_emg = np.concatenate(training_emg_parts, axis=1)

        self.logger.print("Dataset created (kept 32 channels; masked bad channels).", LoggerLevel.INFO)

        return {
            "emg": training_emg,
            "classes": training_class,
            "kinematics": training_kinematics,
            "mean": training_means,
            "std": training_stds,
            "bad_channels": bad_channels,  # keep list (do NOT set to empty)
            "selected_features": selected_features,
            "feature_key_order": feature_key_order,
            "device_information": self.device_information,
            "visual_interface": recording_interface_from_recordings,
            "zarr_file_path": file_name + ".zarr",
        }

    def preprocess_data(self, data: np.ndarray, bad_channels: list[int], selected_features: list[str]) -> np.ndarray | None:
        self.emg_buffer.append(data[CHANNELS])
        if len(self.emg_buffer) <= self.buffer_size__chunks:
            return None

        # pop oldest
        self.emg_buffer.pop(0)

        frame_data = np.concatenate(self.emg_buffer, axis=-1)[None]  # (1, C, T)

        # union of runtime bad + dataset bad, but DO NOT delete
        all_bad = sorted(set(bad_channels + (self.dataset_bad_channels or [])))

        frame_data = EMGData(input_data=frame_data, sampling_frequency=self.sampling_frequency)

        # 50Hz bandstop
        frame_data.apply_filter(
            SOSFrequencyFilter(
                sos_filter_coefficients=butter(4, (47, 53), "bandstop", output="sos", fs=self.sampling_frequency),
                name="SOSFilter",
                forwards_and_backwards=False,
                input_is_chunked=False,
            ),
            representations_to_filter=["Input"],
        )

        # Build feature filters
        emg_filters = []
        for feature in selected_features:
            try:
                emg_filters.append(
                    CONFIG_REGISTRY.features_map[feature](
                        is_output=False, window_size=self.buffer_size__samples, input_is_chunked=False
                    )
                )
            except TypeError:
                emg_filters.append(CONFIG_REGISTRY.features_map[feature](is_output=False, input_is_chunked=False))

        # Standardize each feature with training mean/std, then mask bad channels to 0
        # IMPORTANT: enforce same feature order as offline
        feature_key_order = self.dataset_feature_key_order or selected_features

        frame_data.apply_filter_pipeline(
            [
                [
                    emg_filter,
                    ApplyFunctionFilter(
                        is_output=True,
                        function=standardize_data,
                        mean=self.dataset_mean[feature],
                        std=self.dataset_std[feature],
                        name=feature,
                        input_is_chunked=False,
                    ),
                ]
                for feature, emg_filter in zip(selected_features, emg_filters)
            ],
            representations_to_filter=[["SOSFilter"]] * len(selected_features),
        )

        # Collect in a stable order + mask bad channels
        parts = []
        for key in feature_key_order:
            x = frame_data.output_representations[key]
            x = np.array(x, copy=True)
            _mask_bad_channels_inplace(x, all_bad)
            parts.append(x)

        frame_vec = np.concatenate(parts, axis=1)
        return frame_vec

    def set_online_parameters(self, dataset_information: dict) -> None:
        self.dataset_bad_channels = dataset_information["bad_channels"]
        self.dataset_mean = dataset_information["mean"]
        self.dataset_std = dataset_information["std"]
        self.dataset_feature_key_order = dataset_information.get("feature_key_order", dataset_information["selected_features"])
        self.emg_buffer = []
