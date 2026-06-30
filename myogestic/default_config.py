from collections import Counter

import numpy as np
from catboost import CatBoostClassifier
from catboost.utils import get_gpu_device_count
from myoverse.datasets.filters.generic import IdentityFilter
from myoverse.datasets.filters.temporal import (
    SSCFilter,
    ZCFilter,
    WFLFilter,
    VARFilter,
    IAVFilter,
    MAVFilter,
    RMSFilter,
)
from myoverse.models.definitions.raul_net.online.v17 import RaulNetV17
from scipy.ndimage import gaussian_filter
from scipy.signal import savgol_filter
from sklearn.ensemble import AdaBoostClassifier
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from myogestic.gui.widgets.visual_interfaces.virtual_hand_interface import (
    VirtualHandInterface_RecordingInterface,
    VirtualHandInterface_SetupInterface,
)
from myogestic.gui.widgets.visual_interfaces.virtual_hand_interface.output_interface import (
    VirtualHandInterface_OutputSystem,
)
from myogestic.gui.widgets.visual_interfaces.virtual_cursor_interface import (
    VirtualCursorInterface_RecordingInterface,
    VirtualCursorInterface_SetupInterface,
)
from myogestic.gui.widgets.visual_interfaces.virtual_cursor_interface.output_interface import (
    VirtualCursorInterface_OutputSystem,
)
from myogestic.models.definitions import raulnet_models, sklearn_models, catboost_models
from myogestic.utils.config import CONFIG_REGISTRY
from myogestic.models.definitions.fuzzy_base_model import MultiViewFuzzyNet
from myogestic.models.definitions import fuzzy_base_models


CONFIG_REGISTRY.register_model(
    "RaulNet Regressor",
    RaulNetV17,
    False,
    raulnet_models.save,
    raulnet_models.load,
    raulnet_models.train,
    raulnet_models.predict,
    unchangeable_parameters={
        "learning_rate": 1e-4,
        "nr_of_input_channels": 1,
        "input_length__samples": 360,
        "nr_of_outputs": 5,
        "nr_of_electrode_grids": 1,
        "nr_of_electrodes_per_grid": 32,
        "cnn_encoder_channels": (64, 32, 32),
        "mlp_encoder_channels": (128, 128),
        "event_search_kernel_length": 31,
        "event_search_kernel_stride": 8,
    },
)

CONFIG_REGISTRY.register_model(
    "RaulNet Regressor per Finger",
    RaulNetV17,
    False,
    raulnet_models.save_per_finger,
    raulnet_models.load_per_finger,
    raulnet_models.train_per_finger,
    raulnet_models.predict_per_finger,
    unchangeable_parameters={
        "learning_rate": 1e-4,
        "nr_of_input_channels": 1,
        "input_length__samples": 360,
        "nr_of_outputs": 1,
        "nr_of_electrode_grids": 1,
        "nr_of_electrodes_per_grid": 32,
        "cnn_encoder_channels": (64, 32, 32),
        "mlp_encoder_channels": (128, 128),
        "event_search_kernel_length": 31,
        "event_search_kernel_stride": 8,
    },
)
CONFIG_REGISTRY.register_model(
    "Fuzzy Base Classifier",
    MultiViewFuzzyNet,
    True,  # classifier
    fuzzy_base_models.save,
    fuzzy_base_models.load,
    fuzzy_base_models.train,
    fuzzy_base_models.predict,
    # optional GUI-tunable parameters (only if you want them adjustable in GUI)
    {
        "hidden_dim": {"start_value": 32, "end_value": 256, "step": 32, "default_value": 128},
        "dropout": {"start_value": 0.0, "end_value": 0.5, "step": 0.05, "default_value": 0.1},
    },
    # unchangeable defaults (MUST match your bundle at runtime, but bundle overrides anyway)
    {
        "num_views": 4,
        "num_classes": 9,
        "in_dim_per_view": 32,  # placeholder; real value comes from bundle
    },
    predict_proba_function=fuzzy_base_models.predict_proba,
)

CONFIG_REGISTRY.register_model(
    "CatBoost Classifier",
    CatBoostClassifier,
    True,
    catboost_models.save,
    catboost_models.load,
    catboost_models.train,
    catboost_models.predict,
    {
        "iterations": {
            "start_value": 10,
            "end_value": 10000,
            "step": 100,
            "default_value": 1000,
        },
        "l2_leaf_reg": {
            "start_value": 1,
            "end_value": 10,
            "step": 1,
            "default_value": 5,
        },
        "border_count": {
            "start_value": 1,
            "end_value": 255,
            "step": 1,
            "default_value": 254,
        },
    },
    {
        "task_type": "GPU" if get_gpu_device_count() > 0 else "CPU",
        "train_dir": None,
    },
    predict_proba_function=catboost_models.predict_proba,
)

CONFIG_REGISTRY.register_model(
    "Cursor CatBoost Classifier",
    CatBoostClassifier,
    True,
    catboost_models.save,
    catboost_models.load,
    catboost_models.train,
    catboost_models.predict,
    {
        "iterations": {
            "start_value": 10,
            "end_value": 10000,
            "step": 10,
            "default_value": 300,
        },
        "depth": {
            "start_value": 1,
            "end_value": 100,
            "step": 1,
            "default_value": 10,
        },
        "l2_leaf_reg": {
            "start_value": 0.001,
            "end_value": 10,
            "step": 0.001,
            "default_value": 0.014,
        },
        "border_count": {
            "start_value": 1,
            "end_value": 255,
            "step": 1,
            "default_value": 254,
        },
        "learning_rate": {
            "start_value": 0.01,
            "end_value": 10,
            "step": 0.01,
            "default_value": 0.04,
        }
    },
    {
        "task_type": "GPU" if get_gpu_device_count() > 0 else "CPU",
        "train_dir": None,
    },
    predict_proba_function=catboost_models.predict_proba,
)

CONFIG_REGISTRY.register_model(
    "AdaBoost Classifier",
    AdaBoostClassifier,
    True,
    sklearn_models.save,
    sklearn_models.load,
    sklearn_models.train,
    sklearn_models.predict,
    {
        "n_estimators": {
            "start_value": 10,
            "end_value": 1000,
            "step": 10,
            "default_value": 100,
        },
        "learning_rate": {
            "start_value": 0.1,
            "end_value": 1,
            "step": 0.1,
            "default_value": 0.1,
        },
    },
    predict_proba_function=sklearn_models.predict_proba,
)

CONFIG_REGISTRY.register_model(
    "Linear Regression",
    LinearRegression,
    False,
    sklearn_models.save,
    sklearn_models.load,
    sklearn_models.train,
    sklearn_models.predict,
    unchangeable_parameters={"fit_intercept": True},
)

CONFIG_REGISTRY.register_model(
    "SVM Classifier",
    SVC,
    True,
    sklearn_models.save,
    sklearn_models.load,
    sklearn_models.train,
    sklearn_models.predict,
    {
        "C": {
            "start_value": 1e-4,
            "end_value": 1,
            "step": 1e-4,
            "default_value": 1e-2,
        },
        "gamma": {
            "start_value": 1e-4,
            "end_value": 1,
            "step": 1e-4,
            "default_value": 1e-2,
        },
    },
    {"kernel": "rbf"},
    predict_proba_function=sklearn_models.predict_proba,
)

CONFIG_REGISTRY.register_model(
    "MLP Classifier",
    MLPClassifier,
    True,
    sklearn_models.save,
    sklearn_models.load,
    sklearn_models.train,
    sklearn_models.predict,
    {
        "hidden_layer_sizes": {
            "start_value": 10,
            "end_value": 1000,
            "step": 10,
            "default_value": 100,
        },
        "alpha": {
            "start_value": 1e-4,
            "end_value": 1,
            "step": 1e-4,
            "default_value": 1e-4,
        },
    },
    {"activation": "relu"},
    predict_proba_function=sklearn_models.predict_proba,
)

CONFIG_REGISTRY.register_model(
    "LDA Classifier",
    LinearDiscriminantAnalysis,
    True,
    sklearn_models.save,
    sklearn_models.load,
    sklearn_models.train,
    sklearn_models.predict,
    predict_proba_function=sklearn_models.predict_proba,
)

# Register features
CONFIG_REGISTRY.register_feature("Root Mean Square", RMSFilter)
CONFIG_REGISTRY.register_feature("Mean Absolute Value", MAVFilter)
CONFIG_REGISTRY.register_feature("Integrated Absolute Value", IAVFilter)
CONFIG_REGISTRY.register_feature("Variance", VARFilter)
CONFIG_REGISTRY.register_feature("Waveform Length", WFLFilter)
CONFIG_REGISTRY.register_feature("Zero Crossings", ZCFilter)
CONFIG_REGISTRY.register_feature("Slope Sign Change", SSCFilter)
CONFIG_REGISTRY.register_feature("Identity", IdentityFilter)

class _OneEuroFilter:
    """Stateful 1 Euro filter — O(1) per call, processes only the latest sample.

    The old function-based implementation reprocessed the entire rolling history
    on every prediction call (O(T)), blocking the Qt main thread. This class
    maintains x_hat / dx_hat state across calls so each call does exactly one
    filter step regardless of history length.
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.007, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_hat: np.ndarray | None = None
        self._dx_hat: np.ndarray | None = None

    @staticmethod
    def _alpha(cutoff: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + 1.0 / (2.0 * np.pi * cutoff))

    def __call__(self, x) -> np.ndarray:
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim == 1:
            return x_arr

        x_i = x_arr[-1]

        if self._x_hat is None or self._x_hat.shape != x_i.shape:
            self._x_hat = x_i.copy()
            self._dx_hat = np.zeros_like(x_i)
        else:
            a_d = self._alpha(self.d_cutoff)
            dx = x_i - self._x_hat
            self._dx_hat = a_d * dx + (1.0 - a_d) * self._dx_hat
            a = self._alpha(self.min_cutoff + self.beta * np.abs(self._dx_hat))
            self._x_hat = a * x_i + (1.0 - a) * self._x_hat

        result = x_arr.copy()
        result[-1] = self._x_hat
        return result

def _ema_prob_filter(x, alpha: float = 0.35):
    """
    EMA filter for probability vectors over time.

    Expected input:
        x shape = (T, C)
        T = time samples
        C = number of classes, here 9
    """
    x = np.asarray(x, dtype=float)

    if x.ndim == 1:
        return x

    y = np.empty_like(x)
    y[0] = x[0]

    for i in range(1, len(x)):
        y[i] = alpha * x[i] + (1.0 - alpha) * y[i - 1]

    y = np.maximum(y, 0.0)
    y = y / (y.sum(axis=1, keepdims=True) + 1e-12)

    return y


def _majority_vote(labels):
    return Counter(labels).most_common(1)[0][0]


# Register real-time filters
CONFIG_REGISTRY.register_real_time_filter("Identity", lambda x: x)
CONFIG_REGISTRY.register_real_time_filter(
    "Gaussian", lambda x: gaussian_filter(np.array(x), 15, 0, axes=(0,))
)
CONFIG_REGISTRY.register_real_time_filter(
    "Savgol", lambda x: savgol_filter(np.array(x), 111, 3, axis=0)
)
CONFIG_REGISTRY.register_real_time_filter("1 Euro", _OneEuroFilter())
CONFIG_REGISTRY.register_real_time_filter("Majority Vote", _majority_vote)
CONFIG_REGISTRY.register_real_time_filter("1 Euro (Prob)", _OneEuroFilter())
CONFIG_REGISTRY.register_real_time_filter("EMA", _ema_prob_filter)
CONFIG_REGISTRY.register_real_time_filter("EMA (Prob)", _ema_prob_filter)
CONFIG_REGISTRY.register_real_time_filter(
    "Gaussian (Prob)", lambda x: gaussian_filter(np.array(x), 15, 0, axes=(0,))
)
CONFIG_REGISTRY.register_real_time_filter(
    "Savgol (Prob)", lambda x: savgol_filter(np.array(x), 111, 3, axis=0)
)

CONFIG_REGISTRY.register_visual_interface(
    "VHI",
    setup_interface_ui=VirtualHandInterface_SetupInterface,
    recording_interface_ui=VirtualHandInterface_RecordingInterface,
)
CONFIG_REGISTRY.register_visual_interface(
    "VCI",
    setup_interface_ui=VirtualCursorInterface_SetupInterface,
    recording_interface_ui=VirtualCursorInterface_RecordingInterface,
)

CONFIG_REGISTRY.register_output_system("VHI", VirtualHandInterface_OutputSystem)
CONFIG_REGISTRY.register_output_system("VCI", VirtualCursorInterface_OutputSystem)
