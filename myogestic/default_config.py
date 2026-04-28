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

def _one_euro_filter(x, min_cutoff: float = 1.0, beta: float = 0.007, d_cutoff: float = 1.0):
    """1 Euro filter along axis 0 (time).

    Adapts its cutoff frequency to the speed of the signal: slow-moving
    signals are smoothed heavily, fast changes pass through with low lag.

    Parameters
    ----------
    min_cutoff : float
        Minimum cutoff frequency (Hz, in sample units). Lower = smoother.
    beta : float
        Speed coefficient. Higher = less lag on fast changes.
    d_cutoff : float
        Cutoff for the derivative low-pass filter.
    """
    x = np.asarray(x, dtype=float)
    scalar = x.ndim == 1
    if scalar:
        x = x[:, np.newaxis]

    def _alpha(cutoff):
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau)  # dt = 1 sample

    result = np.empty_like(x)
    result[0] = x[0]
    x_hat = x[0].copy()
    dx_hat = np.zeros_like(x[0])
    a_d = _alpha(d_cutoff)

    for i in range(1, len(x)):
        dx = x[i] - x_hat
        dx_hat = a_d * dx + (1.0 - a_d) * dx_hat
        a = _alpha(min_cutoff + beta * np.abs(dx_hat))
        x_hat = a * x[i] + (1.0 - a) * x_hat
        result[i] = x_hat

    return result[:, 0] if scalar else result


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
CONFIG_REGISTRY.register_real_time_filter("1 Euro", _one_euro_filter)
CONFIG_REGISTRY.register_real_time_filter("Majority Vote", _majority_vote)
CONFIG_REGISTRY.register_real_time_filter("1 Euro (Prob)", _one_euro_filter)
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
