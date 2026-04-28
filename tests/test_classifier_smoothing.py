import numpy as np
import pytest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


def test_sklearn_predict_proba_returns_proba_vector():
    from myogestic.models.definitions.sklearn_models import predict_proba

    # Train a tiny LDA (supports predict_proba by default)
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    model = LinearDiscriminantAnalysis()
    rng = np.random.default_rng(0)
    X = rng.standard_normal((30, 4))
    y = np.array([0] * 10 + [1] * 10 + [2] * 10)
    model.fit(X, y)

    # predict_proba expects shape (1, n_features, 1) matching MyoGestic convention
    input_sample = rng.standard_normal((1, 4, 1))
    result = predict_proba(model, input_sample, is_classifier=True)

    assert result is not None
    assert result.shape == (3,)
    assert np.isclose(result.sum(), 1.0, atol=1e-5)


def test_sklearn_predict_proba_returns_none_for_regressor():
    from myogestic.models.definitions.sklearn_models import predict_proba
    from sklearn.linear_model import LinearRegression

    model = LinearRegression()
    result = predict_proba(model, np.zeros((1, 4, 1)), is_classifier=False)
    assert result is None


def test_fuzzy_predict_proba_returns_proba_vector():
    import torch
    from myogestic.models.definitions.fuzzy_base_models import predict_proba
    from myogestic.models.definitions.fuzzy_base_model import MultiViewFuzzyNet

    model = MultiViewFuzzyNet(
        num_views=4,
        in_dim_per_view=8,   # 8 * 1 feature
        hidden_dim=16,
        num_classes=3,
        dropout=0.0,
    ).eval()

    # flat feature-major input: (1, 32*F, 1) with F=1 → (1, 32, 1)
    rng = np.random.default_rng(0)
    input_sample = rng.standard_normal((1, 32, 1)).astype(np.float32)

    result = predict_proba(model, input_sample, is_classifier=True)

    assert result is not None
    assert result.shape == (3,)
    assert np.isclose(result.sum(), 1.0, atol=1e-5)


def test_new_filters_are_registered():
    from myogestic.utils.config import CONFIG_REGISTRY

    expected = {"Majority Vote", "1 Euro (Prob)", "Gaussian (Prob)", "Savgol (Prob)"}
    registered = set(CONFIG_REGISTRY.real_time_filters_map.keys())
    assert expected.issubset(registered), f"Missing: {expected - registered}"


def test_majority_vote_filter_function():
    from myogestic.utils.config import CONFIG_REGISTRY

    fn = CONFIG_REGISTRY.real_time_filters_map["Majority Vote"]
    assert fn([0, 1, 0, 0, 2]) == 0
    assert fn([1, 1, 2]) == 1


def test_classifier_models_have_predict_proba():
    from myogestic.utils.config import CONFIG_REGISTRY

    classifier_names = [
        name
        for name, (_, is_clf) in CONFIG_REGISTRY.models_map.items()
        if is_clf
    ]
    for name in classifier_names:
        assert "predict_proba" in CONFIG_REGISTRY.models_functions_map[name], (
            f"{name} missing predict_proba"
        )
