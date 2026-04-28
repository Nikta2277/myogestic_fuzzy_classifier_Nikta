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
