# Classifier Real-Time Smoothing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add "Majority Vote", "1 Euro (Prob)", "Gaussian (Prob)", and "Savgol (Prob)" as selectable real-time filter options in the online tab that actually work for classifiers.

**Architecture:** `config.py` gains an optional `predict_proba_function` slot in `register_model`. Each classifier model definition file gets a `predict_proba` function. `default_config.py` registers the four new filters and wires `predict_proba` to each classifier. `model.py`'s classifier branch (currently a one-liner) becomes a 3-way router. `interface.py` reads `predict_proba` from the registry and stores it on the model at load time.

**Tech Stack:** Python 3.12, NumPy, scikit-learn, CatBoost, PyTorch, pytest

---

## File Map

| File | Change |
|------|--------|
| `myogestic/utils/config.py` | Add optional `predict_proba_function` param to `register_model`; store under `"predict_proba"` key |
| `myogestic/models/definitions/sklearn_models.py` | Add `predict_proba` function |
| `myogestic/models/definitions/catboost_models.py` | Add `predict_proba` function |
| `myogestic/models/definitions/fuzzy_base_models.py` | Add `predict_proba` function |
| `myogestic/default_config.py` | Register 4 new filters; add `predict_proba_function=` to every classifier `register_model` call |
| `myogestic/models/core/model.py` | Add `MAJORITY_VOTE_WINDOW`, `past_probs`, `predict_proba_function`; rewrite classifier branch |
| `myogestic/models/interface.py` | Set `self.model.predict_proba_function` after loading a model |
| `tests/test_classifier_smoothing.py` | New pytest file: majority vote, predict_proba, registry |

---

## Task 1: Extend `config.py` to accept `predict_proba_function`

**Files:**
- Modify: `myogestic/utils/config.py:120-176`

- [ ] **Step 1: Add the optional parameter and store it**

In `myogestic/utils/config.py`, change `register_model` to accept and store `predict_proba_function`. Replace lines 120–176 with:

```python
def register_model(
    self,
    name: str,
    model_class: Type,
    is_classifier: bool,
    save_function: Callable,
    load_function: Callable,
    train_function: Callable,
    predict_function: Callable,
    changeable_parameters: Optional[Dict[str, ChangeableParameter]] = None,
    unchangeable_parameters: Optional[Dict[str, UnchangeableParameter]] = None,
    predict_proba_function: Optional[Callable] = None,
):
    """
    Register a model in the registry.

    The model name must be unique.

    Parameters
    ----------
    name : str
        The name of the model.
    model_class : type
        The class of the model.
    is_classifier : bool
        Whether the model is a classifier.
    save_function : callable
        The function to save the model.
    load_function : callable
        The function to load the model.
    train_function : callable
        The function to train the model.
    predict_function : callable
        The function to make predictions with the model.
    changeable_parameters : dict of str to ChangeableParameter, optional
        A dictionary of changeable parameters for the model. Default is None.
    unchangeable_parameters : dict of str to UnchangeableParameter, optional
        A dictionary of unchangeable parameters for the model. Default is None.
    predict_proba_function : callable, optional
        The function to return class probabilities (n_classes,). Default is None.

    Raises
    ------
    ValueError
        If the model is already registered.
    """

    if name in self.models_map:
        raise ValueError(
            f'Model "{name}" is already registered. Please choose a different name.'
        )

    self.models_map[name] = (model_class, is_classifier)

    self.models_functions_map[name] = {
        "save": save_function,
        "load": load_function,
        "train": train_function,
        "predict": predict_function,
        "predict_proba": predict_proba_function,
    }

    self.models_parameters_map[name] = {
        "changeable": changeable_parameters or {},
        "unchangeable": unchangeable_parameters or {},
    }
```

- [ ] **Step 2: Verify no existing call breaks**

Run:
```bash
cd C:/Users/yh02ymyr/Desktop/myogestic2/MyoGestic
python -c "from myogestic.utils.config import CONFIG_REGISTRY; print('OK')"
```
Expected output: `OK`

- [ ] **Step 3: Commit**

```bash
git add myogestic/utils/config.py
git commit -m "feat: add optional predict_proba_function to register_model"
```

---

## Task 2: Add `predict_proba` to sklearn models

**Files:**
- Modify: `myogestic/models/definitions/sklearn_models.py`
- Test: `tests/test_classifier_smoothing.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_classifier_smoothing.py`:

```python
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
```

- [ ] **Step 2: Run to confirm it fails**

```bash
cd C:/Users/yh02ymyr/Desktop/myogestic2/MyoGestic
pytest tests/test_classifier_smoothing.py -v
```
Expected: `ImportError` or `AttributeError` — `predict_proba` not yet defined.

- [ ] **Step 3: Add `predict_proba` to `sklearn_models.py`**

Append to the end of `myogestic/models/definitions/sklearn_models.py`:

```python

def predict_proba(
    model: object, input: np.ndarray, is_classifier: bool
) -> "np.ndarray | None":
    if not is_classifier:
        return None
    try:
        x = np.reshape(input, (input.shape[0], input.shape[1] * input.shape[2]))
        return model.predict_proba(x)[0]
    except AttributeError:
        return None
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
pytest tests/test_classifier_smoothing.py -v
```
Expected: both tests PASS.

- [ ] **Step 5: Commit**

```bash
git add myogestic/models/definitions/sklearn_models.py tests/test_classifier_smoothing.py
git commit -m "feat: add predict_proba to sklearn models"
```

---

## Task 3: Add `predict_proba` to CatBoost models

**Files:**
- Modify: `myogestic/models/definitions/catboost_models.py`

- [ ] **Step 1: Add `predict_proba` to `catboost_models.py`**

Append to the end of `myogestic/models/definitions/catboost_models.py`:

```python

def predict_proba(
    model: "_CatBoostBase", input: np.ndarray, is_classifier: bool
) -> "np.ndarray | None":
    if not is_classifier:
        return None
    x = np.reshape(input, (input.shape[0], input.shape[1] * input.shape[2]))
    return model.predict_proba(x)[0]
```

- [ ] **Step 2: Confirm import works**

```bash
cd C:/Users/yh02ymyr/Desktop/myogestic2/MyoGestic
python -c "from myogestic.models.definitions.catboost_models import predict_proba; print('OK')"
```
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add myogestic/models/definitions/catboost_models.py
git commit -m "feat: add predict_proba to CatBoost models"
```

---

## Task 4: Add `predict_proba` to fuzzy models

**Files:**
- Modify: `myogestic/models/definitions/fuzzy_base_models.py`
- Test: `tests/test_classifier_smoothing.py`

- [ ] **Step 1: Add failing test for fuzzy predict_proba**

Append to `tests/test_classifier_smoothing.py`:

```python
def test_fuzzy_predict_proba_returns_proba_vector():
    import torch
    from myogestic.models.definitions.fuzzy_base_models import predict_proba
    from myogestic.models.definitions.fuzzy_base_model import MultiViewFuzzyNet

    model = MultiViewFuzzyNet(
        num_views=4,
        in_dim_per_view=8,   # 8 * 1 feature
        hidden_dim=16,
        num_classes=3,
    ).eval()

    # flat feature-major input: (1, 32*F, 1) with F=1 → (1, 32, 1)
    rng = np.random.default_rng(0)
    input_sample = rng.standard_normal((1, 32, 1)).astype(np.float32)

    result = predict_proba(model, input_sample, is_classifier=True)

    assert result is not None
    assert result.shape == (3,)
    assert np.isclose(result.sum(), 1.0, atol=1e-5)
```

- [ ] **Step 2: Run to confirm it fails**

```bash
pytest tests/test_classifier_smoothing.py::test_fuzzy_predict_proba_returns_proba_vector -v
```
Expected: `AttributeError` — `predict_proba` not yet defined.

- [ ] **Step 3: Add `predict_proba` to `fuzzy_base_models.py`**

Append to the end of `myogestic/models/definitions/fuzzy_base_models.py` (after the existing `predict` function):

```python

def predict_proba(
    model: "torch.nn.Module", input: np.ndarray, is_classifier: bool
) -> "np.ndarray | None":
    if not is_classifier:
        return None

    x = np.asarray(input)
    x = np.squeeze(x)
    if x.ndim == 1:
        x = x[None, :]

    if x.ndim == 3:
        x_views = x
    elif x.ndim == 2:
        B, D = x.shape
        if D % 32 != 0:
            return None
        F = D // 32
        x_views = np.stack(
            [_flat_to_views_feature_major(x[i], F) for i in range(B)], axis=0
        )
    else:
        return None

    device = next(model.parameters()).device
    xt = torch.from_numpy(x_views).to(device=device, dtype=torch.float32)

    with torch.inference_mode():
        logits = model(xt)

    probs = torch.softmax(logits, dim=-1)
    return probs[0].cpu().numpy()
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
pytest tests/test_classifier_smoothing.py -v
```
Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add myogestic/models/definitions/fuzzy_base_models.py tests/test_classifier_smoothing.py
git commit -m "feat: add predict_proba to fuzzy models"
```

---

## Task 5: Register new filters and wire `predict_proba` in `default_config.py`

**Files:**
- Modify: `myogestic/default_config.py`
- Test: `tests/test_classifier_smoothing.py`

- [ ] **Step 1: Add failing registry test**

Append to `tests/test_classifier_smoothing.py`:

```python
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
```

- [ ] **Step 2: Run to confirm tests fail**

```bash
pytest tests/test_classifier_smoothing.py::test_new_filters_are_registered tests/test_classifier_smoothing.py::test_majority_vote_filter_function tests/test_classifier_smoothing.py::test_classifier_models_have_predict_proba -v
```
Expected: all 3 FAIL.

- [ ] **Step 3: Add imports and `_majority_vote` to `default_config.py`**

At the top of `myogestic/default_config.py`, add `Counter` to the imports:

```python
from collections import Counter
```

After the existing `_one_euro_filter` function definition (around line 340, before the `# Register real-time filters` block), add:

```python
def _majority_vote(labels):
    return Counter(labels).most_common(1)[0][0]
```

- [ ] **Step 4: Register the 4 new filters in `default_config.py`**

After the existing filter registrations (after `CONFIG_REGISTRY.register_real_time_filter("1 Euro", _one_euro_filter)`), add:

```python
CONFIG_REGISTRY.register_real_time_filter("Majority Vote", _majority_vote)
CONFIG_REGISTRY.register_real_time_filter("1 Euro (Prob)", _one_euro_filter)
CONFIG_REGISTRY.register_real_time_filter(
    "Gaussian (Prob)", lambda x: gaussian_filter(np.array(x), 15, 0, axes=(0,))
)
CONFIG_REGISTRY.register_real_time_filter(
    "Savgol (Prob)", lambda x: savgol_filter(np.array(x), 111, 3, axis=0)
)
```

- [ ] **Step 5: Add `predict_proba_function` to every classifier `register_model` call**

For each classifier in `default_config.py`, add `predict_proba_function=` as the last argument.

**"Fuzzy Base Classifier"** (around line 87):
```python
CONFIG_REGISTRY.register_model(
    "Fuzzy Base Classifier",
    MultiViewFuzzyNet,
    True,
    fuzzy_base_models.save,
    fuzzy_base_models.load,
    fuzzy_base_models.train,
    fuzzy_base_models.predict,
    {
        "hidden_dim": {"start_value": 32, "end_value": 256, "step": 32, "default_value": 128},
        "dropout": {"start_value": 0.0, "end_value": 0.5, "step": 0.05, "default_value": 0.1},
    },
    {
        "num_views": 4,
        "num_classes": 9,
        "in_dim_per_view": 32,
    },
    predict_proba_function=fuzzy_base_models.predict_proba,
)
```

**"CatBoost Classifier"** (around line 107):
```python
CONFIG_REGISTRY.register_model(
    "CatBoost Classifier",
    CatBoostClassifier,
    True,
    catboost_models.save,
    catboost_models.load,
    catboost_models.train,
    catboost_models.predict,
    {
        "iterations": {"start_value": 10, "end_value": 10000, "step": 100, "default_value": 1000},
        "l2_leaf_reg": {"start_value": 1, "end_value": 10, "step": 1, "default_value": 5},
        "border_count": {"start_value": 1, "end_value": 255, "step": 1, "default_value": 254},
    },
    {
        "task_type": "GPU" if get_gpu_device_count() > 0 else "CPU",
        "train_dir": None,
    },
    predict_proba_function=catboost_models.predict_proba,
)
```

**"Cursor CatBoost Classifier"** (around line 141):
```python
CONFIG_REGISTRY.register_model(
    "Cursor CatBoost Classifier",
    CatBoostClassifier,
    True,
    catboost_models.save,
    catboost_models.load,
    catboost_models.train,
    catboost_models.predict,
    {
        "iterations": {"start_value": 10, "end_value": 10000, "step": 10, "default_value": 300},
        "depth": {"start_value": 1, "end_value": 100, "step": 1, "default_value": 10},
        "l2_leaf_reg": {"start_value": 0.001, "end_value": 10, "step": 0.001, "default_value": 0.014},
        "border_count": {"start_value": 1, "end_value": 255, "step": 1, "default_value": 254},
        "learning_rate": {"start_value": 0.01, "end_value": 10, "step": 0.01, "default_value": 0.04},
    },
    {
        "task_type": "GPU" if get_gpu_device_count() > 0 else "CPU",
        "train_dir": None,
    },
    predict_proba_function=catboost_models.predict_proba,
)
```

**"AdaBoost Classifier"** (around line 187):
```python
CONFIG_REGISTRY.register_model(
    "AdaBoost Classifier",
    AdaBoostClassifier,
    True,
    sklearn_models.save,
    sklearn_models.load,
    sklearn_models.train,
    sklearn_models.predict,
    {
        "n_estimators": {"start_value": 10, "end_value": 1000, "step": 10, "default_value": 100},
        "learning_rate": {"start_value": 0.1, "end_value": 1, "step": 0.1, "default_value": 0.1},
    },
    predict_proba_function=sklearn_models.predict_proba,
)
```

**"SVM Classifier"** (around line 222):
```python
CONFIG_REGISTRY.register_model(
    "SVM Classifier",
    SVC,
    True,
    sklearn_models.save,
    sklearn_models.load,
    sklearn_models.train,
    sklearn_models.predict,
    {
        "C": {"start_value": 1e-4, "end_value": 1, "step": 1e-4, "default_value": 1e-2},
        "gamma": {"start_value": 1e-4, "end_value": 1, "step": 1e-4, "default_value": 1e-2},
    },
    {"kernel": "rbf"},
    predict_proba_function=sklearn_models.predict_proba,
)
```

**"MLP Classifier"** (around line 247):
```python
CONFIG_REGISTRY.register_model(
    "MLP Classifier",
    MLPClassifier,
    True,
    sklearn_models.save,
    sklearn_models.load,
    sklearn_models.train,
    sklearn_models.predict,
    {
        "hidden_layer_sizes": {"start_value": 10, "end_value": 1000, "step": 10, "default_value": 100},
        "alpha": {"start_value": 1e-4, "end_value": 1, "step": 1e-4, "default_value": 1e-4},
    },
    {"activation": "relu"},
    predict_proba_function=sklearn_models.predict_proba,
)
```

**"LDA Classifier"** (around line 272):
```python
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
```

- [ ] **Step 6: Run the registry tests to confirm they pass**

```bash
pytest tests/test_classifier_smoothing.py -v
```
Expected: all tests PASS.

- [ ] **Step 7: Commit**

```bash
git add myogestic/default_config.py tests/test_classifier_smoothing.py
git commit -m "feat: register majority vote and prob smoothing filters; wire predict_proba"
```

---

## Task 6: Expand classifier branch in `model.py`

**Files:**
- Modify: `myogestic/models/core/model.py`

- [ ] **Step 1: Add `MAJORITY_VOTE_WINDOW` constant and new buffers to `__init__`**

At the top of `myogestic/models/core/model.py`, after the existing imports, add:

```python
from collections import Counter

MAJORITY_VOTE_WINDOW = 15
```

In `MyoGesticModel.__init__`, add two new attributes after `self.past_predictions: list = []`:

```python
self.past_probs: list = []
self.predict_proba_function = None
```

- [ ] **Step 2: Rewrite the classifier branch in `predict`**

Replace lines 73–74 in `predict`:

```python
        if self.is_classifier:
            return (prediction, None, None) if prediction != -1 else (-1, None, None)
```

with:

```python
        if self.is_classifier:
            if prediction == -1:
                return (-1, None, None)

            if selected_real_time_filter == "Majority Vote":
                self.past_predictions.append(int(prediction))
                if len(self.past_predictions) > MAJORITY_VOTE_WINDOW:
                    self.past_predictions.pop(0)
                prediction_after_filter = int(
                    Counter(self.past_predictions).most_common(1)[0][0]
                )
                return (int(prediction), prediction_after_filter, selected_real_time_filter)

            if (
                selected_real_time_filter.endswith("(Prob)")
                and self.predict_proba_function is not None
            ):
                base_filter = selected_real_time_filter[: -len(" (Prob)")]
                proba = self.predict_proba_function(self.model, input, self.is_classifier)
                if proba is not None:
                    self.past_probs.append(list(proba))
                    fps = (
                        self.model_information["device_information"]["sampling_frequency"]
                        // self.model_information["device_information"]["samples_per_frame"]
                    )
                    if len(self.past_probs) > fps * 5:
                        self.past_probs.pop(0)
                    if len(self.past_probs) > 1:
                        smoothed = CONFIG_REGISTRY.real_time_filters_map[base_filter](
                            self.past_probs
                        )
                        prediction_after_filter = int(np.argmax(smoothed[-1]))
                    else:
                        prediction_after_filter = None
                    return (int(prediction), prediction_after_filter, selected_real_time_filter)

            return (int(prediction), None, None)
```

- [ ] **Step 3: Verify the module still imports**

```bash
cd C:/Users/yh02ymyr/Desktop/myogestic2/MyoGestic
python -c "from myogestic.models.core.model import MyoGesticModel; print('OK')"
```
Expected: `OK`

- [ ] **Step 4: Run all tests**

```bash
pytest tests/test_classifier_smoothing.py -v
```
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add myogestic/models/core/model.py
git commit -m "feat: expand classifier predict branch with majority vote and prob smoothing"
```

---

## Task 7: Wire `predict_proba_function` in `interface.py`

**Files:**
- Modify: `myogestic/models/interface.py`

- [ ] **Step 1: Set `predict_proba_function` after loading a model**

In `myogestic/models/interface.py`, in `load_model`, after the line:

```python
        self.predict_function = CONFIG_REGISTRY.models_functions_map[model_name]["predict"]
```

add:

```python
        self.model.predict_proba_function = CONFIG_REGISTRY.models_functions_map[model_name].get(
            "predict_proba"
        )
```

- [ ] **Step 2: Verify the module still imports**

```bash
cd C:/Users/yh02ymyr/Desktop/myogestic2/MyoGestic
python -c "from myogestic.models.interface import MyoGesticModelInterface; print('OK')"
```
Expected: `OK`

- [ ] **Step 3: Run all tests**

```bash
pytest tests/test_classifier_smoothing.py -v
```
Expected: all PASS.

- [ ] **Step 4: Commit**

```bash
git add myogestic/models/interface.py
git commit -m "feat: set predict_proba_function on model load"
```

---

## Task 8: Final smoke test

- [ ] **Step 1: Run full test suite**

```bash
cd C:/Users/yh02ymyr/Desktop/myogestic2/MyoGestic
pytest tests/ -v
```
Expected: all tests PASS (pre-existing scripts that use `if __name__ == "__main__"` are not collected by pytest and will be ignored).

- [ ] **Step 2: Verify the 4 new filters appear in the registry**

```bash
python -c "
from myogestic.utils.config import CONFIG_REGISTRY
filters = list(CONFIG_REGISTRY.real_time_filters_map.keys())
print(filters)
assert 'Majority Vote' in filters
assert '1 Euro (Prob)' in filters
assert 'Gaussian (Prob)' in filters
assert 'Savgol (Prob)' in filters
print('All new filters present')
"
```
Expected:
```
['Identity', 'Gaussian', 'Savgol', '1 Euro', 'Majority Vote', '1 Euro (Prob)', 'Gaussian (Prob)', 'Savgol (Prob)']
All new filters present
```

- [ ] **Step 3: Final commit**

```bash
git add -A
git commit -m "feat: classifier real-time smoothing complete"
```
