# Classifier Real-Time Smoothing

**Date:** 2026-04-28  
**Status:** Approved

## Problem

Real-time filters (1 Euro, Gaussian, Savgol, Identity) are regression-only. For classifiers, `model.py` unconditionally returns `(class_id, None, None)`, so `predictions_after_filters` is always saved as null and the filter combo box has no effect.

## Goal

Add majority vote and probability-smoothed variants as explicit named filter options for all classifiers (sklearn, CatBoost, Fuzzy Base) in the existing dropdown — no new UI.

## Final Dropdown

```
Identity
Gaussian
Savgol
1 Euro
Majority Vote
1 Euro (Prob)
Gaussian (Prob)
Savgol (Prob)
```

`(Prob)` variants are the primary path for classifier smoothing. On a regression model they are undefined (not reachable in normal use — classifiers and regressors don't share a bundle).

## Approach: Option A — Extend `model.py` directly

### Data Flow

```
predict_function(model, input)  →  raw class label          [unchanged]

if filter == "Identity":
    prediction_after_filter = None                           [unchanged]

elif filter == "Majority Vote":
    past_predictions ← append label, cap at MAJORITY_VOTE_WINDOW frames
    prediction_after_filter = most_common(past_predictions)

elif filter ends with "(Prob)":   # "1 Euro (Prob)", "Gaussian (Prob)", "Savgol (Prob)"
    base_filter = filter.removesuffix(" (Prob)")             # → "1 Euro", etc.
    predict_proba_function(model, input)  →  prob vector (n_classes,)
    past_probs ← append probs, cap at 5-second window
    smoothed = real_time_filters_map[base_filter](past_probs)
    prediction_after_filter = int(argmax(smoothed[-1]))
    # returns None during warmup (< 5s), falls back to raw label in online.py

else:  # 1 Euro / Gaussian / Savgol selected on a classifier → treat as Identity
    prediction_after_filter = None

return (raw_class_label, prediction_after_filter, selected_filter_name)
```

`prediction_before_filter` = raw class label (unchanged).  
`prediction_after_filter` = None / voted label / smoothed-argmax label.  
`online.py` already falls back to `prediction_before_filter` when `prediction_after_filter is None`.

### Parameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| `MAJORITY_VOTE_WINDOW` | 15 frames | ~500 ms at 32 fps; no warmup, votes from frame 1 |
| Prob smoothing window | 5-second cap | Same as regression; returns None during warmup |

### Files Changed

| File | Change |
|------|--------|
| `myogestic/models/core/model.py` | Add `past_probs: list` buffer + `predict_proba_function` attr; expand classifier branch with routing |
| `myogestic/models/interface.py` | Look up optional `"predict_proba"` from `models_functions_map` on load; set `model.predict_proba_function` |
| `myogestic/default_config.py` | Register `"Majority Vote"`, `"1 Euro (Prob)"`, `"Gaussian (Prob)"`, `"Savgol (Prob)"` filters; add `predict_proba` to each classifier's `register_model` call |
| `myogestic/utils/config.py` | Add `"predict_proba"` as optional key in type hints only |
| `myogestic/models/definitions/sklearn_models.py` | Add `predict_proba(model, input, is_classifier) → np.ndarray` via `model.predict_proba()` |
| `myogestic/models/definitions/catboost_models.py` | Same — CatBoost also has `.predict_proba()` |
| `myogestic/models/definitions/fuzzy_base_models.py` | Add `predict_proba` — forward pass + `softmax(logits)` as numpy array |

### predict_proba Signature (all three models)

```python
def predict_proba(model, input: np.ndarray, is_classifier: bool) -> np.ndarray:
    """Returns probability vector shape (n_classes,), or None if not a classifier."""
```

Same signature as `predict` — plugs into the same registry slot.

### Registration of New Filters

```python
# default_config.py
from collections import Counter

def _majority_vote(labels):
    return Counter(labels).most_common(1)[0][0]

CONFIG_REGISTRY.register_real_time_filter("Majority Vote", _majority_vote)
# (Prob) variants are sentinel names; model.py strips suffix and routes to base filter
CONFIG_REGISTRY.register_real_time_filter("1 Euro (Prob)", _one_euro_filter)
CONFIG_REGISTRY.register_real_time_filter("Gaussian (Prob)", lambda x: gaussian_filter(np.array(x), 15, 0, axes=(0,)))
CONFIG_REGISTRY.register_real_time_filter("Savgol (Prob)", lambda x: savgol_filter(np.array(x), 111, 3, axis=0))
```

`model.py` detects `"(Prob)"` suffix to activate the classifier probability path.  
`model.py` detects `"Majority Vote"` to activate the label-voting path.  
All other filter names on a classifier → `prediction_after_filter = None` (Identity behaviour).

## Out of Scope

- Configurable window sizes via GUI spinners
- New visual feedback for smoothed vs raw classifier output
