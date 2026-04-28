# Classifier Real-Time Smoothing

**Date:** 2026-04-28  
**Status:** Approved

## Problem

Real-time filters (1 Euro, Gaussian, Savgol, Identity) are regression-only. For classifiers, `model.py` unconditionally returns `(class_id, None, None)`, so `predictions_after_filters` is always saved as null and the filter combo box has no effect.

## Goal

Make two smoothing strategies available to all classifiers (sklearn, CatBoost, Fuzzy Base) through the existing filter dropdown — no new UI.

## Approach: Option A — Extend `model.py` directly

### Data Flow

```
predict_function(model, input)  →  raw class label          [unchanged]

if filter == "Identity":
    prediction_after_filter = None                           [unchanged]

elif filter == "Majority Vote":
    past_predictions ← append label, cap at MAJORITY_VOTE_WINDOW frames
    prediction_after_filter = most_common(past_predictions)

else:  # 1 Euro, Gaussian, Savgol, …
    predict_proba_function(model, input)  →  prob vector (n_classes,)
    past_probs ← append probs, cap at 5-second window
    smoothed = real_time_filters_map[filter](past_probs)
    prediction_after_filter = int(argmax(smoothed[-1]))
    # returns None during warmup (< 5s), falls back to raw label in online.py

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
| `myogestic/models/core/model.py` | Add `past_probs: list` buffer + `predict_proba_function` attr; expand classifier branch with 3-way routing |
| `myogestic/models/interface.py` | Look up optional `"predict_proba"` from `models_functions_map` on load; set `model.predict_proba_function` |
| `myogestic/default_config.py` | Register `"Majority Vote"` filter; add `predict_proba` to each classifier's `register_model` call |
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

### Majority Vote Registration

```python
# default_config.py
from collections import Counter

def _majority_vote(labels):
    return Counter(labels).most_common(1)[0][0]

CONFIG_REGISTRY.register_real_time_filter("Majority Vote", _majority_vote)
```

`model.py` intercepts the "Majority Vote" name before calling the registry function for regression — regression models are unaffected.

## Out of Scope

- Configurable window sizes via GUI spinners
- Probability smoothing for regression models (already supported)
- New visual feedback for smoothed vs raw classifier output
