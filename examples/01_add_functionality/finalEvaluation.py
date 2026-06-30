import pickle
import numpy as np
from pathlib import Path
from collections import Counter
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, f1_score


# =========================
# 1. FILE PATH
# =========================

PRED_FILE = Path(
    r"C:\Users\yh02ymyr\Desktop\myogestic2\MyoGestic\myogestic\data\predictions\VHI_Prediction_20260605_111405876668_bundle.pkl"
)


# =========================
# 2. CLASS NAMES
# =========================

CLASS_NAMES = {
    0: "Rest",
    1: "Index",
    2: "Thumb",
    3: "Middle",
    4: "Ring",
    5: "Pinky",
    6: "Fist",
    7: "Pinch",
    8: "3FPinch",
}


# VHI reference vectors
# These must match your PREDICTION2INTERFACE_MAP
REFERENCE_VECTORS = {
    0: np.array([0,    0, 0,    0,    0, 0, 0, 0, 0]),  # Rest

    1: np.array([0,    0, 1,    0,    0, 0, 0, 0, 0]),  # Index
    2: np.array([1,    0, 0,    0,    0, 0, 0, 0, 0]),  # Thumb
    3: np.array([0,    0, 0,    1,    0, 0, 0, 0, 0]),  # Middle
    4: np.array([0,    0, 0,    0,    1, 0, 0, 0, 0]),  # Ring
    5: np.array([0,    0, 0,    0,    0, 1, 0, 0, 0]),  # Pinky

    # These are the important corrected ones:
    6: np.array([0.67, 1, 1,    1,    1, 1, 0, 0, 0]),  # Fist
    7: np.array([0.45, 1, 0.60, 0,    0, 0, 0, 0, 0]),  # Pinch
    8: np.array([0.55, 1, 0.65, 0.65, 0, 0, 0, 0, 0]),  # 3FPinch
}

# =========================
# 3. DECODING FUNCTION
# =========================

def decode_hand_states(hand_states, reference_vectors, max_distance=0.35):
    """
    Decode VHI hand-state vectors into class IDs using nearest reference vector.

    Parameters
    ----------
    hand_states : np.ndarray
        Shape should be (9, N) or (N, 9).
    reference_vectors : dict
        Dictionary mapping class ID to reference vector.
    max_distance : float
        If nearest distance is larger than this, sample is marked unknown as -1.

    Returns
    -------
    decoded : np.ndarray
        Class ID per sample, shape (N,).
    distances : np.ndarray
        Nearest distance per sample.
    """

    arr = np.asarray(hand_states)

    if arr.shape[0] == 9:
        arr = arr.T

    ref_ids = np.array(list(reference_vectors.keys()))
    refs = np.stack([reference_vectors[i] for i in ref_ids], axis=0)

    decoded = []
    distances = []

    for x in arr:
        dists = np.linalg.norm(refs - x[None, :], axis=1)
        best_idx = np.argmin(dists)
        best_dist = dists[best_idx]

        if best_dist <= max_distance:
            decoded.append(ref_ids[best_idx])
        else:
            decoded.append(-1)

        distances.append(best_dist)

    return np.array(decoded), np.array(distances)


# =========================
# 4. LOAD BUNDLE
# =========================

with open(PRED_FILE, "rb") as f:
    bundle = pickle.load(f)

print("\n==============================")
print("Loaded bundle")
print("==============================")
print(PRED_FILE)

print("\nAvailable keys:")
for key in bundle.keys():
    value = bundle[key]
    if isinstance(value, np.ndarray):
        print(f"{key}: shape {value.shape}")
    else:
        print(f"{key}: {type(value)}")


# =========================
# 5. BASIC INFO
# =========================

print("\n==============================")
print("Basic information")
print("==============================")

if "selected_real_time_filters" in bundle:
    print("Selected real-time filters:")
    print(bundle["selected_real_time_filters"])

if "model_information" in bundle:
    model_info = bundle["model_information"]
    print("\nModel information keys:")
    print(model_info.keys())

    if isinstance(model_info, dict):
        print("\nModel name/type:")
        print(model_info.get("model_name", model_info.get("model_type", "Not found")))

        if "metrics" in model_info:
            print("\nStored model metrics:")
            print(model_info["metrics"])


# =========================
# 6. EVALUATE VHI HAND-STATE OUTPUT
# =========================

print("\n==============================")
print("VHI hand-state evaluation")
print("==============================")

gt_hand = np.asarray(bundle["ground_truth"])
pred_hand = np.asarray(bundle["predicted_hand"])

print("ground_truth shape:", gt_hand.shape)
print("predicted_hand shape:", pred_hand.shape)

gt_decoded, gt_dist = decode_hand_states(gt_hand, REFERENCE_VECTORS)
pred_decoded, pred_dist = decode_hand_states(pred_hand, REFERENCE_VECTORS)

valid_mask = (gt_decoded != -1) & (pred_decoded != -1)

y_true = gt_decoded[valid_mask]
y_pred = pred_decoded[valid_mask]

print("\nTotal hand-state samples:", len(gt_decoded))
print("Valid decoded samples:", len(y_true))
print("Unknown GT samples:", np.sum(gt_decoded == -1))
print("Unknown Pred samples:", np.sum(pred_decoded == -1))

acc = accuracy_score(y_true, y_pred)
macro_f1 = f1_score(y_true, y_pred, labels=list(CLASS_NAMES.keys()), average="macro", zero_division=0)
weighted_f1 = f1_score(y_true, y_pred, labels=list(CLASS_NAMES.keys()), average="weighted", zero_division=0)

print(f"\nAccuracy decoded hand-state: {acc:.4f}")
print(f"Macro F1: {macro_f1:.4f}")
print(f"Weighted F1: {weighted_f1:.4f}")


# =========================
# 7. PER-CLASS METRICS
# =========================

print("\n==============================")
print("Per-class metrics")
print("==============================")

labels = list(CLASS_NAMES.keys())

precision, recall, f1, support = precision_recall_fscore_support(
    y_true,
    y_pred,
    labels=labels,
    zero_division=0
)

print(f"{'ID':<4}{'Name':<12}{'Precision':<12}{'Recall':<12}{'F1':<12}{'Support':<10}{'Correct':<10}")

for i, class_id in enumerate(labels):
    class_mask = y_true == class_id
    correct = np.sum((y_true == class_id) & (y_pred == class_id))

    print(
        f"{class_id:<4}"
        f"{CLASS_NAMES[class_id]:<12}"
        f"{precision[i]:<12.3f}"
        f"{recall[i]:<12.3f}"
        f"{f1[i]:<12.3f}"
        f"{support[i]:<10}"
        f"{correct:<10}"
    )


# =========================
# 8. MOST COMMON WRONG PREDICTIONS
# =========================

print("\n==============================")
print("Most common wrong predictions")
print("==============================")

for class_id in labels:
    class_mask = y_true == class_id
    true_count = np.sum(class_mask)

    wrong_preds = y_pred[class_mask & (y_pred != class_id)]

    print(f"\n{class_id} ({CLASS_NAMES[class_id]})")
    print(f"  Support: {true_count}")

    correct = np.sum((y_true == class_id) & (y_pred == class_id))
    if true_count > 0:
        print(f"  Correct: {correct} / {true_count} ({100 * correct / true_count:.1f}%)")
    else:
        print("  Correct: 0 / 0")

    if len(wrong_preds) == 0:
        print("  No wrong predictions.")
        continue

    print("  Most common wrong predictions:")

    counter = Counter(wrong_preds)
    for wrong_class, count in counter.most_common():
        percentage = 100 * count / true_count
        print(
            f"    -> {wrong_class} ({CLASS_NAMES[wrong_class]}): "
            f"{count} ({percentage:.1f}%)"
        )


# =========================
# 9. AVERAGE WRONG PREDICTIONS
# =========================

print("\n==============================")
print("Average wrong predictions summary")
print("==============================")

wrong_mask = y_true != y_pred
wrong_true = y_true[wrong_mask]
wrong_pred = y_pred[wrong_mask]

print("Total wrong decoded samples:", len(wrong_pred))

wrong_pair_counter = Counter(zip(wrong_true, wrong_pred))

print("\nMost common wrong pairs overall:")
for (true_class, pred_class), count in wrong_pair_counter.most_common():
    percentage_of_all_wrong = 100 * count / len(wrong_pred)
    percentage_of_all_valid = 100 * count / len(y_true)

    print(
        f"True {true_class} ({CLASS_NAMES[true_class]}) "
        f"-> Pred {pred_class} ({CLASS_NAMES[pred_class]}): "
        f"{count} samples | "
        f"{percentage_of_all_wrong:.1f}% of all wrong | "
        f"{percentage_of_all_valid:.1f}% of all valid"
    )


# =========================
# 10. DIRECT BEFORE/AFTER FILTER EVALUATION
# =========================

print("\n==============================")
print("Direct class-label stream evaluation")
print("==============================")

if (
    "predictions_before_filters" in bundle
    and "predictions_after_filters" in bundle
    and "ground_truth" in bundle
):
    pred_before = np.asarray(bundle["predictions_before_filters"]).squeeze()
    pred_after = np.asarray(bundle["predictions_after_filters"]).squeeze()

    print("predictions_before_filters shape:", pred_before.shape)
    print("predictions_after_filters shape:", pred_after.shape)

    # Decode ground truth hand-state and align length to prediction stream
    gt_stream = gt_decoded

    min_len_before = min(len(gt_stream), len(pred_before))
    min_len_after = min(len(gt_stream), len(pred_after))

    gt_before = gt_stream[:min_len_before]
    gt_after = gt_stream[:min_len_after]

    pred_before = pred_before[:min_len_before].astype(int)
    pred_after = pred_after[:min_len_after].astype(int)

    valid_before = gt_before != -1
    valid_after = gt_after != -1

    acc_before = accuracy_score(gt_before[valid_before], pred_before[valid_before])
    acc_after = accuracy_score(gt_after[valid_after], pred_after[valid_after])

    print(f"\nAccuracy before filters vs aligned GT: {acc_before:.4f}")
    print(f"Accuracy after filters vs aligned GT: {acc_after:.4f}")

    min_len_compare = min(len(bundle["predictions_before_filters"]), len(bundle["predictions_after_filters"]))

    before_compare = np.asarray(bundle["predictions_before_filters"][:min_len_compare]).squeeze()
    after_compare = np.asarray(bundle["predictions_after_filters"][:min_len_compare]).squeeze()

    same_count = np.sum(before_compare == after_compare)
    changed_count = np.sum(before_compare != after_compare)

    print("\nBefore vs after filter comparison:")
    print(f"Same predictions: {same_count} / {min_len_compare} ({100 * same_count / min_len_compare:.1f}%)")
    print(f"Changed predictions: {changed_count} / {min_len_compare} ({100 * changed_count / min_len_compare:.1f}%)")

else:
    print("Required before/after prediction keys were not found.")