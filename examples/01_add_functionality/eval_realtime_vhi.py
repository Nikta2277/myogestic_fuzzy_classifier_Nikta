import pickle
import numpy as np
from pathlib import Path
from collections import Counter


PRED_DIR = Path(
    r"C:\Users\yh02ymyr\Desktop\myogestic2\MyoGestic\myogestic\data\predictions"
)
FILE_PREFIX = "VHI_Prediction_20260518_145843433679_bundle"


REFERENCE_VECTORS: dict[int, np.ndarray] = {
    0: np.array([0,    0,    0,    0,    0,    0,    0, 0, 0]),  # Rest
    1: np.array([0,    0,    1,    0,    0,    0,    0, 0, 0]),  # Index
    2: np.array([1,    0,    0,    0,    0,    0,    0, 0, 0]),  # Thumb
    3: np.array([0,    0,    0,    1,    0,    0,    0, 0, 0]),  # Middle
    4: np.array([0,    0,    0,    0,    1,    0,    0, 0, 0]),  # Ring
    5: np.array([0,    0,    0,    0,    0,    1,    0, 0, 0]),  # Pinky
    6: np.array([0.67, 1,    1,    1,    1,    1,    0, 0, 0]),  # Grasp
    7: np.array([0.45, 1,    0.6,  0,    0,    0,    0, 0, 0]),  # 2-finger pinch
    8: np.array([0.55, 1,    0.65, 0.65, 0,    0,    0, 0, 0]),  # 3-finger pinch
}


CLASS_NAMES = {
    0: "Rest",
    1: "Index",
    2: "Thumb",
    3: "Middle",
    4: "Ring",
    5: "Pinky",
    6: "Grasp",
    7: "2-finger pinch",
    8: "3-finger pinch",
}


_REF_IDS: list[int] = list(REFERENCE_VECTORS.keys())
_REF_MAT: np.ndarray = np.stack([REFERENCE_VECTORS[k] for k in _REF_IDS])


def find_prediction_file(prefix: str) -> Path:
    matches = sorted(PRED_DIR.glob(prefix + "*.pkl"))

    if not matches:
        raise FileNotFoundError(
            f"No .pkl found in {PRED_DIR} starting with '{prefix}'"
        )

    return matches[0]


def decode_hand_vectors(x: np.ndarray, max_distance: float = 0.35):
    x = np.asarray(x, dtype=float)

    if x.ndim != 2 or x.shape[0] != 9:
        raise ValueError(f"Expected shape (9, T), got {x.shape}")

    dists = np.linalg.norm(
        x.T[:, np.newaxis, :] - _REF_MAT[np.newaxis, :, :],
        axis=2,
    )

    best_idx = np.argmin(dists, axis=1)
    best_dist = dists[np.arange(len(best_idx)), best_idx]

    y = np.where(
        best_dist <= max_distance,
        np.array(_REF_IDS)[best_idx],
        -1,
    )

    unknown_mask = y == -1
    unknown_counter = Counter(
        tuple(col) for col in x.T[unknown_mask].tolist()
    )

    return y, unknown_counter


def confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int = 9,
) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=int)

    for t, p in zip(y_true, y_pred):
        if 0 <= t < n_classes and 0 <= p < n_classes:
            cm[t, p] += 1

    return cm


def per_class_metrics(cm: np.ndarray):
    eps = 1e-12

    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0).astype(float) - tp
    fn = cm.sum(axis=1).astype(float) - tp

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    support = cm.sum(axis=1)

    return precision, recall, f1, support


def print_summary_by_true_class(cm: np.ndarray):
    """
    Keeps the detailed output:
    each true class, support, correct predictions,
    and most common wrong predicted classes.
    """
    print("\n=== Movement-by-movement summary ===")

    for i in range(9):
        row = cm[i]
        support = int(row.sum())
        name = CLASS_NAMES[i]

        if support == 0:
            print(f"{i} ({name}): not present in this recording")
            continue

        correct = int(row[i])
        correct_pct = 100 * correct / support

        wrong = []
        for j, cnt in enumerate(row):
            if j != i and cnt > 0:
                wrong.append((int(cnt), j))

        wrong.sort(reverse=True)

        print(f"\n{i} ({name})")
        print(f"  Support: {support}")
        print(f"  Correct: {correct} / {support}  ({correct_pct:.1f}%)")

        if wrong:
            print("  Most common wrong predictions:")
            for cnt, j in wrong[:3]:
                pct = 100 * cnt / support
                print(f"    -> {j} ({CLASS_NAMES[j]}): {cnt}  ({pct:.1f}%)")
        else:
            print("  No wrong predictions")


def print_easy_average_wrong_summary(cm: np.ndarray):
    """
    Easy-to-understand average summary.

    This does NOT remove the detailed wrong-class output.
    It adds a clean summary saying:

    For each true movement:
        total wrong = support - correct
        wrong rate = total wrong / support

    Then it also gives:
        macro average wrong rate = average of class wrong rates
        micro average wrong rate = total wrong / total samples
    """

    print("\n=== Easy average wrong summary ===")
    print(
        "Meaning: For each movement, all wrong predictions are first added together.\n"
        "Then we divide by the total number of samples of that movement.\n"
        "So this is not counting each wrong target separately; it is one wrong rate per movement."
    )

    print("\nID  Movement          Support   Correct   Wrong   Wrong rate")

    class_wrong_rates = []

    total_support = 0
    total_correct = 0
    total_wrong = 0

    for i in range(cm.shape[0]):
        row = cm[i]
        support = int(row.sum())
        name = CLASS_NAMES[i]

        if support == 0:
            print(f"{i:<3} {name:<17} 0         -         -       -")
            continue

        correct = int(row[i])
        wrong = support - correct
        wrong_rate = wrong / support
        wrong_pct = 100 * wrong_rate

        class_wrong_rates.append(wrong_rate)

        total_support += support
        total_correct += correct
        total_wrong += wrong

        print(
            f"{i:<3} {name:<17} "
            f"{support:<9} "
            f"{correct:<9} "
            f"{wrong:<7} "
            f"{wrong_pct:.1f}%"
        )

    if total_support == 0:
        print("\nNo valid samples.")
        return

    macro_avg_wrong_rate = 100 * float(np.mean(class_wrong_rates))
    micro_avg_wrong_rate = 100 * total_wrong / total_support
    overall_accuracy = 100 * total_correct / total_support

    print("\n--- Final average interpretation ---")
    print(
        f"Total samples evaluated: {total_support}\n"
        f"Total correct predictions: {total_correct}\n"
        f"Total wrong predictions: {total_wrong}\n"
        f"Overall accuracy: {overall_accuracy:.1f}%\n"
        f"Overall wrong rate: {micro_avg_wrong_rate:.1f}%"
    )

    print("\nTwo possible averages:")
    print(
        f"1. Micro-average wrong rate: {micro_avg_wrong_rate:.1f}%\n"
        f"   This uses all samples together: total wrong / total samples.\n"
        f"   Formula: {total_wrong} / {total_support}"
    )

    print(
        f"\n2. Macro-average wrong rate: {macro_avg_wrong_rate:.1f}%\n"
        f"   This first calculates the wrong rate of each movement,\n"
        f"   then averages those movement-level wrong rates.\n"
        f"   This gives every movement equal importance."
    )


def print_per_class_metrics(
    precision: np.ndarray,
    recall: np.ndarray,
    f1: np.ndarray,
    support: np.ndarray,
):
    print("\n=== Per-class metrics ===")
    print("ID  Name              Precision   Recall   F1      Support")

    for i in range(9):
        print(
            f"{i:<3} {CLASS_NAMES[i]:<17} "
            f"{precision[i]:<11.3f} "
            f"{recall[i]:<8.3f} "
            f"{f1[i]:<7.3f} "
            f"{int(support[i])}"
        )


def print_best_worst_classes(
    recall: np.ndarray,
    support: np.ndarray,
):
    present = [
        (i, recall[i], int(support[i]))
        for i in range(9)
        if support[i] > 0
    ]

    present_sorted = sorted(
        present,
        key=lambda x: x[1],
        reverse=True,
    )

    print("\n=== Best recognized movements by recall ===")
    for i, r, s in present_sorted[:3]:
        print(f"  {i} ({CLASS_NAMES[i]}): recall={r:.3f}, support={s}")

    print("\n=== Worst recognized movements by recall ===")
    for i, r, s in present_sorted[-3:]:
        print(f"  {i} ({CLASS_NAMES[i]}): recall={r:.3f}, support={s}")


def print_biggest_confusions(cm: np.ndarray, top_k: int = 10):
    confusions = []

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                confusions.append((int(cm[i, j]), i, j))

    confusions.sort(reverse=True)

    print("\n=== Biggest confusions ===")

    if not confusions:
        print("  None")
        return

    for cnt, i, j in confusions[:top_k]:
        print(
            f"  True {i} ({CLASS_NAMES[i]}) "
            f"-> Pred {j} ({CLASS_NAMES[j]}): {cnt}"
        )


def print_unknowns(
    title: str,
    unknown_counter: Counter,
    top_k: int = 10,
):
    total = sum(unknown_counter.values())

    print(f"\n{title}")
    print(f"Total unknown samples: {total}")

    if total == 0:
        print("  None")
        return

    for vec, cnt in unknown_counter.most_common(top_k):
        print(f"  {list(vec)} -> {cnt}")


def evaluate(
    pkl_path: Path,
    max_distance: float = 0.35,
):
    with pkl_path.open("rb") as f:
        d = pickle.load(f)

    gt = d["ground_truth"]
    ph = d["predicted_hand"]

    y_true, unknown_gt = decode_hand_vectors(
        gt,
        max_distance=max_distance,
    )

    y_pred, unknown_pred = decode_hand_vectors(
        ph,
        max_distance=max_distance,
    )

    valid = (y_true >= 0) & (y_pred >= 0)

    y_true_v = y_true[valid]
    y_pred_v = y_pred[valid]

    cm = confusion_matrix(
        y_true_v,
        y_pred_v,
        n_classes=9,
    )

    precision, recall, f1, support = per_class_metrics(cm)

    acc = float((y_true_v == y_pred_v).mean()) if len(y_true_v) else 0.0

    print("File:", pkl_path)
    print("Samples total:", len(y_true))
    print("Valid decoded samples:", len(y_true_v))
    print("Unknown GT samples:", int((y_true < 0).sum()))
    print("Unknown Pred samples:", int((y_pred < 0).sum()))
    print(f"Accuracy decoded hand-state: {acc:.4f}")

    print_per_class_metrics(precision, recall, f1, support)

    print("\nConfusion matrix, rows=true, columns=predicted:")
    print(cm)

    # Keep this detailed part
    print_summary_by_true_class(cm)

    # Add the easier average explanation
    print_easy_average_wrong_summary(cm)

    print_best_worst_classes(recall, support)
    print_biggest_confusions(cm, top_k=10)

    print_unknowns(
        "=== Most frequent unknown GT vectors ===",
        unknown_gt,
        top_k=10,
    )

    print_unknowns(
        "=== Most frequent unknown predicted vectors ===",
        unknown_pred,
        top_k=10,
    )


if __name__ == "__main__":
    p = find_prediction_file(FILE_PREFIX)
    evaluate(p, max_distance=0.35)