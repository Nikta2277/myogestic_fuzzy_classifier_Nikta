import pickle
import numpy as np
from pathlib import Path
from collections import Counter

PRED_DIR = Path(r"C:\Users\yh02ymyr\Desktop\myogestic2\MyoGestic\myogestic\data\predictions")
FILE_PREFIX = "VHI_Prediction_20260227_113112993971_bundle"

# Runtime mapping from NeuroOrthosisOutputSystem
CLASS_TO_VECTOR = {
    0: [0, 0, 0, 0, 0, 0, 0, 0, 0],  # Rest
    1: [0, 0, 1, 0, 0, 0, 0, 0, 0],  # Index
    2: [1, 0, 0, 0, 0, 0, 0, 0, 0],  # Thumb
    3: [0, 0, 0, 1, 0, 0, 0, 0, 0],  # Middle
    4: [0, 0, 0, 0, 1, 0, 0, 0, 0],  # Ring
    5: [0, 0, 0, 0, 0, 1, 0, 0, 0],  # Pinky
    6: [1, 1, 1, 1, 1, 1, 0, 0, 0],  # Grasp
    7: [1, 1, 1, 0, 0, 0, 0, 0, 0],  # 2-finger pinch
    8: [1, 1, 1, 1, 0, 0, 0, 0, 0],  # 3-finger pinch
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

VECTOR_TO_CLASS = {tuple(v): k for k, v in CLASS_TO_VECTOR.items()}


def find_prediction_file(prefix: str) -> Path:
    matches = sorted(PRED_DIR.glob(prefix + "*.pkl"))
    if not matches:
        raise FileNotFoundError(f"No .pkl found in {PRED_DIR} starting with '{prefix}'")
    return matches[0]


def decode_hand_vectors(x: np.ndarray, threshold: float = 0.5):
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[0] != 9:
        raise ValueError(f"Expected shape (9,T), got {x.shape}")

    xb = (x > threshold).astype(int)

    y = np.full(xb.shape[1], -1, dtype=int)
    unknown_counter = Counter()

    for t in range(xb.shape[1]):
        col = tuple(xb[:, t].tolist())
        cls = VECTOR_TO_CLASS.get(col, -1)
        y[t] = cls
        if cls == -1:
            unknown_counter[col] += 1

    return y, unknown_counter


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 9) -> np.ndarray:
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


def print_unknowns(title: str, unknown_counter: Counter, top_k: int = 10):
    total = sum(unknown_counter.values())
    print(f"\n{title}")
    print(f"Total unknown samples: {total}")
    if total == 0:
        print("  None")
        return

    for vec, cnt in unknown_counter.most_common(top_k):
        print(f"  {list(vec)} -> {cnt}")


def print_summary_by_true_class(cm: np.ndarray):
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
                wrong.append((cnt, j))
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


def print_best_worst_classes(cm: np.ndarray, recall: np.ndarray, support: np.ndarray):
    present = [(i, recall[i], int(support[i])) for i in range(9) if support[i] > 0]
    present_sorted = sorted(present, key=lambda x: x[1], reverse=True)

    print("\n=== Best recognized movements (by recall) ===")
    for i, r, s in present_sorted[:3]:
        print(f"  {i} ({CLASS_NAMES[i]}): recall={r:.3f}, support={s}")

    print("\n=== Worst recognized movements (by recall) ===")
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
        print(f"  True {i} ({CLASS_NAMES[i]}) -> Pred {j} ({CLASS_NAMES[j]}): {cnt}")


def evaluate(pkl_path: Path, threshold: float = 0.5):
    with pkl_path.open("rb") as f:
        d = pickle.load(f)

    gt = d["ground_truth"]
    ph = d["predicted_hand"]

    y_true, unknown_gt = decode_hand_vectors(gt, threshold=threshold)
    y_pred, unknown_pred = decode_hand_vectors(ph, threshold=threshold)

    valid = (y_true >= 0) & (y_pred >= 0)
    y_true_v = y_true[valid]
    y_pred_v = y_pred[valid]

    acc = float((y_true_v == y_pred_v).mean()) if len(y_true_v) else 0.0
    cm = confusion_matrix(y_true_v, y_pred_v, n_classes=9)
    precision, recall, f1, support = per_class_metrics(cm)

    print("File:", pkl_path)
    print("Samples total:", len(y_true))
    print("Valid decoded samples:", len(y_true_v))
    print("Unknown GT samples:", int((y_true < 0).sum()))
    print("Unknown Pred samples:", int((y_pred < 0).sum()))
    print(f"Accuracy (runtime-map decoded): {acc:.4f}")

    print("\n=== Per-class metrics ===")
    print("ID  Name            Precision  Recall   F1      Support")
    for i in range(9):
        print(
            f"{i:<3} {CLASS_NAMES[i]:<15} "
            f"{precision[i]:<10.3f} {recall[i]:<8.3f} {f1[i]:<7.3f} {int(support[i])}"
        )

    print("\nConfusion matrix (rows=true, cols=pred):")
    print(cm)

    print_summary_by_true_class(cm)
    print_best_worst_classes(cm, recall, support)
    print_biggest_confusions(cm, top_k=10)

    print_unknowns("=== Most frequent unknown GT vectors ===", unknown_gt, top_k=10)
    print_unknowns("=== Most frequent unknown predicted vectors ===", unknown_pred, top_k=10)


if __name__ == "__main__":
    p = find_prediction_file(FILE_PREFIX)
    evaluate(p, threshold=0.5)