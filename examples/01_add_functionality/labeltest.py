import pickle
import numpy as np
from pathlib import Path

PRED_DIR = Path(r"C:\Users\yh02ymyr\Desktop\myogestic2\MyoGestic\myogestic\data\predictions")
FILE_PREFIX = "VHI_Prediction_20260227_113112993971_bundle"

# MyoGestic / VHI class-to-hand-vector map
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


def decode_hand_vectors(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)

    if x.ndim != 2 or x.shape[0] != 9:
        raise ValueError(f"Expected shape (9,T), got {x.shape}")

    # binarize in case values are float but near 0/1
    xb = (x > 0.5).astype(int)

    y = np.full(xb.shape[1], -1, dtype=int)

    for t in range(xb.shape[1]):
        col = tuple(xb[:, t].tolist())
        y[t] = VECTOR_TO_CLASS.get(col, -1)

    return y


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


def find_prediction_file(prefix: str) -> Path:
    matches = sorted(PRED_DIR.glob(prefix + "*.pkl"))
    if not matches:
        raise FileNotFoundError(f"No .pkl found in {PRED_DIR} starting with '{prefix}'")
    return matches[0]


def evaluate(pkl_path: Path):
    with pkl_path.open("rb") as f:
        d = pickle.load(f)

    gt = d["ground_truth"]       # hand-state vectors, shape (9,T)
    ph = d["predicted_hand"]     # hand-state vectors, shape (9,T)

    y_true = decode_hand_vectors(gt)
    y_pred = decode_hand_vectors(ph)

    valid = (y_true >= 0) & (y_pred >= 0)
    unknown_true = int((y_true < 0).sum())
    unknown_pred = int((y_pred < 0).sum())

    y_true_v = y_true[valid]
    y_pred_v = y_pred[valid]

    acc = float((y_true_v == y_pred_v).mean()) if len(y_true_v) else 0.0
    cm = confusion_matrix(y_true_v, y_pred_v, n_classes=9)
    precision, recall, f1, support = per_class_metrics(cm)

    print("File:", pkl_path)
    print("Samples total:", len(y_true))
    print("Valid decoded samples:", len(y_true_v))
    print("Unknown GT samples:", unknown_true)
    print("Unknown Pred samples:", unknown_pred)
    print(f"Accuracy (decoded hand-state): {acc:.4f}")

    print("\nPer-class (id: name | precision recall f1 support)")
    for i in range(9):
        print(f"{i}: {CLASS_NAMES[i]:<15} | {precision[i]:.3f} {recall[i]:.3f} {f1[i]:.3f} {int(support[i])}")

    print("\nConfusion matrix (rows=true, cols=pred):")
    print(cm)


if __name__ == "__main__":
    p = find_prediction_file(FILE_PREFIX)
    evaluate(p)