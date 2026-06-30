import pickle
import numpy as np
from pathlib import Path
from collections import Counter

PRED_DIR = Path(r"C:\Users\yh02ymyr\Desktop\myogestic2\MyoGestic\myogestic\data\predictions")
FILE_PREFIX = "VHI_Prediction_20260227_165224677710_bundle"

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

# fixed single-finger vectors
FIXED_MAP = {
    0: (0, 0, 0, 0, 0, 0, 0, 0, 0),  # Rest
    1: (0, 0, 1, 0, 0, 0, 0, 0, 0),  # Index
    2: (1, 0, 0, 0, 0, 0, 0, 0, 0),  # Thumb
    3: (0, 0, 0, 1, 0, 0, 0, 0, 0),  # Middle
    4: (0, 0, 0, 0, 1, 0, 0, 0, 0),  # Ring
    5: (0, 0, 0, 0, 0, 1, 0, 0, 0),  # Pinky
}


def find_prediction_file(prefix: str) -> Path:
    matches = sorted(PRED_DIR.glob(prefix + "*.pkl"))
    if not matches:
        raise FileNotFoundError(f"No .pkl found in {PRED_DIR} starting with '{prefix}'")
    return matches[0]


def binarize_cols(x, threshold=0.5):
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[0] != 9:
        raise ValueError(f"Expected shape (9,T), got {x.shape}")
    xb = (x > threshold).astype(int)
    return [tuple(xb[:, i].tolist()) for i in range(xb.shape[1])]


def count_first6_ones(vec):
    return sum(vec[:6])


def propose_grouped_mapping_from_gt(gt_counter: Counter):
    candidates = []
    for vec, cnt in gt_counter.items():
        n_on = count_first6_ones(vec)
        if vec not in FIXED_MAP.values() and n_on >= 2:
            candidates.append((vec, cnt, n_on))

    candidates.sort(key=lambda x: x[1], reverse=True)

    grasp_vec = None
    pinch2_vec = None
    pinch3_vec = None

    for vec, cnt, n_on in candidates:
        if n_on >= 4:
            grasp_vec = vec
            break

    for vec, cnt, n_on in candidates:
        if n_on == 2 and vec[2] == 1:
            pinch2_vec = vec
            break

    for vec, cnt, n_on in candidates:
        if n_on == 3 and vec[2] == 1:
            pinch3_vec = vec
            break

    return grasp_vec, pinch2_vec, pinch3_vec, candidates


def build_map_from_gt(gt_counter: Counter):
    grasp_vec, pinch2_vec, pinch3_vec, candidates = propose_grouped_mapping_from_gt(gt_counter)

    vector_to_class = {}
    class_to_vectors = {k: [v] for k, v in FIXED_MAP.items()}

    for cls, vec in FIXED_MAP.items():
        vector_to_class[vec] = cls

    class_to_vectors[6] = [grasp_vec] if grasp_vec is not None else []
    class_to_vectors[7] = [pinch2_vec] if pinch2_vec is not None else []
    class_to_vectors[8] = [pinch3_vec] if pinch3_vec is not None else []

    if grasp_vec is not None:
        vector_to_class[grasp_vec] = 6
    if pinch2_vec is not None:
        vector_to_class[pinch2_vec] = 7
    if pinch3_vec is not None:
        vector_to_class[pinch3_vec] = 8

    return vector_to_class, class_to_vectors, candidates


def decode_cols(cols, vector_to_class):
    y = np.full(len(cols), -1, dtype=int)
    unknown = Counter()
    for i, col in enumerate(cols):
        cls = vector_to_class.get(col, -1)
        y[i] = cls
        if cls == -1:
            unknown[col] += 1
    return y, unknown


def confusion_matrix(y_true, y_pred, n_classes=9):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < n_classes and 0 <= p < n_classes:
            cm[t, p] += 1
    return cm


def per_class_metrics(cm):
    eps = 1e-12
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0).astype(float) - tp
    fn = cm.sum(axis=1).astype(float) - tp
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    support = cm.sum(axis=1)
    return precision, recall, f1, support


def print_mapping(class_to_vectors):
    print("\n=== GT-derived grouped mapping ===")
    for cls in range(9):
        vecs = class_to_vectors.get(cls, [])
        if vecs:
            for vec in vecs:
                print(f"{cls} ({CLASS_NAMES[cls]}): {list(vec)}")
        else:
            print(f"{cls} ({CLASS_NAMES[cls]}): not found in GT")


def print_candidate_vectors(candidates, top_k=20):
    print("\n=== Candidate grouped GT vectors (GT only) ===")
    for vec, cnt, n_on in candidates[:top_k]:
        print(f"{list(vec)} -> count={cnt}, active_first6={n_on}")


def print_unknowns(title, unknown_counter, top_k=10):
    print(f"\n{title}")
    print(f"Total unknown samples: {sum(unknown_counter.values())}")
    if not unknown_counter:
        print("  None")
        return
    for vec, cnt in unknown_counter.most_common(top_k):
        print(f"  {list(vec)} -> {cnt}")


def print_summary_by_true_class(cm):
    print("\n=== Movement-by-movement summary ===")
    for i in range(9):
        row = cm[i]
        support = int(row.sum())

        if support == 0:
            print(f"{i} ({CLASS_NAMES[i]}): not present in decoded GT")
            continue

        correct = int(row[i])
        pct = 100 * correct / support
        print(f"\n{i} ({CLASS_NAMES[i]})")
        print(f"  Support: {support}")
        print(f"  Correct: {correct} / {support} ({pct:.1f}%)")

        wrong = []
        for j, cnt in enumerate(row):
            if i != j and cnt > 0:
                wrong.append((cnt, j))
        wrong.sort(reverse=True)

        for cnt, j in wrong[:3]:
            print(f"  -> {j} ({CLASS_NAMES[j]}): {cnt} ({100*cnt/support:.1f}%)")


def print_best_worst_classes(recall, support):
    present = [(i, recall[i], int(support[i])) for i in range(9) if support[i] > 0]
    present_sorted = sorted(present, key=lambda x: x[1], reverse=True)

    print("\n=== Best recognized movements (by recall) ===")
    for i, r, s in present_sorted[:3]:
        print(f"  {i} ({CLASS_NAMES[i]}): recall={r:.3f}, support={s}")

    print("\n=== Worst recognized movements (by recall) ===")
    for i, r, s in present_sorted[-3:]:
        print(f"  {i} ({CLASS_NAMES[i]}): recall={r:.3f}, support={s}")


def print_biggest_confusions(cm, top_k=10):
    print("\n=== Biggest confusions ===")
    confusions = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                confusions.append((int(cm[i, j]), i, j))
    confusions.sort(reverse=True)

    if not confusions:
        print("  None")
        return

    for cnt, i, j in confusions[:top_k]:
        print(f"  True {i} ({CLASS_NAMES[i]}) -> Pred {j} ({CLASS_NAMES[j]}): {cnt}")


def evaluate(pkl_path: Path, threshold: float = 0.5):
    with pkl_path.open("rb") as f:
        d = pickle.load(f)

    gt_cols = binarize_cols(d["ground_truth"], threshold)
    pred_cols = binarize_cols(d["predicted_hand"], threshold)

    gt_counter = Counter(gt_cols)

    vector_to_class, class_to_vectors, candidates = build_map_from_gt(gt_counter)

    y_true, unknown_gt = decode_cols(gt_cols, vector_to_class)
    y_pred, unknown_pred = decode_cols(pred_cols, vector_to_class)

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
    print(f"Accuracy: {acc:.4f}")

    print_mapping(class_to_vectors)
    print_candidate_vectors(candidates, top_k=20)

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
    print_best_worst_classes(recall, support)
    print_biggest_confusions(cm, top_k=10)

    print_unknowns("=== Most frequent unknown GT vectors ===", unknown_gt, 10)
    print_unknowns("=== Most frequent unknown predicted vectors ===", unknown_pred, 10)


if __name__ == "__main__":
    p = find_prediction_file(FILE_PREFIX)
    evaluate(p, threshold=0.5)