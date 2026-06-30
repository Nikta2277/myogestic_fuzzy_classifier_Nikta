from __future__ import annotations

"""
multiParallelOptuna.py  (2-phase: search -> final retrain -> export bundle)

Guarantees:
- num_classes is FIXED to 9.
- NO hardcoded feature list (feature order comes from dataset .pkl).
- Feature order ALWAYS taken from dataset .pkl (feature_key_order or selected_features).
- All trials of ONE run go into ONE checkpoint folder: out_dir/checkpoints/<run_stamp>/...
- Best checkpoint is selected ONLY from THIS run.
- Optionally retrains the best params from the search phase for final_epochs and exports the bundle from that final checkpoint.
- Exported bundle contains dataset_information directly from the dataset .pkl you passed in.
"""

import argparse
import json
import os
import pickle
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import optuna
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from myogestic.models.core.zarr_feature_dataset import DatasetInfo, ZarrFeatureDataset

# -------------------------
# Constants
# -------------------------
NUM_CLASSES_FIXED = 9
REGISTRY_NAME = "Fuzzy Base Classifier"


# -------------------------
# Reproducibility
# -------------------------
def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # deterministic=True is slower but reproducible.
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = not bool(deterministic)


# -------------------------
# Base fuzzy model
# -------------------------
class MembershipCollector(nn.Module):
    """
    Per-view MLP -> nonnegative memberships -> L^3 normalize -> convert to prob-like vector.
    Input : (B, D_view)
    Output: (B, C) sums to 1
    """

    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.eps = 1e-12

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = F.softplus(self.net(x))  # (B,C) >=0
        norm = torch.pow(torch.sum(torch.pow(m, 3), dim=1, keepdim=True) + self.eps, 1.0 / 3.0)
        m = m / norm
        p = m / (m.sum(dim=1, keepdim=True) + self.eps)
        return p


class MultiViewFuzzyNet(nn.Module):
    """
    x_views: (B, V, D_view) -> fused probs (B, C)
    """

    def __init__(
        self,
        num_views: int,
        in_dim_per_view: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.num_views = num_views
        self.num_classes = num_classes
        self.eps = 1e-12

        self.collectors = nn.ModuleList(
            [MembershipCollector(in_dim_per_view, hidden_dim, num_classes, dropout) for _ in range(num_views)]
        )

        # map uncertainty -> view weights
        self.view_weight_mlp = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    @staticmethod
    def entropy(p: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
        return -(p * torch.log(p + eps)).sum(dim=1, keepdim=True)

    def forward(self, x_views: torch.Tensor) -> torch.Tensor:
        B, V, D = x_views.shape
        assert V == self.num_views, f"Expected {self.num_views} views, got {V}"

        probs = []
        entrs = []
        for v in range(V):
            p_v = self.collectors[v](x_views[:, v, :])  # (B,C)
            probs.append(p_v)
            entrs.append(self.entropy(p_v, self.eps))  # (B,1)

        probs = torch.stack(probs, dim=1)  # (B,V,C)
        entrs = torch.stack(entrs, dim=1)  # (B,V,1)

        scores = self.view_weight_mlp(-entrs)  # (B,V,1)
        w = torch.softmax(scores.squeeze(-1), dim=1)  # (B,V)
        fused = torch.sum(probs * w.unsqueeze(-1), dim=1)  # (B,C)
        fused = fused / (fused.sum(dim=1, keepdim=True) + self.eps)
        return fused


# -------------------------
# FixedTrial (retrain best params after search)
# -------------------------
class FixedTrial:
    """
    Minimal Optuna Trial-like shim that returns fixed hyperparameters.
    Used to reuse train_one_trial() for final training.
    """

    def __init__(self, params: Dict[str, Any], number: int = 999) -> None:
        self.params = dict(params)
        self.number = int(number)

    def suggest_int(self, name: str, low: int, high: int, step: int = 1) -> int:
        return int(self.params[name])

    def suggest_float(self, name: str, low: float, high: float, log: bool = False) -> float:
        return float(self.params[name])

    def suggest_categorical(self, name: str, choices: list) -> Any:
        return self.params[name]

    def report(self, value: float, step: int) -> None:
        return

    def should_prune(self) -> bool:
        return False


# -------------------------
# Helpers / checks
# -------------------------
def _get_feature_order_from_dataset_pkl_dict(info_raw: Dict[str, Any]) -> list[str]:
    order = info_raw.get("feature_key_order") or info_raw.get("selected_features")
    if not order or not isinstance(order, (list, tuple)) or len(order) == 0:
        raise RuntimeError(
            "dataset_information .pkl is missing feature_key_order/selected_features or it's empty."
        )
    return list(order)


def _sanity_check_dimensions(
    info_obj: DatasetInfo, in_dim_per_view: int, num_classes: int, num_views: int
) -> None:
    if not getattr(info_obj, "feature_key_order", None):
        raise RuntimeError("DatasetInfo.feature_key_order is empty. Cannot compute in_dim_per_view.")
    F_feat = len(info_obj.feature_key_order)
    channels_per_view = info_obj.num_channels // num_views
    expected_in_dim = channels_per_view * F_feat
    if expected_in_dim != in_dim_per_view:
        raise RuntimeError(
            f"in_dim_per_view mismatch: expected {channels_per_view}*F={expected_in_dim} "
            f"(num_channels={info_obj.num_channels}, num_views={num_views}, F={F_feat}), "
            f"got {in_dim_per_view}."
        )
    if num_classes != NUM_CLASSES_FIXED:
        raise RuntimeError(f"num_classes must be fixed to {NUM_CLASSES_FIXED}, got {num_classes}.")


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    weight: Optional[torch.Tensor] = None,
) -> Tuple[float, float]:
    model.eval()
    total = 0
    correct = 0
    total_loss = 0.0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        p = model(x)
        loss = F.nll_loss(torch.log(p + 1e-12), y, weight=weight)

        total_loss += float(loss.item()) * x.size(0)
        pred = torch.argmax(p, dim=1)
        correct += int((pred == y).sum().item())
        total += x.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


def _make_loader(
    ds,
    *,
    batch_size: int,
    shuffle: bool,
    device: torch.device,
    num_workers: int,
) -> DataLoader:
    # Windows: prefetch_factor only valid if num_workers > 0
    loader_kwargs: Dict[str, Any] = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        drop_last=False,
    )
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 4
    return DataLoader(ds, **loader_kwargs)


def train_one_trial(
    trial: Any,  # optuna.Trial or FixedTrial
    *,
    zarr_path: Path,
    pkl_path: Path,
    ckpt_dir: Path,
    device: torch.device,
    seed: int,
    max_epochs: int,
    patience: int,
    trial_tag_override: Optional[str] = None,
    num_workers: int = 0,
    deterministic: bool = True,
) -> float:
    set_seed(seed + trial.number, deterministic=deterministic)  # unique seed per trial

    info = DatasetInfo.from_pkl(pkl_path)

    train_ds = ZarrFeatureDataset(zarr_path, info, split="training", return_views=True)
    val_ds = ZarrFeatureDataset(zarr_path, info, split="validation", return_views=True)

    num_views = train_ds[0][0].shape[0]  # (V, D_view) -> V; avoids hardcoding 4

    # Hyperparameters
    hidden_dim = trial.suggest_int("hidden_dim", 32, 256, step=32)
    dropout = trial.suggest_float("dropout", 0.0, 0.4)
    lr = trial.suggest_float("lr", 1e-4, 3e-3, log=True)
    wd = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [64, 128, 256, 512])

    F_feat = len(info.feature_key_order)  # derived from dataset .pkl
    in_dim_per_view = (info.num_channels // num_views) * F_feat
    num_classes = NUM_CLASSES_FIXED

    _sanity_check_dimensions(info, in_dim_per_view, num_classes, num_views)

    # Inverse-frequency class weights so minority classes are not drowned out.
    all_labels = torch.tensor(np.asarray(train_ds.y_arr[:]).reshape(-1).astype(int), dtype=torch.long)
    counts = torch.bincount(all_labels, minlength=num_classes).float()
    class_weights = 1.0 / (counts + 1e-6)
    class_weights = (class_weights / class_weights.sum()) * num_classes
    class_weights = class_weights.to(device)

    model = MultiViewFuzzyNet(
        num_views=num_views,
        in_dim_per_view=in_dim_per_view,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        dropout=dropout,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr * 0.01)

    train_loader = _make_loader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        device=device,
        num_workers=num_workers,
    )
    val_loader = _make_loader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        device=device,
        num_workers=num_workers,
    )

    trial_tag = trial_tag_override or f"trial{int(getattr(trial, 'number', 0)):03d}"

    best_val_acc = -1.0
    best_path: Optional[Path] = None
    bad_epochs = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            p = model(x)
            loss = F.nll_loss(torch.log(p + 1e-12), y, weight=class_weights)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        val_loss, val_acc = evaluate(model, val_loader, device, weight=class_weights)
        scheduler.step()

        # Optuna pruning (no-op for FixedTrial)
        if hasattr(trial, "report"):
            trial.report(val_acc, step=epoch)
        if hasattr(trial, "should_prune") and trial.should_prune():
            raise optuna.TrialPruned()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            bad_epochs = 0
            best_path = ckpt_dir / f"{trial_tag}_best.pt"
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "val_acc": float(best_val_acc),
                    "val_loss": float(val_loss),
                    "epoch": int(epoch),
                    "hparams": {
                        "hidden_dim": int(hidden_dim),
                        "dropout": float(dropout),
                        "lr": float(lr),
                        "weight_decay": float(wd),
                        "batch_size": int(batch_size),
                        "in_dim_per_view": int(in_dim_per_view),
                        "num_views": int(num_views),
                        "num_classes": int(NUM_CLASSES_FIXED),
                        "feature_key_order": list(info.feature_key_order),
                        "selected_features": list(getattr(info, "selected_features", info.feature_key_order)),
                        "bad_channels": list(getattr(info, "bad_channels", [])),
                    },
                },
                best_path,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    summary = {
        "trial": int(getattr(trial, "number", -1)),
        "trial_tag": trial_tag,
        "best_val_acc": float(best_val_acc),
        "best_ckpt": str(best_path) if best_path else None,
        "params": getattr(trial, "params", None),
        "stopped_epoch": int(epoch),
    }
    (ckpt_dir / f"{trial_tag}_summary.json").write_text(json.dumps(summary, indent=2))

    return float(best_val_acc)


def export_bundle(best_ckpt_path: Path, pkl_path: Path, bundle_out: Path) -> None:
    with open(pkl_path, "rb") as f:
        info_raw = pickle.load(f)
    order = _get_feature_order_from_dataset_pkl_dict(info_raw)

    ckpt = torch.load(best_ckpt_path, map_location="cpu")

    # Ensure checkpoint dimensionality matches dataset feature order
    expected_in_dim_per_view = 8 * len(order)
    ckpt_in_dim = int(ckpt["hparams"]["in_dim_per_view"])
    if ckpt_in_dim != expected_in_dim_per_view:
        raise RuntimeError(
            f"Checkpoint in_dim_per_view={ckpt_in_dim} does not match dataset (8*len(feature_order)={expected_in_dim_per_view})."
        )

    bundle = {
        "model_name": REGISTRY_NAME,
        "model_type": REGISTRY_NAME,
        "state_dict": ckpt["state_dict"],
        "model_config": {
            "num_views": int(ckpt["hparams"]["num_views"]),
            "num_classes": int(NUM_CLASSES_FIXED),
            "in_dim_per_view": int(ckpt["hparams"]["in_dim_per_view"]),
            "hidden_dim": int(ckpt["hparams"]["hidden_dim"]),
            "dropout": float(ckpt["hparams"]["dropout"]),
        },
        # GUI will use THIS dataset_information for mean/std/bad_channels/feature_key_order
        "dataset_information": info_raw,
        "metrics": {
            "val_acc": ckpt.get("val_acc", None),
            "val_loss": ckpt.get("val_loss", None),
        },
    }

    bundle_out.parent.mkdir(parents=True, exist_ok=True)
    with open(bundle_out, "wb") as f:
        pickle.dump(bundle, f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zarr", type=str, required=True, help="Path to dataset .zarr folder (or .zarr.zip)")
    ap.add_argument("--info_pkl", type=str, required=True, help="Path to dataset_information .pkl")
    ap.add_argument("--out_dir", type=str, default="myogestic/data/models/fuzzy_base", help="Where to save outputs")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=30, help="Max epochs for search phase trials")
    ap.add_argument("--seed", type=int, default=42)

    # NEW: early stopping + final retrain
    ap.add_argument("--patience", type=int, default=8, help="Early-stopping patience during search phase.")
    ap.add_argument("--final_epochs", type=int, default=0, help="If >0: retrain best params for this many epochs.")
    ap.add_argument("--final_patience", type=int, default=12, help="Early-stopping patience for final retrain.")

    # NEW: loader / reproducibility controls
    ap.add_argument(
        "--num_workers",
        type=int,
        default=-1,
        help="DataLoader workers. -1 = auto (min(8, cpu_count-1)). 0 = single-process loader.",
    )
    ap.add_argument(
        "--deterministic",
        action="store_true",
        help="Enable deterministic cuDNN (slower, more reproducible). If not set, uses benchmark=True for speed.",
    )

    args = ap.parse_args()

    zarr_path = Path(args.zarr)
    pkl_path = Path(args.info_pkl)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Read and print dataset feature order (for transparency)
    with open(pkl_path, "rb") as f:
        info_raw = pickle.load(f)
    feature_order = _get_feature_order_from_dataset_pkl_dict(info_raw)
    print(f"Dataset feature order (from .pkl): {feature_order}")
    print(f"Fixed num_classes: {NUM_CLASSES_FIXED}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if args.num_workers == -1:
        num_workers = max(0, min(8, (os.cpu_count() or 4) - 1))
    else:
        num_workers = max(0, int(args.num_workers))
    print(f"DataLoader num_workers: {num_workers}")

    # ONE run folder for all trials in this execution
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ckpt_dir = out_dir / "checkpoints" / run_stamp
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run checkpoint dir: {ckpt_dir}")

    # Search objective
    def objective(trial: optuna.Trial) -> float:
        return train_one_trial(
            trial,
            zarr_path=zarr_path,
            pkl_path=pkl_path,
            ckpt_dir=ckpt_dir,
            device=device,
            seed=args.seed,
            max_epochs=args.epochs,
            patience=args.patience,
            num_workers=num_workers,
            deterministic=args.deterministic,
        )

    # Optuna study
    study = optuna.create_study(direction="maximize", pruner=optuna.pruners.MedianPruner(n_warmup_steps=5))
    study.optimize(objective, n_trials=args.trials)

    print("Best trial:")
    print(study.best_trial.number, study.best_trial.value, study.best_trial.params)

    # Save best params from search phase
    best_params_path = ckpt_dir / "best_params.json"
    best_params_path.write_text(json.dumps(study.best_trial.params, indent=2))
    print(f"Saved best params: {best_params_path}")

    # Optional final retrain using best params
    final_ckpt: Optional[Path] = None
    if args.final_epochs and args.final_epochs > 0:
        print(f"Final retrain: epochs={args.final_epochs}, patience={args.final_patience}")
        fixed = FixedTrial(study.best_trial.params, number=999)
        _ = train_one_trial(
            fixed,
            zarr_path=zarr_path,
            pkl_path=pkl_path,
            ckpt_dir=ckpt_dir,
            device=device,
            seed=args.seed,
            max_epochs=args.final_epochs,
            patience=args.final_patience,
            trial_tag_override="final",
            num_workers=num_workers,
            deterministic=args.deterministic,
        )
        final_ckpt = ckpt_dir / "final_best.pt"
        if not final_ckpt.exists():
            raise RuntimeError("Final retrain was requested but final_best.pt was not created.")
        ck = torch.load(final_ckpt, map_location="cpu")
        print(f"Final checkpoint: {final_ckpt}  (val_acc={float(ck.get('val_acc', -1.0)):.4f})")

    # Select checkpoint to export: prefer final if present, else best search trial
    best_trial_num = study.best_trial.number
    best_search_ckpt = ckpt_dir / f"trial{best_trial_num:03d}_best.pt"
    best_ckpt = final_ckpt if (final_ckpt and final_ckpt.exists()) else best_search_ckpt

    if not best_ckpt.exists():
        # fallback: search ONLY within this run folder
        candidates = sorted(ckpt_dir.glob("trial*_best.pt"))
        if not candidates:
            raise RuntimeError(f"No checkpoints found in run folder: {ckpt_dir}")
        best_ckpt = candidates[0]

    # Export bundle
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    bundle_out = out_dir / f"VHI_{stamp}_fuzzy_base_bundle.pkl"
    export_bundle(best_ckpt, pkl_path, bundle_out)

    with open(bundle_out, "rb") as f:
        bundle = pickle.load(f)
    print("Bundle feature order:", bundle["dataset_information"].get("feature_key_order"))

    ck = torch.load(best_ckpt, map_location="cpu")
    print(f"Exported-from checkpoint: {best_ckpt}  (val_acc={float(ck.get('val_acc', -1.0)):.4f})")
    print(f"Exported bundle         : {bundle_out}")


if __name__ == "__main__":
    main()
