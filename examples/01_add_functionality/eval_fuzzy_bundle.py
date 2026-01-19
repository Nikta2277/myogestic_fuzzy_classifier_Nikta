from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from myogestic.models.core.zarr_feature_dataset import DatasetInfo, ZarrFeatureDataset

# ---- import your architecture (adjust this import to where you saved MultiViewFuzzyNet) ----
# If you placed it in: myogestic/models/definitions/fuzzy_base_arch.py
from myogestic.models.definitions.fuzzy_base_model import MultiViewFuzzyNet


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total = 0
    correct = 0
    total_loss = 0.0

    for x, y in loader:
        x = x.to(device)  # (B,4,Dv)
        y = y.to(device)  # (B,)
        p = model(x)      # (B,C)

        loss = F.nll_loss(torch.log(p + 1e-12), y)
        total_loss += float(loss.item()) * x.size(0)

        pred = torch.argmax(p, dim=1)
        correct += int((pred == y).sum().item())
        total += x.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=str, required=True)
    ap.add_argument("--zarr", type=str, required=True)
    ap.add_argument("--info_pkl", type=str, required=True)
    ap.add_argument("--split", type=str, default="validation", choices=["training", "validation", "testing"])
    ap.add_argument("--batch_size", type=int, default=512)
    args = ap.parse_args()

    bundle_path = Path(args.bundle)
    zarr_path = Path(args.zarr)
    info_pkl = Path(args.info_pkl)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # load bundle
    with open(bundle_path, "rb") as f:
        b = pickle.load(f)

    cfg = b["model_config"]
    model = MultiViewFuzzyNet(
        num_views=cfg["num_views"],
        in_dim_per_view=cfg["in_dim_per_view"],
        hidden_dim=cfg["hidden_dim"],
        num_classes=cfg["num_classes"],
        dropout=cfg["dropout"],
    ).to(device)

    model.load_state_dict(b["state_dict"])
    model.eval()

    # dataset
    info = DatasetInfo.from_pkl(info_pkl)
    ds = ZarrFeatureDataset(zarr_path, info, split=args.split, return_views=True)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # quick sanity check
    x0, y0 = ds[0]
    print("Sample shape:", np.array(x0).shape, "Label:", int(y0))

    loss, acc = evaluate(model, dl, device)
    print(f"{args.split}: loss={loss:.6f}, acc={acc:.6f}")
    print("Bundle:", bundle_path.resolve())
    print("Zarr  :", zarr_path.resolve())
    print("Info  :", info_pkl.resolve())


if __name__ == "__main__":
    main()
