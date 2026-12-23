import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from torchvision import transforms

from dataset import get_dataloaders
from models.caer_net import CAERNet


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate CAER-Net with TTA")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--checkpoint", required=True, help="Path to caer_net_best.pt")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--latent-dim", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--no-tta", action="store_true", help="Disable Test-Time Augmentation")
    p.add_argument("--out-dir", default="eval_outputs")
    return p.parse_args()


def build_tta_views(x: torch.Tensor):
    """Return a list of TTA views matching the paper's flip & +/-10 deg rotation setup."""
    views = [
        x,
        torch.flip(x, dims=[3]),
    ]
    for angle in (-10.0, 10.0):
        rot = transforms.functional.rotate(x, angle=angle)
        views.append(rot)
        views.append(torch.flip(rot, dims=[3]))
    return views


def predict_with_tta(model: torch.nn.Module, x: torch.Tensor, use_tta: bool) -> torch.Tensor:
    views = [x] if not use_tta else build_tta_views(x)
    probs_sum = None
    for view in views:
        logits, _, _ = model(view)
        probs = F.softmax(logits, dim=1)
        probs_sum = probs if probs_sum is None else probs_sum + probs
    return probs_sum / len(views)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location=device)
    classes = ckpt.get("classes")

    _, test_loader, loader_classes = get_dataloaders(args.data_dir, batch_size=args.batch_size)
    if not classes:
        classes = loader_classes

    model = CAERNet(
        num_classes=len(classes),
        latent_dim=args.latent_dim,
        dropout=args.dropout,
        pretrained=False,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    all_probs, all_targets = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            probs = predict_with_tta(model, x, use_tta=not args.no_tta)
            all_probs.append(probs.cpu().numpy())
            all_targets.append(y.numpy())

    probs = np.concatenate(all_probs, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    preds = probs.argmax(axis=1)

    acc = accuracy_score(targets, preds)
    cm = confusion_matrix(targets, preds)
    report = classification_report(targets, preds, target_names=classes, output_dict=True, zero_division=0)

    roc_auc_per_class = {}
    for idx, cls_name in enumerate(classes):
        y_bin = (targets == idx).astype(int)
        try:
            roc_auc_per_class[cls_name] = float(roc_auc_score(y_bin, probs[:, idx]))
        except ValueError:
            roc_auc_per_class[cls_name] = None

    try:
        macro_roc_auc = float(roc_auc_score(targets, probs, multi_class="ovr", average="macro"))
    except ValueError:
        macro_roc_auc = None

    metrics = {
        "tta_enabled": not args.no_tta,
        "accuracy": float(acc),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "macro_roc_auc_ovr": macro_roc_auc,
        "roc_auc_per_class": roc_auc_per_class,
        "confusion_matrix": cm.tolist(),
        "classes": classes,
    }

    print(f"Accuracy: {acc:.4f} | Macro F1: {metrics['macro_f1']:.4f} | Weighted F1: {metrics['weighted_f1']:.4f}")
    print("Per-class ROC-AUC:", json.dumps(roc_auc_per_class, indent=2))
    print("Confusion Matrix:\n", cm)

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    np.save(out_dir / "test_probs.npy", probs)
    np.save(out_dir / "test_targets.npy", targets)


if __name__ == "__main__":
    main()
