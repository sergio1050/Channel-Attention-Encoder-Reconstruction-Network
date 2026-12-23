import argparse
from pathlib import Path
import torch

from dataset import apply_mixup, get_dataloaders
from losses import DualObjectiveLoss
from models.caer_net import CAERNet


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--out-dir", default="checkpoints")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    train_loader, test_loader, classes = get_dataloaders(args.data_dir, args.batch_size)
    model = CAERNet(num_classes=len(classes)).to(device)
    criterion = DualObjectiveLoss(alpha=args.alpha)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            x, y_a, y_b, lam = apply_mixup(x, y)

            optimizer.zero_grad()
            logits, pooled, recon = model(x)
            loss, _, _ = criterion(logits, y_a, pooled, recon, lam, y_b)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x.size(0)

        scheduler.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                logits, _, _ = model(x)
                preds = logits.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)

        acc = correct / max(total, 1)
        print(f"Epoch {epoch:02d} | train_loss={running_loss / len(train_loader.dataset):.4f} | val_acc={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            torch.save({"model": model.state_dict(), "classes": classes}, Path(args.out_dir) / "caer_net_best.pt")


if __name__ == "__main__":
    main()
