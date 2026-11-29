"""Train KAVYOO's baseline next-frame prediction model."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .model import FramePredictor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/train"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/model.pt"))
    args = parser.parse_args()

    dataset_file = args.data / "moving_shapes.npz"
    if not dataset_file.exists():
        raise SystemExit(f"Dataset not found: {dataset_file}. Run the data generator first.")
    if args.epochs < 1:
        raise SystemExit("--epochs must be at least 1.")

    clips = np.load(dataset_file)["clips"]
    # Every adjacent pair is a supervised example: current frame -> next frame.
    x = torch.from_numpy(clips[:, :-1]).reshape(-1, *clips.shape[2:])
    y = torch.from_numpy(clips[:, 1:]).reshape(-1, *clips.shape[2:])
    loader = DataLoader(TensorDataset(x, y), batch_size=args.batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FramePredictor().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loss_fn = nn.MSELoss()

    print(f"Training on {device}; examples={len(x)}; parameters={sum(p.numel() for p in model.parameters()):,}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for frames, targets in loader:
            frames, targets = frames.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(frames)
            loss = loss_fn(predictions, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(frames)

        print(f"epoch {epoch:03d}/{args.epochs} - mse={total_loss / len(x):.6f}")

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state": model.cpu().state_dict(), "architecture": "FramePredictor",
         "image_channels": 1, "training_examples": len(x)},
        args.checkpoint,
    )
    print(f"Saved trained weights to {args.checkpoint}")


if __name__ == "__main__":
    main()
