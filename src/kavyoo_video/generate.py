"""Generate a short GIF by repeatedly applying the trained frame predictor."""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from .model import FramePredictor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/model.pt"))
    parser.add_argument("--output", type=Path, default=Path("outputs/first_generation.gif"))
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}. Train the model first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = FramePredictor().to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    generator = torch.Generator().manual_seed(args.seed)
    frame = (torch.rand((1, 1, 32, 32), generator=generator) > 0.94).float().to(device)
    rendered = []

    with torch.no_grad():
        for _ in range(args.frames):
            pixels = frame[0, 0].cpu().numpy()
            rendered.append((np.clip(pixels, 0, 1) * 255).astype(np.uint8))
            frame = model(frame)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(args.output, rendered, duration=0.15, loop=0)
    print(f"Generated {len(rendered)} frames at {args.output}")


if __name__ == "__main__":
    main()
