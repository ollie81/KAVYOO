"""Generate tiny synthetic clips for KAVYOO's first training experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def make_clip(seed: int, frames: int = 12, size: int = 32) -> np.ndarray:
    """Return a [frames, 1, height, width] float32 clip in the range [0, 1]."""
    rng = np.random.default_rng(seed)
    x = int(rng.integers(5, size - 5))
    y = int(rng.integers(5, size - 5))
    vx = int(rng.choice([-2, -1, 1, 2]))
    vy = int(rng.choice([-2, -1, 1, 2]))
    radius = int(rng.integers(2, 5))
    result = []

    for _ in range(frames):
        x += vx
        y += vy
        if x - radius < 0 or x + radius >= size:
            vx *= -1
            x += 2 * vx
        if y - radius < 0 or y + radius >= size:
            vy *= -1
            y += 2 * vy

        image = Image.new("L", (size, size), 0)
        draw = ImageDraw.Draw(image)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)
        result.append(np.asarray(image, dtype=np.float32)[None, :, :] / 255.0)

    return np.stack(result)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/train"))
    parser.add_argument("--clips", type=int, default=120)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--size", type=int, default=32)
    args = parser.parse_args()

    if args.clips < 1 or args.frames < 2 or args.size < 16:
        raise SystemExit("Use clips >= 1, frames >= 2, and size >= 16.")

    args.output.mkdir(parents=True, exist_ok=True)
    clips = np.stack(
        [make_clip(seed=i, frames=args.frames, size=args.size) for i in range(args.clips)]
    )
    destination = args.output / "moving_shapes.npz"
    np.savez_compressed(destination, clips=clips)
    print(f"Saved {len(clips)} clips to {destination} (shape={clips.shape}).")


if __name__ == "__main__":
    main()
