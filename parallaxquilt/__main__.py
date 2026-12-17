"""Command-line demo and disparity map writer."""

import argparse
from pathlib import Path

import numpy as np

from . import match, scene


def save_outputs(folder, result, maximum):
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "disparity.npy", result.disparity)
    np.save(folder / "source.npy", result.source)
    # Blue = seed, amber = repaired, black = retained raw match.
    status = np.zeros(result.anchors.shape + (3,), dtype=np.uint8)
    status[result.anchors] = (31, 127, 163)
    status[result.repaired] = (248, 171, 51)
    Image.fromarray(status).save(folder / "provenance.png")
    for label in ("sad", "raw", "disparity"):
        a = getattr(result, label)
        Image.fromarray(np.rint(255 * a / maximum).astype(np.uint8)).save(folder / (label + ".png"))


def main():
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path)
    parser.add_argument("--right", type=Path)
    parser.add_argument("--max-disp", type=int, default=32)
    parser.add_argument("--out", type=Path, default=Path("run"))
    args = parser.parse_args()
    if bool(args.left) != bool(args.right):
        parser.error("Provide both views, or neither to render a demo")
    if args.left:
        left, right = [np.asarray(Image.open(p).convert("RGB")) for p in (args.left, args.right)]
    else:
        left, right, truth = scene()
    result = match(left, right, args.max_disp)
    save_outputs(args.out, result, args.max_disp)
    print(f"Anchors {result.anchors.mean():.2%} | repairs {result.repaired.mean():.2%}")
    if not args.left:
        print(f"Synthetic bad-1: {np.mean(abs(result.disparity - truth) > 1):.2%}")
        for name, rgb in (("left", left), ("right", right)):
            Image.fromarray(rgb).save(args.out / f"{name}.png")


if __name__ == "__main__":
    main()
