"""Offline Middlebury 2003/2005 replay. Only aggregate measurements are exported."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image

from parallaxquilt import match

HOST = "https://vision.middlebury.edu/stereo/data/"
BUNDLES = (
    (
        "scenes2003/newdata/cones/cones-png-2.zip",
        "d6643ac19554ba790d05c3a12454a3502e2df80d4fbe75c3fa6e483ea34f133a",
    ),
    (
        "scenes2003/newdata/teddy/teddy-png-2.zip",
        "d78ba5fcbaff0a22ba9066c546c13ad69746922152c22d076d931b8363888dc4",
    ),
    (
        "scenes2005/ThirdSize/zip-2views/ALL-2views.zip",
        "25451bdfe9118fbdc6edffb288663ccfbc0d0b8619f6db156fa935de4efa11ad",
    ),
)


HOLDOUT = (
    (
        "scenes2006/ThirdSize/zip-2views/ALL-2views.zip",
        "d09a8f6a63cd85a0baf7df48353087f447d3b1a4b40824d95cbd043ac555e665",
    ),
)


def datasets(cache, *, holdout=False):
    cache.mkdir(parents=True, exist_ok=True)
    for suffix, sha in HOLDOUT if holdout else BUNDLES:
        path = cache / (("2006-" if holdout else "") + suffix.split("/")[-1])
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(HOST + suffix, timeout=90) as raw:
                data = raw.read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"Checksum mismatch for {path}")
        if not path.exists():
            path.write_bytes(data)
        old = "scenes2003/" in suffix
        a, b, scale, maximum, prefix = (2, 6, 4, 64, "im") if old else (1, 5, 3, 80, "view")
        with ZipFile(io.BytesIO(data)) as z:
            for entry in sorted(z.namelist()):
                if not entry.endswith(f"/disp{a}.png"):
                    continue
                scene = entry.split("/")[0]

                def read(name, scene=scene):
                    with z.open(f"{scene}/{name}.png") as f, Image.open(f) as image:
                        return np.array(image)

                left, right = read(prefix + str(a)), read(prefix + str(b))
                gt, gt_right = read(f"disp{a}") / scale, read(f"disp{b}") / scale
                yield scene, left, right, gt, gt_right, maximum


def masks(gt, gt_right):
    """Audit hard pixels, including out-of-view, using only the two labels."""
    y, x = np.indices(gt.shape)
    xr = np.rint(x - gt).astype(int)
    valid = gt > 0
    mapped = gt_right[y, np.maximum(xr, 0)]
    outside = valid & (xr < 0)
    inconsistent = valid & (xr >= 0) & (mapped > 0) & (np.abs(mapped - gt) > 1)
    visible = valid & (xr >= 0) & (mapped > 0) & (np.abs(mapped - gt) <= 1)
    return {"all": valid, "outside": outside, "inconsistent": inconsistent, "visible": visible}


def measure(pred, gt, regions):
    error = np.abs(pred - gt)
    return {
        "mae": float(error[regions["all"]].mean()),
        **{
            f"bad1_{key}": float(np.mean(error[mask] > 1)) if np.any(mask) else None
            for key, mask in regions.items()
        },
    }


def benchmark(cache, model=None, *, holdout=True):
    results = {}
    for name, left, right, gt, gt_r, maximum in datasets(cache, holdout=holdout):
        # Inference never sees the ground truth, validity or occlusion masks.
        prediction = match(left, right, maximum, model)
        regions = masks(gt, gt_r)
        regions["seed"] = regions["all"] & prediction.anchors
        regions["rejected"] = regions["all"] & ~prediction.anchors
        report = {}
        for label in ("sad", "raw", "row_fill", "vote", "disparity"):
            report[label] = measure(getattr(prediction, label), gt, regions)
        report["pixels"] = {k: int(v.sum()) for k, v in regions.items()}
        report["pixels"]["repaired"] = int((prediction.repaired & regions["all"]).sum())
        results[name] = report
        print(
            name,
            *(
                f"{report[m]['bad1_all']:.2%}"
                for m in ("sad", "raw", "row_fill", "vote", "disparity")
            ),
            flush=True,
        )
    mean = {
        method: {
            key: float(
                np.mean([s[method][key] for s in results.values() if s[method][key] is not None])
            )
            for key in next(iter(results.values()))[method]
        }
        for method in ("sad", "raw", "row_fill", "vote", "disparity")
    }
    return {"scenes": results, "macro": mean}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=Path(".data"))
    cli.add_argument("--output", type=Path, default=Path("rerun.json"))
    cli.add_argument("--development", action="store_true")
    cli.add_argument("--model", type=Path)
    args = cli.parse_args()
    model = json.loads(args.model.read_text(encoding="utf-8")) if args.model else None
    result = benchmark(args.cache, model, holdout=not args.development)
    print(json.dumps(result["macro"], indent=2))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
