"""Fit a shared ray scorer on Middlebury 2003 + 2005, without a 2006 data path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from parallaxquilt import FEATURES, prepare


def cases(cache):
    """Keep only rejections for which the five-way choice can change bad-1."""
    from evaluate import datasets

    parts = []
    for name, left, right, gt, _, maximum in datasets(cache, holdout=False):
        _, seeds, _, candidates = prepare(left, right, maximum)
        disparity, valid, features, _, _ = candidates
        target = gt[~seeds]
        acceptable = (np.abs(disparity - target[:, None]) <= 1) & valid
        keep = (target > 0) & acceptable.any(axis=1) & (valid & ~acceptable).any(axis=1)
        parts.append((features[keep], valid[keep], acceptable[keep]))
        print(name, int(keep.sum()), "informative decisions", flush=True)
    return tuple(np.concatenate(part) for part in zip(*parts, strict=True))


def fit(x, valid, good, epochs=20):
    import torch
    from torch import nn

    torch.manual_seed(28)
    torch.set_num_threads(2)
    features, mask, targets = map(torch.from_numpy, (x, valid, good))
    net = nn.Sequential(nn.Linear(len(FEATURES), 16), nn.Tanh(), nn.Linear(16, 1, bias=False))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.012, weight_decay=0.001)
    for epoch in range(epochs):
        total = 0.0
        for indices in torch.randperm(len(x)).split(2048):
            score = net(features[indices]).squeeze(-1)
            # Sum probabilities across ALL correct rays. Picking one arbitrary
            # label would teach spurious preferences between equal disparities.
            log_denom = torch.logsumexp(score.masked_fill(~mask[indices], -torch.inf), dim=1)
            log_hits = torch.logsumexp(score.masked_fill(~targets[indices], -torch.inf), dim=1)
            loss = (log_denom - log_hits).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(indices)
        print(f"epoch {epoch + 1:02}  conditional NLL {total / len(x):.5f}", flush=True)

    def numbers(tensor):
        return tensor.detach().numpy().astype(float).round(7).tolist()

    return {
        "features": list(FEATURES),
        "training_pixels": len(x),
        "w": numbers(net[0].weight.T),
        "b": numbers(net[0].bias),
        "v": numbers(net[2].weight[0]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".data"))
    parser.add_argument("--output", type=Path, default=Path("refit.json"))
    args = parser.parse_args()
    weights = fit(*cases(args.cache))
    args.output.write_text(json.dumps(weights, indent=2) + "\n", encoding="utf-8")
