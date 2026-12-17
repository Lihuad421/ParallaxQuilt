"""Streaming rectified stereo with an explicit distinction between seeds and repairs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, median_filter, uniform_filter


def colors(image):
    a = np.asarray(image)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=-1)
    if a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8:
        raise ValueError("Use uint8 grayscale or RGB arrays")
    return a.astype(np.float32)


def census(gray):
    """Pack 24 comparisons around each center into an unsigned word."""
    rows, cols = gray.shape
    pad = np.pad(gray, 2, mode="edge")
    code = np.zeros_like(gray, dtype=np.uint32)
    for y in range(5):
        for x in range(5):
            if (y, x) != (2, 2):
                code <<= 1
                code |= pad[y : y + rows, x : x + cols] < gray
    return code


class Minima:
    """Keep only two order statistics and the winner's immediate neighbours."""

    def __init__(self, shape):
        self.cost = np.full(shape, np.inf, dtype=np.float32)
        self.second = self.cost.copy()
        self.d = np.zeros(shape, dtype=np.int32)
        self.before, self.after, self.previous = [self.cost.copy() for _ in range(3)]

    def update(self, cost, columns, disparity):
        # At d the overlap is narrower than at d-1. No wraparound at borders.
        old = self.cost[:, columns]
        take = cost < old
        self.second[:, columns] = np.minimum(self.second[:, columns], np.maximum(old, cost))
        right_of_min = self.d[:, columns] == disparity - 1
        np.copyto(self.after[:, columns], cost, where=right_of_min)
        np.copyto(self.before[:, columns], self.previous[:, columns], where=take)
        np.copyto(self.after[:, columns], np.float32(np.inf), where=take)
        np.copyto(old, cost, where=take)
        np.copyto(self.d[:, columns], disparity, where=take)
        self.previous[:, columns] = cost

    def refine(self):
        valid = np.isfinite(self.before) & np.isfinite(self.after)
        a, b, c = self.before[valid], self.cost[valid], self.after[valid]
        offset = 0.5 * (a - c) / np.maximum(a + c - 2 * b, 1e-6)
        subpixel = self.d.astype(np.float32)
        subpixel[valid] += np.clip(offset, -0.5, 0.5)
        return subpixel


def sweep(left, right, max_disp):
    """Score each correspondence once, updating both view-specific minima."""
    h, w = left.shape[:2]
    lmin, rmin = Minima((h, w)), Minima((h, w))
    luminance = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    left_code, right_code = census(left @ luminance), census(right @ luminance)
    sad_cost = np.full((h, w), np.inf, dtype=np.float32)
    sad = np.zeros((h, w), dtype=np.float32)
    for d in range(max_disp + 1):
        a, b = slice(d, w), slice(0, w - d)
        difference = np.abs(left[:, a] - right[:, b]).mean(axis=2)
        block = uniform_filter(difference, size=9, mode="nearest")
        np.copyto(sad[:, a], d, where=block < sad_cost[:, a])
        np.minimum(sad_cost[:, a], block, out=sad_cost[:, a])

        hamming = np.bitwise_count(left_code[:, a] ^ right_code[:, b])
        unary = 0.72 * (hamming.astype(np.float32) / 24) + 0.28 * np.minimum(difference / 32, 1)
        cost = uniform_filter(unary, size=9, mode="nearest")
        lmin.update(cost, a, d)
        rmin.update(cost, b, d)
    return lmin, rmin, sad


def ray_candidates(rgb, anchors, disp):
    """Nearest *original* seed on each cardinal ray, plus a path affinity.

    Coordinates and cumulative contrast travel along the same axis. A repair
    is never re-used as an anchor, so scan direction cannot cascade errors.
    """
    h, w = anchors.shape
    y, x = np.indices((h, w), dtype=np.int32)
    for axis, coord in ((1, x), (0, y)):
        gradient = np.abs(np.diff(rgb, axis=axis)).mean(axis=2)
        pads = [(0, 0), (0, 0)]
        pads[axis] = (1, 0)
        # Charge only conspicuous transitions; fine texture has its own floor.
        toll = np.pad(np.maximum(gradient - 16, 0), pads).cumsum(axis=axis)
        previous = np.maximum.accumulate(np.where(anchors, coord, -1), axis=axis)
        sentinel = anchors.shape[axis]
        reverse = np.flip(np.where(anchors, coord, sentinel), axis=axis)
        following = np.flip(np.minimum.accumulate(reverse, axis=axis), axis=axis)
        for source in (previous, following):
            valid = (source >= 0) & (source < sentinel)
            nearest = source.clip(0, sentinel - 1)
            at = (y, nearest) if axis else (nearest, x)
            distance = np.abs(coord - nearest).astype(np.float32)
            endpoint = np.abs(rgb[at] - rgb).mean(axis=2)
            barriers = np.abs(toll - toll[at])
            cost = distance / 32 + endpoint / 26 + np.minimum(barriers / 110, 5)
            weight = np.where(valid, np.exp(-np.minimum(cost, 15)), 0)
            yield disp[at], weight, distance, endpoint, barriers


FEATURES = (
    "raw",
    "left",
    "right",
    "vertical",
    "distance",
    "color",
    "barrier",
    "agree",
    "color_agree",
    "anchor_density",
    "from_raw",
    "from_rear",
    "crossing",
    "shadow",
    "outside",
    "roundtrip",
    "photometric",
    "raw_cost",
    "raw_margin",
    "horizontal_spread",
)


def proposals(rgb, right, raw, anchors, reverse, cost, margin):
    """Rows are rejected pixels. Columns are raw, left, right, up and down.

    A candidate d at x would project to x-d. A right seed at x+s, disparity
    f, overtakes the candidate if (x+s)-f <= x-d. Its crossing margin f-s-d
    remains measurable even if the raw match comes from the wrong object.
    """
    y, x = np.nonzero(~anchors)
    rays = [tuple(a[y, x] for a in ray) for ray in ray_candidates(rgb, anchors, raw)]
    base = raw[y, x]
    zero = np.zeros_like(base)
    candidates = [(base, np.ones_like(base), zero, zero, zero)] + rays
    disp, weights, distance, color, barrier = (
        np.stack(a, axis=1) for a in zip(*candidates, strict=True)
    )
    valid = weights > 0
    agree = abs(disp[:, :, None] - disp[:, None, 1:]) <= 1
    support = (agree * weights[:, None, 1:]).sum(axis=2)
    counts = (agree & valid[:, None, 1:]).sum(axis=2)
    rear = np.where(valid[:, 1:3], disp[:, 1:3], np.inf).min(axis=1)
    rear = np.where(np.isfinite(rear), rear, base)
    crossing = (disp[:, 2] - distance[:, 2])[:, None] - disp
    crossing = np.where(valid[:, 2:3], crossing, -24.0)
    spread = np.where(valid[:, 1] & valid[:, 2], disp[:, 2] - disp[:, 1], 0)
    xr = x[:, None] - np.rint(disp).astype(np.int32)
    safe = np.maximum(xr, 0)
    roundtrip = reverse[y[:, None], safe] - disp
    photometric = np.abs(rgb[y, x][:, None, :] - right[y[:, None], safe]).mean(axis=2)
    density = uniform_filter(anchors.astype(np.float32), size=11)[y, x]
    source = np.arange(5)

    def signed(a):
        return np.clip(a / 8.0, -1, 1)

    features = np.stack(
        np.broadcast_arrays(
            source == 0,
            source == 1,
            source == 2,
            source >= 3,
            np.log1p(distance) / 5,
            np.minimum(color / 75, 1),
            np.minimum(barrier / 160, 1),
            counts / 4,
            support / 4,
            density[:, None],
            signed(disp - base[:, None]),
            signed(disp - rear[:, None]),
            signed(crossing),
            crossing >= 0,
            xr < 0,
            signed(roundtrip),
            np.where(xr < 0, 1, np.minimum(photometric / 64, 1)),
            cost[y, x, None],
            np.minimum(margin[y, x, None] * 20, 1),
            signed(spread[:, None]),
        ),
        axis=2,
    ).astype(np.float32)
    # Keep the original handcrafted vote as a reproducible ablation.
    conflict = roundtrip[:, :1] > 1
    fg = conflict & (disp > rear[:, None] + 1)
    vote = (weights + 0.65 * support) * np.where(fg, 0.24, 1.0)
    vote[~valid] = -1
    vote[:, 0] = 0
    return disp, valid, features, rear, vote.argmax(axis=1)


def predict(features, valid, model):
    if tuple(model["features"]) != FEATURES:
        raise ValueError("Feature schema differs from trained model")
    w, b, v = [np.asarray(model[k], dtype=np.float32) for k in ("w", "b", "v")]
    # Only a shared 20 -> 16 -> 1 network. Chunk to limit intermediate RAM.
    score = np.empty(valid.shape, dtype=np.float32)
    for start in range(0, len(features), 8192):
        s = slice(start, start + 8192)
        score[s] = np.tanh(features[s] @ w + b) @ v
    return np.where(valid, score, -np.inf).argmax(axis=1)


@dataclass(frozen=True)
class Match:
    disparity: np.ndarray
    anchors: np.ndarray
    repaired: np.ndarray
    raw: np.ndarray
    row_fill: np.ndarray
    sad: np.ndarray
    vote: np.ndarray
    source: np.ndarray


def prepare(left, right, max_disp):
    left, right = colors(left), colors(right)
    if left.shape != right.shape or min(left.shape[:2]) < 3:
        raise ValueError("Rectified views must have the same shape and at least 3x3 pixels")
    if not isinstance(max_disp, int) or not 1 <= max_disp < left.shape[1]:
        raise ValueError("Require 1 <= max_disp < width")
    lmin, rmin, sad = sweep(left, right, max_disp)
    y, x = np.indices(lmin.d.shape)
    reverse = rmin.d[y, x - lmin.d]
    cycle = np.abs(reverse - lmin.d) <= 1
    margin = lmin.second - lmin.cost
    confident = margin > 0.025 * (lmin.cost + 0.05)
    local = np.abs(median_filter(lmin.d, size=3, mode="nearest") - lmin.d) <= 1
    anchors = cycle & confident & local & (lmin.cost < 0.42) & np.isfinite(lmin.second)
    raw = lmin.refine()
    candidates = proposals(left, right, raw, anchors, rmin.d, lmin.cost, margin)
    return raw, anchors, sad, candidates


def match(left, right, max_disp=64, model=None):
    """Left-referenced disparity in pixels, search range [0, max_disp]."""
    if model is None:
        model = json.loads(Path(__file__).with_name("rays.json").read_text(encoding="utf-8"))
    raw, anchors, sad, candidates = prepare(left, right, max_disp)
    disp, valid, features, rear, vote = candidates
    index = predict(features, valid, model)
    row_fill, voted, result = raw.copy(), raw.copy(), raw.copy()
    row_fill[~anchors] = rear
    voted[~anchors] = disp[np.arange(len(vote)), vote]
    result[~anchors] = disp[np.arange(len(index)), index]
    # -1: seed; 0: retained raw value; 1..4: selected ray.
    source = np.full(raw.shape, -1, dtype=np.int8)
    source[~anchors] = index
    return Match(result, anchors, source > 0, raw, row_fill, sad, voted, source)


def scene(seed=19, shape=(160, 288)):
    """Render three fronto-parallel layers from two horizontal viewpoints."""
    h, w = shape
    rng = np.random.default_rng(seed)
    y, x = np.indices((h, w + 32))
    layers = []
    for depth, tint, mask in (
        (5, (31, 100, 121), np.ones_like(y, dtype=bool)),
        (14, (229, 151, 49), (x > w * 0.22) & (x < w * 0.66) & (y > h * 0.2) & (y < h * 0.84)),
        (25, (188, 77, 70), (x - w * 0.68) ** 2 + (y - h * 0.49) ** 2 < (h * 0.31) ** 2),
    ):
        grain = gaussian_filter(rng.normal(size=x.shape), 0.7) * 71
        latitude = 15 * np.cos((x + y) / 3)
        color = np.clip(tint + (grain + latitude)[..., None], 0, 255).astype(np.uint8)
        layers.append((depth, mask, color))

    def render(eye):
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        disparity = np.zeros((h, w), dtype=np.float32)
        for d, mask, color in layers:
            s = slice(eye * d, eye * d + w)
            visible = mask[:, s]
            rgb[visible] = color[:, s][visible]
            disparity[visible] = d
        return rgb, disparity

    left, truth = render(0)
    right, _ = render(1)
    right = np.clip(right * 0.87 + 13, 0, 255).astype(np.uint8)
    return left, right, truth
