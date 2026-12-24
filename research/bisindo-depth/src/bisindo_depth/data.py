"""Temporal resampling, smoothing, augmentation and torch datasets over :class:`ClipCache`."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from torch.utils.data import Dataset

from .cache import ClipCache

SEQ_LEN = 64
AXES = {"x": 0, "y": 1, "z": 2}


@dataclass(frozen=True)
class InputSpec:
    """Which cached axes the model sees and how they are smoothed (RQ4 variants).

    ``channels`` is a string of axis letters, e.g. ``"xy"``, ``"xyz"``, ``"z"``.
    ``smooth_xy`` / ``smooth_z`` are Gaussian sigmas in frames (0 = off), applied with a
    detection mask so undetected (zero) frames never leak into the smoothed values.
    """

    channels: str = "xy"
    smooth_xy: float = 0.0
    smooth_z: float = 0.0
    z_std: bool = False  # per-clip standardisation of z over detected points (removes offset/scale)

    @property
    def indices(self) -> list[int]:
        return [AXES[a] for a in self.channels]

    @property
    def needs_z(self) -> bool:
        return "z" in self.channels or self.smooth_z > 0 or self.z_std

    @property
    def tag(self) -> str:
        tag = self.channels
        if self.smooth_xy:
            tag += f"-sxy{self.smooth_xy:g}"
        if self.smooth_z:
            tag += f"-sz{self.smooth_z:g}"
        if self.z_std:
            tag += "-zstd"
        return tag


def masked_gaussian(values: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Normalised-convolution Gaussian smoothing along time; ``values`` (T, P), ``mask`` (T, P)."""

    if sigma <= 0:
        return values
    m = mask.astype(np.float64)
    num = gaussian_filter1d(values * m, sigma, axis=0, mode="constant")
    den = gaussian_filter1d(m, sigma, axis=0, mode="constant")
    out = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)
    return np.where(mask, out, 0.0).astype(np.float32)


def smooth(coords: np.ndarray, conf: np.ndarray, spec: InputSpec) -> np.ndarray:
    if not (spec.smooth_xy or spec.smooth_z):
        return coords
    out = coords.copy()
    mask = conf > 0
    for axis in range(coords.shape[-1]):
        sigma = spec.smooth_z if axis == 2 else spec.smooth_xy
        out[..., axis] = masked_gaussian(coords[..., axis], mask, sigma)
    return out


def standardize_z(coords: np.ndarray, conf: np.ndarray) -> np.ndarray:
    """Per-clip z-score of the z channel over detected points; undetected stay 0."""

    det = conf > 0
    if coords.shape[-1] < 3 or not det.any():
        return coords
    out = coords.copy()
    z = coords[..., 2][det]
    out[..., 2] = np.where(det, (coords[..., 2] - z.mean()) / max(z.std(), 1e-6), 0.0)
    return out


def resample(coords: np.ndarray, conf: np.ndarray, length: int = SEQ_LEN, start: float = 0.0, end: float = 1.0):
    """Nearest-frame sampling of the window [start, end) of a clip onto ``length`` steps."""

    t = coords.shape[0]
    pos = np.linspace(start * t, end * t - 1e-6, length)
    idx = np.clip(np.floor(pos).astype(int), 0, t - 1)
    return coords[idx], conf[idx]


def augment(coords: np.ndarray, conf: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random in-plane rotation, scale, shear and shift on x, y; z (if present) gets the scale."""

    angle = math.radians(rng.uniform(-15, 15))
    scale = rng.uniform(0.85, 1.15)
    shear = rng.uniform(-0.15, 0.15)
    mat = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    mat = scale * mat @ np.array([[1.0, shear], [0.0, 1.0]])
    out = coords.copy()
    out[..., :2] = coords[..., :2] @ mat.T.astype(np.float32) + rng.uniform(-0.1, 0.1, size=2).astype(np.float32)
    if coords.shape[-1] > 2:
        out[..., 2:] = coords[..., 2:] * scale
    out[conf == 0] = 0.0
    return out.astype(np.float32)


class ClipDataset(Dataset):
    """Clips from one or more caches, with optional integer labels."""

    def __init__(self, items: list[tuple[ClipCache, int]], labels: list[int] | None = None,
                 train: bool = False, seed: int = 0, spec: InputSpec = InputSpec()):
        self.items, self.labels, self.train, self.spec = items, labels, train, spec
        self.rng = np.random.default_rng(seed)
        if spec.needs_z and any(c.channels < 3 for c, _ in items):
            raise ValueError("input spec needs z but a cache has only x, y (rebuild it with --depth)")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        cache, j = self.items[i]
        coords, conf = cache.clip(j)
        coords = smooth(coords, conf, self.spec)
        if self.spec.z_std:
            coords = standardize_z(coords, conf)
        if self.train:
            span = self.rng.uniform(0.8, 1.0)
            start = self.rng.uniform(0.0, 1.0 - span)
            coords, conf = resample(coords, conf, SEQ_LEN, start, start + span)
            coords = augment(coords, conf, self.rng)
        else:
            coords, conf = resample(coords, conf, SEQ_LEN)
        coords = np.ascontiguousarray(coords[..., self.spec.indices])
        sample = {"xy": torch.from_numpy(coords), "conf": torch.from_numpy((conf > 0).astype(np.float32))}
        if self.labels is not None:
            sample["label"] = torch.tensor(self.labels[i], dtype=torch.long)
        return sample

    def reseed(self, worker_id: int) -> None:  # used as DataLoader worker_init_fn
        self.rng = np.random.default_rng(torch.initial_seed() % 2**32 + worker_id)
