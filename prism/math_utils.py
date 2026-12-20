"""Utility math functions and Locality-Sensitive Hashing for PRISM."""

from __future__ import annotations

import numpy as np


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    """Return L2-normalized copy of array x along the given axis."""
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, eps)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors safely."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class SimHashLSH:
    """Random-hyperplane Locality-Sensitive Hashing for semantic Kademlia DHTs."""

    def __init__(self, dim: int, n_bits: int = 12, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.planes = rng.normal(size=(n_bits, dim))
        self.n_bits = n_bits

    def signature(self, vec: np.ndarray) -> int:
        bits = (self.planes @ vec) >= 0
        sig = 0
        for b in bits:
            sig = (sig << 1) | int(b)
        return sig

    @staticmethod
    def hamming_dist(a: int, b: int) -> int:
        return (a ^ b).bit_count()
