"""Utility math functions, LayerNorm/SmoothL1, deterministic protocol signatures, and LSH for PRISM."""

from __future__ import annotations

import hashlib
import json
import numpy as np


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    """Return L2-normalized copy of array x along the given axis."""
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, eps)


def layer_norm(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Apply standard LayerNorm over the last dimension of vector/tensor x."""
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


def smooth_l1_grad(err: np.ndarray, beta: float = 0.25) -> np.ndarray:
    """
    Gradient of Smooth-L1 (Huber) loss: linear for |err| < beta, bounded L1 sign for |err| >= beta.
    Outlier-robust like 360-JEPA-C's L1 objective while smooth near zero.
    """
    abs_err = np.abs(err)
    return np.where(abs_err < beta, err / beta, np.sign(err))


def softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    """Numerically stable softmax with temperature scaling."""
    scaled = logits / max(temp, 1e-6)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(np.clip(shifted, -40.0, 40.0))
    return exps / np.sum(exps, axis=-1, keepdims=True)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors safely."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def compute_protocol_signature(
    anchor_basis: np.ndarray,
    dim: int,
    n_bands: int,
    band_dim: int,
    objective: str = "continuous_l1",
) -> str:
    """Deterministic SHA-256 protocol signature verifying Anchor Codebook + geometry compatibility."""
    h = hashlib.sha256()
    meta = json.dumps(
        {
            "dim": int(dim),
            "n_bands": int(n_bands),
            "band_dim": int(band_dim),
            "objective": str(objective),
            "anchor_shape": list(anchor_basis.shape),
        },
        sort_keys=True,
    ).encode("utf-8")
    h.update(meta)
    h.update(np.ascontiguousarray(anchor_basis, dtype=np.float64).tobytes())
    return h.hexdigest()


class SIGReg:
    """
    Sketch Isotropic Gaussian Regularizer (distilled from INTACT-JEPA).

    O(d * num_proj) complexity instead of O(d^2) covariance matrices:
    projects representations onto random unit directions and matches the
    empirical characteristic function to an isotropic standard normal N(0, I),
    which is also optimal for balanced SimHash LSH hyperplanes.
    """

    def __init__(self, knots: int = 17, num_proj: int = 64, seed: int = 0):
        self.knots = knots
        self.num_proj = num_proj
        self.rng = np.random.default_rng(seed)

        t = np.linspace(0.0, 3.0, knots, dtype=np.float64)
        dt = 3.0 / (knots - 1)
        weights = np.full(knots, 2.0 * dt, dtype=np.float64)
        weights[0] = dt
        weights[-1] = dt
        phi = np.exp(-0.5 * (t ** 2))

        self.t = t
        self.phi = phi
        self.weights = weights * phi

    def loss_and_grad_last(
        self,
        batch: np.ndarray,
        directions: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray]:
        """
        Compute SIGReg scalar loss over `batch` [B, D] and exact analytical gradient
        with respect to the last row `batch[-1]`.
        """
        b_size, dim = batch.shape
        if directions is None:
            dirs = self.rng.normal(size=(dim, self.num_proj))
            norms = np.maximum(np.linalg.norm(dirs, axis=0, keepdims=True), 1e-8)
            dirs = dirs / norms
        else:
            dirs = directions

        num_proj = dirs.shape[1]
        proj = batch @ dirs  # [B, K]
        theta = proj[:, :, None] * self.t[None, None, :]  # [B, K, Q]

        cos_mean = np.cos(theta).mean(axis=0)  # [K, Q]
        sin_mean = np.sin(theta).mean(axis=0)  # [K, Q]

        err = (cos_mean - self.phi[None, :]) ** 2 + sin_mean ** 2  # [K, Q]
        stat = (err @ self.weights) * b_size  # [K]
        loss = float(np.mean(stat))

        # Exact derivative d(loss) / d(proj[-1, k])
        theta_last = theta[-1]  # [K, Q]
        wt = self.weights * self.t  # [Q]
        d_proj_last = (2.0 / num_proj) * np.sum(
            wt[None, :]
            * (
                sin_mean * np.cos(theta_last)
                - (cos_mean - self.phi[None, :]) * np.sin(theta_last)
            ),
            axis=-1,
        )  # [K]

        grad_last = dirs @ d_proj_last  # [D]
        return loss, grad_last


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
