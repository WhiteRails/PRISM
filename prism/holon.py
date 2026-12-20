"""Spectral prism decomposition and self-contained Fractal JEPA Holons."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from prism.math_utils import l2_normalize


class SpectralPrism:
    """Descompone un residuo latente en M bandas semánticas ortogonales."""

    def __init__(self, slices: List[Tuple[int, int]]):
        self.slices = slices
        self.n_bands = len(slices)

    def split_residual(self, residual: np.ndarray) -> List[Tuple[int, np.ndarray, float]]:
        bands = []
        for b, (s, e) in enumerate(self.slices):
            band_vec = np.zeros_like(residual)
            band_vec[s:e] = residual[s:e]
            energy = float(np.sum(residual[s:e] ** 2))
            bands.append((b, band_vec, energy))
        return bands


class FractalHolon:
    """
    Mini-JEPA autocontenido:
      - Espacio interno h = tanh(W_enc @ s_in)
      - Predictor residual en su banda: raw_out = s_in + mask * (W_dec @ h + bias)
      - Puerto de protocolo W_port: traduce entre espacio interno y protocolo P2P
      - Regularización VICReg local (varianza + covarianza) + Anchor Codebook (anti-deriva)
    """

    def __init__(
        self,
        holon_id: str,
        level: int,
        dim: int,
        band_slice: Optional[Tuple[int, int]],
        machine_id: int,
        anchor_basis: np.ndarray,
        anchored: bool = True,
        seed: int = 0,
    ):
        self.holon_id = holon_id
        self.level = level
        self.dim = dim
        self.band_slice = band_slice
        self.machine_id = machine_id
        self.anchor_basis = anchor_basis
        self.anchored = anchored

        self.rng = np.random.default_rng(seed)
        hidden = max(24, dim)
        self.W_enc = self.rng.normal(0, 0.15, size=(hidden, dim))
        self.W_dec = self.rng.normal(0, 0.15, size=(dim, hidden))
        self.bias_pred = np.zeros(dim)
        self.W_port = np.eye(dim)

        self.children: Dict[str, dict] = {}
        self.buffer: List[np.ndarray] = []
        self.buffer_cap = 32

        self.calls = 0
        self.local_updates = 0

    def register_child(self, child_id: str, init_centroid: np.ndarray) -> None:
        self.children[child_id] = {
            "centroid": l2_normalize(init_centroid),
            "reputation": 1.0,
        }

    def forward_local(self, s_in: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.calls += 1
        h = np.tanh(self.W_enc @ s_in)
        delta = self.W_dec @ h + self.bias_pred
        if self.band_slice is not None:
            mask = np.zeros(self.dim)
            s, e = self.band_slice
            mask[s:e] = 1.0
            delta = delta * mask
        raw_out = s_in + delta
        s_out = self.W_port @ raw_out
        return s_out, h, raw_out

    def _vicreg_grad(self, s_out: np.ndarray) -> np.ndarray:
        """Gradiente local VICReg (varianza + covarianza) sobre el buffer del holón."""
        self.buffer.append(s_out.copy())
        if len(self.buffer) > self.buffer_cap:
            self.buffer.pop(0)
        if len(self.buffer) < 8:
            return np.zeros_like(s_out)

        x = np.stack(self.buffer, axis=0)
        b_size, d_size = x.shape
        mean = x.mean(axis=0, keepdims=True)
        xc = x - mean
        std = np.sqrt(xc.var(axis=0) + 1e-4)

        gamma = 0.15
        g_var = np.zeros(d_size)
        active = std < gamma
        if np.any(active):
            g_var[active] = -(s_out[active] - mean[0, active]) / (b_size * std[active])

        cov = (xc.T @ xc) / max(1, b_size - 1)
        np.fill_diagonal(cov, 0.0)
        g_cov = (2.0 / (d_size * max(1, b_size - 1))) * (cov @ xc[-1])
        return 0.05 * g_var + 0.03 * g_cov

    def local_learn(self, s_in: np.ndarray, s_target: np.ndarray, lr: float = 0.12) -> float:
        """Update local predictor and protocol port without propagating gradients to peers."""
        s_out, h, raw_out = self.forward_local(s_in)
        err = s_out - s_target
        energy = float(np.sum(err ** 2))

        g_out = 2.0 * err + self._vicreg_grad(s_out)

        if self.anchored:
            anchor_err = self.anchor_basis @ (s_out - raw_out)
            g_out = g_out + 0.30 * (self.anchor_basis.T @ anchor_err)

        grad_w_port = np.outer(g_out, raw_out)
        if self.anchored:
            grad_w_port += 0.50 * (self.W_port - np.eye(self.dim))

        g_raw = self.W_port.T @ g_out
        if self.band_slice is not None:
            mask = np.zeros(self.dim)
            s, e = self.band_slice
            mask[s:e] = 1.0
            g_raw = g_raw * mask

        grad_w_dec = np.outer(g_raw, h)
        grad_bias = g_raw
        g_h = self.W_dec.T @ g_raw
        g_pre = g_h * (1.0 - h ** 2)
        grad_w_enc = np.outer(g_pre, s_in)

        for g in (grad_w_port, grad_w_dec, grad_w_enc, grad_bias):
            np.clip(g, -1.0, 1.0, out=g)

        lr_port = 0.004
        self.W_port -= lr_port * grad_w_port
        self.W_dec -= lr * grad_w_dec
        self.W_enc -= lr * grad_w_enc
        self.bias_pred -= lr * grad_bias

        if not self.anchored:
            skew = self.rng.normal(0, 0.012, size=(self.dim, self.dim))
            skew = 0.5 * (skew - skew.T)
            eye = np.eye(self.dim)
            rot = np.linalg.solve(eye - skew, eye + skew)
            self.W_port = self.W_port @ rot

        self.local_updates += 1
        return energy

    def update_bgp_route(self, child_id: str, query_vec: np.ndarray, delta_energy: float) -> None:
        if child_id not in self.children:
            return
        entry = self.children[child_id]
        if delta_energy > 0:
            new_c = 0.85 * entry["centroid"] + 0.15 * l2_normalize(query_vec)
            entry["centroid"] = l2_normalize(new_c)
            entry["reputation"] = min(2.0, 0.9 * entry["reputation"] + 0.1 * 1.6)
        else:
            entry["reputation"] = max(0.05, 0.78 * entry["reputation"])
