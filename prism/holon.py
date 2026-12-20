"""Spectral prism decomposition and self-contained Fractal JEPA Holons (v0.2).

Key capabilities:
  - LocalAdamMLP with dual epistemic heads (disagreement-based uncertainty)
  - Per-holon Experience Replay Buffer (local learning without global backprop)
  - Learned band-wise Surprise Critic (oracle-free refraction at inference time)
  - VICReg local variance + covariance regularization (anti-collapse)
  - Anchor Codebook port regularization + Procrustes cold-start alignment
  - Energy-updated BGP routing table with reputation decay
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from prism.math_utils import l2_normalize


class LocalAdamMLP:
    """Two-layer residual MLP with encapsulated Adam state (strictly node-local)."""

    def __init__(self, dim: int, hidden: int = 48, seed: int = 0):
        rng = np.random.default_rng(seed)
        scale1 = np.sqrt(2.0 / dim) * 1.1
        scale2 = 0.01  # Near-zero residual init so untrained holons stay near identity
        self.W1 = rng.normal(0, scale1, size=(hidden, dim))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, scale2, size=(dim, hidden))
        self.b2 = np.zeros(dim)

        self._params = ["W1", "b1", "W2", "b2"]
        self._m = {k: np.zeros_like(getattr(self, k)) for k in self._params}
        self._v = {k: np.zeros_like(getattr(self, k)) for k in self._params}
        self._t = 0

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h = np.tanh(self.W1 @ x + self.b1)
        out = self.W2 @ h + self.b2
        return out, h

    def step_from_output_grad(
        self,
        x: np.ndarray,
        h: np.ndarray,
        g_out: np.ndarray,
        lr: float = 0.015,
    ) -> None:
        grads = {
            "W2": np.outer(g_out, h),
            "b2": g_out,
        }
        g_h = self.W2.T @ g_out
        g_pre = g_h * (1.0 - h ** 2)
        grads["W1"] = np.outer(g_pre, x)
        grads["b1"] = g_pre

        self._t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        wd = 2e-3
        for name in self._params:
            param = getattr(self, name)
            g = np.clip(grads[name], -2.0, 2.0) + (wd * param if name.startswith("W") else 0.0)
            self._m[name] = b1 * self._m[name] + (1.0 - b1) * g
            self._v[name] = b2 * self._v[name] + (1.0 - b2) * (g ** 2)
            m_hat = self._m[name] / (1.0 - b1 ** self._t)
            v_hat = self._v[name] / (1.0 - b2 ** self._t)
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def get_state(self) -> dict:
        return {
            "W1": self.W1.copy(),
            "b1": self.b1.copy(),
            "W2": self.W2.copy(),
            "b2": self.b2.copy(),
        }

    def load_state(self, state: dict) -> None:
        for k in self._params:
            setattr(self, k, state[k].copy())


class SpectralPrism:
    """Decomposes a latent vector or residual into M orthogonal semantic bands."""

    def __init__(self, slices: List[Tuple[int, int]]):
        self.slices = slices
        self.n_bands = len(slices)

    def split_vector(self, vec: np.ndarray) -> List[Tuple[int, np.ndarray, float]]:
        bands = []
        for b, (s, e) in enumerate(self.slices):
            band_vec = np.zeros_like(vec)
            band_vec[s:e] = vec[s:e]
            energy = float(np.sum(vec[s:e] ** 2))
            bands.append((b, band_vec, energy))
        return bands

    # Backward-compatible alias
    def split_residual(self, residual: np.ndarray) -> List[Tuple[int, np.ndarray, float]]:
        return self.split_vector(residual)


class FractalHolon:
    """
    Self-contained mini-JEPA holon:
      - Dual epistemic predictor heads (head_a, head_b) for ensemble prediction + disagreement
      - Learned Surprise Critic predicting per-band residual energy without an oracle
      - Local Experience Replay Buffer + Adam optimizer (zero global backprop)
      - VICReg local variance + covariance regularization
      - Anchored protocol port W_port + Procrustes cold-start alignment
      - Local BGP semantic routing table
    """

    def __init__(
        self,
        holon_id: str,
        level: int,
        dim: int,
        band_slice: Optional[Tuple[int, int]],
        machine_id: int,
        anchor_basis: np.ndarray,
        n_critic_bands: int = 4,
        anchored: bool = True,
        internal_rotation: Optional[np.ndarray] = None,
        seed: int = 0,
    ):
        self.holon_id = holon_id
        self.level = level
        self.dim = dim
        self.band_slice = band_slice
        self.machine_id = machine_id
        self.anchor_basis = anchor_basis
        self.n_critic_bands = n_critic_bands
        self.anchored = anchored

        self.rng = np.random.default_rng(seed)
        hidden = max(24, dim)
        self.head_a = LocalAdamMLP(dim=dim, hidden=hidden, seed=seed + 1)
        self.head_b = LocalAdamMLP(dim=dim, hidden=hidden, seed=seed + 2)

        # Optional arbitrary internal basis rotation (simulates heterogeneous cold-start nodes)
        self.internal_rot = internal_rotation if internal_rotation is not None else np.eye(dim)
        self.W_port = np.eye(dim)

        # Learned oracle-free Surprise Critic over [s_in, s_in^2] -> per-band expected energy
        crit_in_dim = dim * 2
        crit_hidden = max(24, dim)
        self.W_crit1 = self.rng.normal(0, 0.12, size=(crit_hidden, crit_in_dim))
        self.b_crit1 = np.zeros(crit_hidden)
        self.W_crit2 = self.rng.normal(0, 0.04, size=(n_critic_bands, crit_hidden))
        self.b_crit2 = np.full(n_critic_bands, -2.5)

        self.children: Dict[str, dict] = {}
        self.buffer: List[np.ndarray] = []
        self.buffer_cap = 32
        self.replay_buffer: List[Tuple[np.ndarray, np.ndarray]] = []
        self.replay_cap = 128 if level <= 1 else 32
        self.critic_buffer: List[Tuple[np.ndarray, np.ndarray]] = []
        self.critic_cap = 128
        self.context_mask: Optional[np.ndarray] = None

        self.calls = 0
        self.local_updates = 0

    def _band_mask(self) -> np.ndarray:
        if self.band_slice is None:
            return np.ones(self.dim)
        mask = np.zeros(self.dim)
        s, e = self.band_slice
        mask[s:e] = 1.0
        return mask

    def register_child(self, child_id: str, init_centroid: np.ndarray) -> None:
        self.children[child_id] = {
            "centroid": l2_normalize(init_centroid),
            "reputation": 1.0,
        }

    def _input_features(self, s_in: np.ndarray) -> np.ndarray:
        x = s_in if self.context_mask is None else (s_in * self.context_mask)
        return self.internal_rot @ x

    def forward_local(self, s_in: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
        """
        Return (s_out_protocol, epistemic_disagreement, raw_out_internal).
        Never accesses any ground-truth target.
        """
        self.calls += 1
        x_int = self._input_features(s_in)
        da, _ = self.head_a.forward(x_int)
        db, _ = self.head_b.forward(x_int)

        mask = self._band_mask()
        delta_int = 0.5 * (da + db)
        # In internal coordinates when internal_rot != I, mask applies after rotating back or in protocol space
        raw_delta_proto = (self.internal_rot.T @ delta_int) * mask
        raw_out = s_in + raw_delta_proto
        s_out = self.W_port @ raw_out

        diff_proto = (self.internal_rot.T @ (da - db)) * mask
        disagreement = float(np.sum(diff_proto ** 2))
        return s_out, disagreement, raw_out

    def _critic_features(self, s_in: np.ndarray) -> np.ndarray:
        return np.concatenate([s_in, np.clip(s_in ** 2, 0.0, 10.0)])

    def predict_band_surprise(self, s_in: np.ndarray) -> np.ndarray:
        """Oracle-free estimate of residual energy per band from s_in alone."""
        feat = self._critic_features(s_in)
        h = np.tanh(self.W_crit1 @ feat + self.b_crit1)
        raw = self.W_crit2 @ h + self.b_crit2
        return np.log1p(np.exp(np.clip(raw, -15.0, 15.0)))

    def _critic_step(
        self,
        s_in: np.ndarray,
        actual_band_energies: np.ndarray,
        lr: float,
    ) -> None:
        feat = self._critic_features(s_in)
        h = np.tanh(self.W_crit1 @ feat + self.b_crit1)
        raw = self.W_crit2 @ h + self.b_crit2
        pred = np.log1p(np.exp(np.clip(raw, -15.0, 15.0)))
        sig = 1.0 / (1.0 + np.exp(-np.clip(raw, -15.0, 15.0)))

        err = pred - actual_band_energies
        g_raw = np.clip(2.0 * err * sig, -2.0, 2.0)

        g_W2 = np.outer(g_raw, h)
        g_b2 = g_raw
        g_h = self.W_crit2.T @ g_raw
        g_pre = g_h * (1.0 - h ** 2)
        g_W1 = np.outer(g_pre, feat)
        g_b1 = g_pre

        self.W_crit2 -= lr * np.clip(g_W2, -1.0, 1.0)
        self.b_crit2 -= lr * np.clip(g_b2, -1.0, 1.0)
        self.W_crit1 -= lr * np.clip(g_W1, -1.0, 1.0)
        self.b_crit1 -= lr * np.clip(g_b1, -1.0, 1.0)

    def update_surprise_critic(
        self,
        s_in: np.ndarray,
        actual_band_energies: np.ndarray,
        lr: float = 0.10,
        replay_steps: int = 4,
    ) -> None:
        """Locally train the surprise critic on observed post-hoc band energies with replay."""
        self.critic_buffer.append((s_in.copy(), actual_band_energies.copy()))
        if len(self.critic_buffer) > self.critic_cap:
            self.critic_buffer.pop(0)

        self._critic_step(s_in, actual_band_energies, lr=lr)
        if len(self.critic_buffer) >= 4 and replay_steps > 0:
            idxs = self.rng.integers(0, len(self.critic_buffer), size=replay_steps)
            for idx in idxs:
                rx, ry = self.critic_buffer[int(idx)]
                self._critic_step(rx, ry, lr=lr * 0.8)

    def align_procrustes(self, calib_in: np.ndarray, calib_target: np.ndarray) -> float:
        """
        Cold-start orthogonal Procrustes alignment on a small public calibration batch.
        Aligns W_port so that W_port @ raw_out matches canonical protocol coordinates.
        """
        raw_outs = []
        for x in calib_in:
            _, _, raw_out = self.forward_local(x)
            raw_outs.append(raw_out)
        x_mat = np.stack(raw_outs, axis=0)  # [N, D]
        y_mat = calib_target  # [N, D]
        # Orthogonal Procrustes: minimize || X @ W_port^T - Y ||_F
        m_mat = y_mat.T @ x_mat
        u_mat, _, vt_mat = np.linalg.svd(m_mat)
        self.W_port = u_mat @ vt_mat
        aligned = (self.W_port @ x_mat.T).T
        return float(np.mean(np.sum((aligned - y_mat) ** 2, axis=-1)))

    def _vicreg_grad(self, s_out: np.ndarray) -> np.ndarray:
        """Local VICReg (variance + covariance) gradient over the node's sliding buffer."""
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
        return (0.04 * g_var + 0.02 * g_cov) * self._band_mask()

    def _single_local_step(
        self,
        s_in: np.ndarray,
        s_target: np.ndarray,
        lr_core: float,
        apply_drift: bool,
    ) -> float:
        x_int = self._input_features(s_in)
        da, ha = self.head_a.forward(x_int)
        db, hb = self.head_b.forward(x_int)

        mask = self._band_mask()
        # Train each epistemic head independently toward target so they agree in-distribution
        raw_a = s_in + (self.internal_rot.T @ da) * mask
        raw_b = s_in + (self.internal_rot.T @ db) * mask
        raw_out = 0.5 * (raw_a + raw_b)
        s_out = self.W_port @ raw_out

        err = s_out - s_target
        energy = float(np.sum((err * mask) ** 2))

        vic_grad = self._vicreg_grad(s_out)
        anchor_grad = np.zeros_like(s_out)
        if self.anchored:
            anchor_err = self.anchor_basis @ (s_out - raw_out)
            anchor_grad = 0.25 * (self.anchor_basis.T @ anchor_err)

        g_out = 2.0 * err + vic_grad + anchor_grad
        grad_w_port = np.outer(g_out, raw_out)
        if self.anchored:
            grad_w_port += 0.60 * (self.W_port - np.eye(self.dim))
        np.clip(grad_w_port, -1.0, 1.0, out=grad_w_port)

        # Independent head errors in protocol space -> internal space
        err_a = self.W_port @ raw_a - s_target
        err_b = self.W_port @ raw_b - s_target
        g_raw_a = (self.W_port.T @ (2.0 * err_a + vic_grad + anchor_grad)) * mask
        g_raw_b = (self.W_port.T @ (2.0 * err_b + vic_grad + anchor_grad)) * mask

        self.head_a.step_from_output_grad(x_int, ha, self.internal_rot @ g_raw_a, lr=lr_core)
        self.head_b.step_from_output_grad(x_int, hb, self.internal_rot @ g_raw_b, lr=lr_core)

        lr_port = 0.002 if self.anchored else 0.004
        self.W_port -= lr_port * grad_w_port

        if apply_drift and not self.anchored:
            skew = self.rng.normal(0, 0.012, size=(self.dim, self.dim))
            skew = 0.5 * (skew - skew.T)
            eye = np.eye(self.dim)
            rot = np.linalg.solve(eye - skew, eye + skew)
            self.W_port = self.W_port @ rot

        return energy

    def local_learn(
        self,
        s_in: np.ndarray,
        s_target: np.ndarray,
        lr_core: float = 0.012,
        replay_steps: int = 4,
    ) -> float:
        """
        Strictly local JEPA learning with Experience Replay and Adam.
        Never propagates gradients across peers.
        """
        self.replay_buffer.append((s_in.copy(), s_target.copy()))
        if len(self.replay_buffer) > self.replay_cap:
            self.replay_buffer.pop(0)

        energy = self._single_local_step(s_in, s_target, lr_core=lr_core, apply_drift=True)

        if len(self.replay_buffer) >= 4 and replay_steps > 0:
            idxs = self.rng.integers(0, len(self.replay_buffer), size=replay_steps)
            for idx in idxs:
                rx, ry = self.replay_buffer[int(idx)]
                self._single_local_step(rx, ry, lr_core=lr_core * 0.7, apply_drift=False)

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
        elif delta_energy < -0.15:
            # Strong noise / Byzantine behavior
            entry["reputation"] = max(0.05, 0.65 * entry["reputation"])
        elif delta_energy < -0.02:
            entry["reputation"] = max(0.20, 0.92 * entry["reputation"])

    def export_weights(self) -> dict:
        """Serialize holon weights for live Hebbian migration across P2P nodes."""
        return {
            "holon_id": self.holon_id,
            "level": self.level,
            "dim": self.dim,
            "band_slice": self.band_slice,
            "head_a": self.head_a.get_state(),
            "head_b": self.head_b.get_state(),
            "W_port": self.W_port.copy(),
            "internal_rot": self.internal_rot.copy(),
            "W_crit1": self.W_crit1.copy(),
            "b_crit1": self.b_crit1.copy(),
            "W_crit2": self.W_crit2.copy(),
            "b_crit2": self.b_crit2.copy(),
            "context_mask": None if self.context_mask is None else self.context_mask.copy(),
            "children": {
                k: {"centroid": v["centroid"].copy(), "reputation": v["reputation"]}
                for k, v in self.children.items()
            },
        }

    def import_weights(self, blob: dict) -> None:
        self.head_a.load_state(blob["head_a"])
        self.head_b.load_state(blob["head_b"])
        self.W_port = blob["W_port"].copy()
        self.internal_rot = blob["internal_rot"].copy()
        self.W_crit1 = blob["W_crit1"].copy()
        self.b_crit1 = blob["b_crit1"].copy()
        self.W_crit2 = blob["W_crit2"].copy()
        self.b_crit2 = blob["b_crit2"].copy()
        cm = blob.get("context_mask")
        self.context_mask = None if cm is None else cm.copy()
        self.children = {
            k: {"centroid": v["centroid"].copy(), "reputation": v["reputation"]}
            for k, v in blob["children"].items()
        }
