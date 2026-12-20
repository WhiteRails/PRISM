"""Spectral prism decomposition and self-contained Fractal JEPA Holons (v0.3).

Capabilities:
  - LocalAdamMLP with dual epistemic heads (disagreement-based uncertainty)
  - Slow EMA Teacher per holon (stabilizes H1 -> H2 hierarchical training, distilled from 360-JEPA)
  - Outlier-robust Smooth-L1 + LayerNorm objective (`continuous_l1`) AND optional Centered Prototype Head (`patch_ce`)
  - Dual loss: refracted band (1.0) + visible context preservation (`context_weight = 0.5`)
  - Per-holon Experience Replay Buffer + local VICReg anti-collapse regularization
  - Learned band-wise Surprise Critic (oracle-free refraction at inference time)
  - Anchor Codebook port regularization + Procrustes cold-start alignment
  - Deterministic SHA-256 `protocol_signature` verification on weight import/migration
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from prism.math_utils import SIGReg, l2_normalize, layer_norm, smooth_l1_grad, softmax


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

    def ema_update_from(self, source: "LocalAdamMLP", ema_decay: float = 0.99) -> None:
        """Update weights as a slow exponential moving average of `source` (no gradients)."""
        alpha = 1.0 - ema_decay
        for name in self._params:
            dst = getattr(self, name)
            src = getattr(source, name)
            dst *= ema_decay
            dst += alpha * src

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


class CenteredPrototypeHead:
    """
    Centered prototype projection head with asymmetric temperature sharpening
    (distilled from 360-JEPA-P / iBOT):
      - Teacher logits are centered via running EMA (`center_momentum=0.95`) and sharpened (`teacher_temp=0.04`)
      - Student matches teacher distribution at softer `student_temp=0.10`
      - Target head evolves as slow EMA of student head (`ema_decay`)
    """

    def __init__(
        self,
        dim: int,
        n_prototypes: int = 32,
        center_momentum: float = 0.95,
        teacher_temp: float = 0.04,
        student_temp: float = 0.10,
        ema_decay: float = 0.99,
        seed: int = 0,
    ):
        rng = np.random.default_rng(seed)
        scale = np.sqrt(1.0 / dim)
        self.W_student = rng.normal(0, scale, size=(n_prototypes, dim))
        self.W_teacher = self.W_student.copy()
        self.center = np.zeros(n_prototypes)
        self.center_momentum = center_momentum
        self.teacher_temp = teacher_temp
        self.student_temp = student_temp
        self.ema_decay = ema_decay

    def step(
        self,
        s_student: np.ndarray,
        s_teacher_target: np.ndarray,
        lr: float = 0.015,
    ) -> Tuple[float, np.ndarray]:
        """Return (cross_entropy_loss, grad_wrt_s_student) and update prototype head + EMA."""
        xn_s = layer_norm(s_student)
        xn_t = layer_norm(s_teacher_target)

        t_logits = self.W_teacher @ xn_t
        self.center = self.center_momentum * self.center + (1.0 - self.center_momentum) * t_logits
        q = softmax(t_logits - self.center, temp=self.teacher_temp)

        s_logits = self.W_student @ xn_s
        p = softmax(s_logits, temp=self.student_temp)

        ce_loss = float(-np.sum(q * np.log(np.maximum(p, 1e-8))))
        g_logits = (p - q) / self.student_temp
        np.clip(g_logits, -4.0, 4.0, out=g_logits)

        g_W = np.outer(g_logits, xn_s)
        g_s = self.W_student.T @ g_logits
        np.clip(g_s, -2.0, 2.0, out=g_s)

        self.W_student -= lr * np.clip(g_W, -1.0, 1.0)
        self.W_teacher = self.ema_decay * self.W_teacher + (1.0 - self.ema_decay) * self.W_student
        return ce_loss, g_s

    def get_state(self) -> dict:
        return {
            "W_student": self.W_student.copy(),
            "W_teacher": self.W_teacher.copy(),
            "center": self.center.copy(),
        }

    def load_state(self, state: dict) -> None:
        self.W_student = state["W_student"].copy()
        self.W_teacher = state["W_teacher"].copy()
        self.center = state["center"].copy()


class BilinearIntentRouter:
    """
    Zero-search semantic router using INTACT-JEPA's 4-slot bilinear intent grammar:
        feat = [z, m, z * m, prev_route]
    Maps (current state, band intent, state-intent interaction, previous route)
    directly to a refined L2-normalized routing vector, trained strictly locally
    with stop-gradient on the winning peer's centroid (`sg(target_centroid)`).
    """

    def __init__(self, dim: int, hidden: int = 32, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.dim = dim
        self.W1 = rng.normal(0, np.sqrt(1.0 / (4 * dim)) * 0.5, size=(hidden, 4 * dim))
        self.b1 = np.zeros(hidden)
        # Near-zero init so initial routing preserves direct band intent `m`
        self.W2 = rng.normal(0, 0.01, size=(dim, hidden))
        self.b2 = np.zeros(dim)
        self.last_route = np.zeros(dim)

    def _features(self, z: np.ndarray, m: np.ndarray, prev_route: np.ndarray) -> np.ndarray:
        return np.concatenate([z, m, z * m, prev_route])

    def route(self, z: np.ndarray, m: np.ndarray, prev_route: Optional[np.ndarray] = None) -> np.ndarray:
        prev = self.last_route if prev_route is None else prev_route
        feat = self._features(z, m, prev)
        h = np.tanh(self.W1 @ feat + self.b1)
        delta = self.W2 @ h + self.b2
        out = l2_normalize(l2_normalize(m) + 0.35 * delta)
        self.last_route = out.copy()
        return out

    def learn(
        self,
        z: np.ndarray,
        m: np.ndarray,
        target_centroid_sg: np.ndarray,
        prev_route: Optional[np.ndarray] = None,
        lr: float = 0.03,
    ) -> float:
        """Align predicted route vector toward detached target centroid `sg(c_target)`."""
        prev = self.last_route if prev_route is None else prev_route
        feat = self._features(z, m, prev)
        h = np.tanh(self.W1 @ feat + self.b1)
        pred_raw = l2_normalize(m) + 0.35 * (self.W2 @ h + self.b2)
        target = l2_normalize(target_centroid_sg)

        err = pred_raw - target
        loss = float(np.sum(err ** 2))
        g_delta = np.clip(0.7 * err, -1.0, 1.0)
        g_W2 = np.outer(g_delta, h)
        g_b2 = g_delta
        g_h = self.W2.T @ g_delta
        g_pre = g_h * (1.0 - h ** 2)
        g_W1 = np.outer(g_pre, feat)
        g_b1 = g_pre

        self.W2 -= lr * np.clip(g_W2, -1.0, 1.0)
        self.b2 -= lr * np.clip(g_b2, -1.0, 1.0)
        self.W1 -= lr * np.clip(g_W1, -1.0, 1.0)
        self.b1 -= lr * np.clip(g_b1, -1.0, 1.0)
        return loss

    def get_state(self) -> dict:
        return {
            "W1": self.W1.copy(),
            "b1": self.b1.copy(),
            "W2": self.W2.copy(),
            "b2": self.b2.copy(),
            "last_route": self.last_route.copy(),
        }

    def load_state(self, state: dict) -> None:
        self.W1 = state["W1"].copy()
        self.b1 = state["b1"].copy()
        self.W2 = state["W2"].copy()
        self.b2 = state["b2"].copy()
        self.last_route = state["last_route"].copy()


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

    def split_residual(self, residual: np.ndarray) -> List[Tuple[int, np.ndarray, float]]:
        return self.split_vector(residual)


class FractalHolon:
    """
    Self-contained mini-JEPA holon (v0.3):
      - Dual epistemic predictor heads (head_a, head_b) + slow EMA teacher heads
      - Outlier-robust Smooth-L1 + LayerNorm objective (`continuous_l1`) or `patch_ce` prototypes
      - Dual loss: refracted band (1.0) + visible context preservation (`context_weight = 0.5`)
      - Learned Surprise Critic predicting per-band residual energy without an oracle
      - Local Experience Replay Buffer + Adam optimizer (zero global backprop)
      - VICReg local variance + covariance regularization
      - Anchored protocol port W_port + Procrustes cold-start alignment
      - Deterministic SHA-256 `protocol_signature` validation on weight transfer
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
        objective: str = "continuous_l1",
        regularizer: str = "sigreg",
        ema_decay: float = 0.99,
        context_weight: float = 0.5,
        protocol_signature: str = "",
        seed: int = 0,
    ):
        if objective not in ("continuous_l1", "patch_ce"):
            raise ValueError(f"Unsupported objective: {objective}")
        if regularizer not in ("sigreg", "vicreg"):
            raise ValueError(f"Unsupported regularizer: {regularizer}")
        self.holon_id = holon_id
        self.level = level
        self.dim = dim
        self.band_slice = band_slice
        self.machine_id = machine_id
        self.anchor_basis = anchor_basis
        self.n_critic_bands = n_critic_bands
        self.anchored = anchored
        self.objective = objective
        self.regularizer = regularizer
        self.ema_decay = ema_decay
        self.context_weight = context_weight
        self.protocol_signature = protocol_signature

        self.rng = np.random.default_rng(seed)
        hidden = max(24, dim)
        self.head_a = LocalAdamMLP(dim=dim, hidden=hidden, seed=seed + 1)
        self.head_b = LocalAdamMLP(dim=dim, hidden=hidden, seed=seed + 2)
        self.sigreg = SIGReg(knots=17, num_proj=32, seed=seed + 3)
        self.intent_router = BilinearIntentRouter(dim=dim, hidden=max(24, dim), seed=seed + 4)

        # Slow EMA Teacher heads (never receive direct gradients; stabilize child training)
        self.ema_head_a = LocalAdamMLP(dim=dim, hidden=hidden, seed=seed + 1)
        self.ema_head_b = LocalAdamMLP(dim=dim, hidden=hidden, seed=seed + 2)
        self.ema_head_a.load_state(self.head_a.get_state())
        self.ema_head_b.load_state(self.head_b.get_state())

        self.internal_rot = internal_rotation if internal_rotation is not None else np.eye(dim)
        self.W_port = np.eye(dim)
        self.ema_W_port = np.eye(dim)

        self.proto_head: Optional[CenteredPrototypeHead] = (
            CenteredPrototypeHead(dim=dim, n_prototypes=32, ema_decay=ema_decay, seed=seed + 7)
            if objective == "patch_ce"
            else None
        )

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
        self.last_proto_ce: float = 0.0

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
        raw_delta_proto = (self.internal_rot.T @ delta_int) * mask
        raw_out = s_in + raw_delta_proto
        s_out = self.W_port @ raw_out

        diff_proto = (self.internal_rot.T @ (da - db)) * mask
        disagreement = float(np.sum(diff_proto ** 2))
        return s_out, disagreement, raw_out

    def forward_teacher(self, s_in: np.ndarray) -> np.ndarray:
        """Return slow EMA teacher prediction to provide a stable target/handoff for children."""
        x_int = self._input_features(s_in)
        da, _ = self.ema_head_a.forward(x_int)
        db, _ = self.ema_head_b.forward(x_int)
        mask = self._band_mask()
        raw_delta_proto = (self.internal_rot.T @ (0.5 * (da + db))) * mask
        raw_out = s_in + raw_delta_proto
        return self.ema_W_port @ raw_out

    def _update_ema_teacher(self) -> None:
        # Warm-up EMA schedule (standard in DINO/JEPA) so low-count specialists don't stall at init
        eff_decay = min(self.ema_decay, (self.local_updates + 1.0) / (self.local_updates + 6.0))
        self.ema_head_a.ema_update_from(self.head_a, ema_decay=eff_decay)
        self.ema_head_b.ema_update_from(self.head_b, ema_decay=eff_decay)
        self.ema_W_port = eff_decay * self.ema_W_port + (1.0 - eff_decay) * self.W_port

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
        x_mat = np.stack(raw_outs, axis=0)
        y_mat = calib_target
        m_mat = y_mat.T @ x_mat
        u_mat, _, vt_mat = np.linalg.svd(m_mat)
        self.W_port = u_mat @ vt_mat
        self.ema_W_port = self.W_port.copy()
        aligned = (self.W_port @ x_mat.T).T
        return float(np.mean(np.sum((aligned - y_mat) ** 2, axis=-1)))

    def _reg_grad(self, s_out: np.ndarray) -> np.ndarray:
        """
        Local anti-collapse regularizer over the node's sliding buffer:
          - 'sigreg': O(d * num_proj) Sketch Isotropic Gaussian Regularizer (INTACT-JEPA)
          - 'vicreg': O(d^2) variance + covariance hinge regularizer
        """
        self.buffer.append(s_out.copy())
        if len(self.buffer) > self.buffer_cap:
            self.buffer.pop(0)
        if len(self.buffer) < 8:
            return np.zeros_like(s_out)

        x = np.stack(self.buffer, axis=0)
        if self.regularizer == "sigreg":
            grad_full = np.zeros_like(s_out)
            if self.band_slice is not None:
                s, e = self.band_slice
                _, g_sub = self.sigreg.loss_and_grad_last(x[:, s:e])
                grad_full[s:e] = np.clip(g_sub, -1.0, 1.0)
            else:
                _, g_all = self.sigreg.loss_and_grad_last(x)
                grad_full = np.clip(g_all, -1.0, 1.0)
            return 0.03 * grad_full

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
        visible_mask = 1.0 - mask

        raw_a = s_in + (self.internal_rot.T @ da) * mask
        raw_b = s_in + (self.internal_rot.T @ db) * mask
        raw_out = 0.5 * (raw_a + raw_b)
        s_out = self.W_port @ raw_out

        err = s_out - s_target
        energy = float(np.sum((err * mask) ** 2))

        vic_grad = self._reg_grad(s_out)
        anchor_grad = np.zeros_like(s_out)
        if self.anchored:
            anchor_err = self.anchor_basis @ (s_out - raw_out)
            anchor_grad = 0.25 * (self.anchor_basis.T @ anchor_err)

        # Dual objective (distilled from 360-JEPA):
        # 1) Outlier-robust Smooth-L1 on active band (weight 1.0)
        # 2) Visible context consistency on non-band dims (weight context_weight = 0.5)
        # 3) Optional centered prototype cross-entropy (`patch_ce`)
        g_band_port = smooth_l1_grad(err * mask, beta=0.5)
        g_vis_port = self.context_weight * smooth_l1_grad((s_out - s_in) * visible_mask, beta=0.5)

        proto_grad = np.zeros_like(s_out)
        if self.proto_head is not None:
            ce_loss, g_proto = self.proto_head.step(s_out, s_target)
            self.last_proto_ce = ce_loss
            proto_grad = 0.08 * (g_proto * mask)

        g_out = g_band_port + g_vis_port + vic_grad + anchor_grad + proto_grad
        grad_w_port = np.outer(g_out, raw_out)
        if self.anchored:
            grad_w_port += 0.60 * (self.W_port - np.eye(self.dim))
        np.clip(grad_w_port, -1.0, 1.0, out=grad_w_port)

        # Independent head updates using Smooth-L1 + LayerNorm direction alignment
        err_a = self.W_port @ raw_a - s_target
        err_b = self.W_port @ raw_b - s_target
        ln_align_a = 0.05 * (layer_norm(self.W_port @ raw_a) - layer_norm(s_target))
        ln_align_b = 0.05 * (layer_norm(self.W_port @ raw_b) - layer_norm(s_target))

        g_raw_a = (
            self.W_port.T
            @ (smooth_l1_grad(err_a, beta=0.5) + ln_align_a + vic_grad + anchor_grad + proto_grad)
        ) * mask
        g_raw_b = (
            self.W_port.T
            @ (smooth_l1_grad(err_b, beta=0.5) + ln_align_b + vic_grad + anchor_grad + proto_grad)
        ) * mask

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
        Strictly local JEPA learning with Experience Replay, Adam, and slow EMA teacher update.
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

        self._update_ema_teacher()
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
            entry["reputation"] = max(0.05, 0.65 * entry["reputation"])
        elif delta_energy < -0.02:
            entry["reputation"] = max(0.20, 0.92 * entry["reputation"])

    def export_weights(self) -> dict:
        """Serialize holon weights + deterministic protocol signature for live P2P migration."""
        return {
            "holon_id": self.holon_id,
            "level": self.level,
            "dim": self.dim,
            "band_slice": self.band_slice,
            "objective": self.objective,
            "regularizer": self.regularizer,
            "protocol_signature": self.protocol_signature,
            "head_a": self.head_a.get_state(),
            "head_b": self.head_b.get_state(),
            "ema_head_a": self.ema_head_a.get_state(),
            "ema_head_b": self.ema_head_b.get_state(),
            "intent_router": self.intent_router.get_state(),
            "W_port": self.W_port.copy(),
            "ema_W_port": self.ema_W_port.copy(),
            "internal_rot": self.internal_rot.copy(),
            "W_crit1": self.W_crit1.copy(),
            "b_crit1": self.b_crit1.copy(),
            "W_crit2": self.W_crit2.copy(),
            "b_crit2": self.b_crit2.copy(),
            "proto_head": None if self.proto_head is None else self.proto_head.get_state(),
            "context_mask": None if self.context_mask is None else self.context_mask.copy(),
            "children": {
                k: {"centroid": v["centroid"].copy(), "reputation": v["reputation"]}
                for k, v in self.children.items()
            },
        }

    def import_weights(self, blob: dict, expected_signature: Optional[str] = None) -> None:
        if expected_signature and blob.get("protocol_signature") != expected_signature:
            raise ValueError(
                f"Protocol signature mismatch for {blob.get('holon_id')}: "
                f"expected {expected_signature[:12]}..., got {str(blob.get('protocol_signature'))[:12]}..."
            )
        self.head_a.load_state(blob["head_a"])
        self.head_b.load_state(blob["head_b"])
        if "ema_head_a" in blob:
            self.ema_head_a.load_state(blob["ema_head_a"])
            self.ema_head_b.load_state(blob["ema_head_b"])
        else:
            self.ema_head_a.load_state(blob["head_a"])
            self.ema_head_b.load_state(blob["head_b"])
        self.W_port = blob["W_port"].copy()
        self.ema_W_port = blob.get("ema_W_port", blob["W_port"]).copy()
        if "intent_router" in blob:
            self.intent_router.load_state(blob["intent_router"])
        self.internal_rot = blob["internal_rot"].copy()
        self.W_crit1 = blob["W_crit1"].copy()
        self.b_crit1 = blob["b_crit1"].copy()
        self.W_crit2 = blob["W_crit2"].copy()
        self.b_crit2 = blob["b_crit2"].copy()
        if self.proto_head is not None and blob.get("proto_head") is not None:
            self.proto_head.load_state(blob["proto_head"])
        cm = blob.get("context_mask")
        self.context_mask = None if cm is None else cm.copy()
        self.children = {
            k: {"centroid": v["centroid"].copy(), "reputation": v["reputation"]}
            for k, v in blob["children"].items()
        }
