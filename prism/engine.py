"""Orchestrator for PRISM v0.3: Oracle-free blind refraction, EMA teacher cascade, Canary probes, and protocol signatures."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from prism.holon import FractalHolon, SpectralPrism
from prism.math_utils import SimHashLSH, compute_protocol_signature, cosine_sim
from prism.network import PhysicalNetwork, SemanticDHT


class FractalJEPANetwork:
    """
    Coordinates the fractal holon hierarchy, oracle-free spectral prism routing,
    LSH DHT, EMA teacher cascade, Canary Byzantine verification, and Hebbian physical migration.
    """

    def __init__(
        self,
        dim: int = 24,
        n_bands: int = 4,
        band_dim: int = 4,
        anchored: bool = True,
        byzantine_child: Optional[str] = None,
        objective: str = "continuous_l1",
        regularizer: str = "sigreg",
        ema_decay: float = 0.99,
        context_weight: float = 0.5,
        seed: int = 123,
    ):
        self.dim = dim
        self.n_bands = n_bands
        self.band_dim = band_dim
        self.anchored = anchored
        self.byzantine_child = byzantine_child
        self.objective = objective
        self.regularizer = regularizer
        self.ema_decay = ema_decay
        self.context_weight = context_weight
        self._rng = np.random.default_rng(seed)

        self.macro_slice = (0, dim - n_bands * band_dim)
        band_offset = self.macro_slice[1]
        slices = [
            (band_offset + b * band_dim, band_offset + (b + 1) * band_dim)
            for b in range(n_bands)
        ]
        self.prism = SpectralPrism(slices)

        q, _ = np.linalg.qr(self._rng.normal(size=(dim, dim)))
        self.anchor_basis = q[:12]
        self.protocol_signature = compute_protocol_signature(
            self.anchor_basis, dim, n_bands, band_dim, objective=objective
        )

        self.lsh = SimHashLSH(dim=dim, n_bits=12, seed=seed)
        self.dht = SemanticDHT(self.lsh)
        self.net = PhysicalNetwork.create(n_machines=6, seed=seed)
        self.holons: Dict[str, FractalHolon] = {}

        # Canary cache of verified past observations (s_in, s_true) for Byzantine detection
        self.canary_cache: List[Tuple[np.ndarray, np.ndarray]] = []
        self.canary_cap = 16
        self._canary_cursor = 0

        self._build_hierarchy(seed)

    def _build_hierarchy(self, seed: int) -> None:
        root = FractalHolon(
            "H0_root",
            0,
            self.dim,
            self.macro_slice,
            0,
            self.anchor_basis,
            n_critic_bands=self.n_bands,
            anchored=self.anchored,
            objective=self.objective,
            regularizer=self.regularizer,
            ema_decay=self.ema_decay,
            context_weight=self.context_weight,
            protocol_signature=self.protocol_signature,
            seed=seed,
        )
        root_mask = np.zeros(self.dim)
        root_mask[self.macro_slice[0]:self.macro_slice[1]] = 1.0
        root.context_mask = root_mask
        self.holons[root.holon_id] = root
        self.net.place_initial(root.holon_id, 0)

        for b in range(self.n_bands):
            sl = self.prism.slices[b]
            centroid = np.zeros(self.dim)
            centroid[sl[0]:sl[1]] = 1.0

            ctx_mask = np.zeros(self.dim)
            ctx_mask[self.macro_slice[0]:self.macro_slice[1]] = 0.25
            ctx_mask[sl[0]:sl[1]] = 1.0

            mid = (sl[0] + sl[1]) // 2
            for peer_idx in range(2):
                m_id = 1 + ((b + peer_idx * 2) % (self.net.n_machines - 1))
                hid = f"H1_band{b}_p{peer_idx}"
                h1 = FractalHolon(
                    hid,
                    1,
                    self.dim,
                    sl,
                    m_id,
                    self.anchor_basis,
                    n_critic_bands=2,
                    anchored=self.anchored,
                    objective=self.objective,
                    regularizer=self.regularizer,
                    ema_decay=self.ema_decay,
                    context_weight=self.context_weight,
                    protocol_signature=self.protocol_signature,
                    seed=seed + 10 + b * 2 + peer_idx,
                )
                h1.context_mask = ctx_mask.copy()
                self.holons[hid] = h1
                self.net.place_initial(hid, m_id)
                root.register_child(hid, centroid)
                self.dht.register(hid, centroid)

                for sub_idx, sub_sl in enumerate([(sl[0], mid), (mid, sl[1])]):
                    sub_m = 1 + ((m_id + sub_idx) % (self.net.n_machines - 1))
                    shid = f"H2_band{b}_p{peer_idx}_s{sub_idx}"
                    h2 = FractalHolon(
                        shid,
                        2,
                        self.dim,
                        sub_sl,
                        sub_m,
                        self.anchor_basis,
                        n_critic_bands=1,
                        anchored=self.anchored,
                        objective=self.objective,
                        regularizer=self.regularizer,
                        ema_decay=self.ema_decay,
                        context_weight=self.context_weight,
                        protocol_signature=self.protocol_signature,
                        seed=seed + 100 + b * 4 + peer_idx * 2 + sub_idx,
                    )
                    h2.context_mask = ctx_mask.copy()
                    self.holons[shid] = h2
                    self.net.place_initial(shid, sub_m)

                    sub_cent = np.zeros(self.dim)
                    sub_cent[sub_sl[0]:sub_sl[1]] = 1.0
                    h1.register_child(shid, sub_cent)
                    self.dht.register(shid, sub_cent)

    def _call_peer(self, holon_id: str, s_in: np.ndarray) -> Tuple[np.ndarray, float]:
        if holon_id == self.byzantine_child:
            s_noise = s_in + self._rng.normal(0, 0.9, size=self.dim)
            return s_noise, 0.05
        s_out, disagreement, _ = self.holons[holon_id].forward_local(s_in)
        return s_out, disagreement

    def _rank_peers(
        self,
        parent: FractalHolon,
        query_vec: np.ndarray,
        s_state: Optional[np.ndarray] = None,
        top_k: int = 2,
    ) -> List[str]:
        """Rank candidate peers using BilinearIntentRouter ([z, m, z*m, prev_route]) + DHT + BGP."""
        routed_q = parent.intent_router.route(s_state, query_vec) if s_state is not None else query_vec
        candidates = list(parent.children.keys())
        ranked = self.dht.lookup(routed_q, candidates=candidates, top_k=min(4, len(candidates)))
        ranked.sort(
            key=lambda cid: (
                cosine_sim(routed_q, parent.children[cid]["centroid"])
                * parent.children[cid]["reputation"]
            ),
            reverse=True,
        )
        return ranked[:top_k]

    def _select_peer(
        self,
        parent: FractalHolon,
        query_vec: np.ndarray,
        s_state: Optional[np.ndarray] = None,
    ) -> str:
        return self._rank_peers(parent, query_vec, s_state=s_state, top_k=1)[0]

    def infer_blind(
        self,
        s_in: np.ndarray,
        tau_stop: float = 0.25,
        tau_refract: float = 0.14,
        max_depth: int = 2,
        guarded: bool = False,
        guard_disagree_threshold: float = 0.08,
        guard_rep_threshold: float = 0.90,
        multi_band_epistemic_tau: Optional[float] = None,
        min_second_band_surprise: float = 0.05,
    ) -> dict:
        """
        Oracle-free inference: decides early-exit and refraction bands solely from
        epistemic disagreement, protocol-port drift consistency, and the learned Surprise Critic.

        When `guarded=True` (Guarded Refraction, distilled from INTACT-JEPA's Guarded A),
        evaluates the Direct top-1 peer as guaranteed reference and verifies 1 local backup peer
        only if top-1 has high epistemic disagreement or borderline BGP reputation.
        """
        total_rtt_ms = 0.0
        nodes_visited = 0
        max_level_reached = 0
        guarded_checks = 0
        guarded_switches = 0

        root = self.holons["H0_root"]
        s_curr, root_disagree, raw_root = root.forward_local(s_in)
        nodes_visited += 1

        # Port consistency check detects unanchored representation drift without an oracle
        port_drift = float(np.sum((s_curr - raw_root) ** 2))
        pred_band_e = root.predict_band_surprise(s_in)
        total_epistemic = float(np.sum(pred_band_e)) + 0.5 * root_disagree + 1.5 * port_drift

        if total_epistemic <= tau_stop or max_depth == 0:
            return {
                "s_pred": s_curr,
                "s_root": s_curr,
                "epistemic_energy": total_epistemic,
                "pred_band_e": pred_band_e,
                "active_bands": [],
                "chosen_peers": [],
                "nodes_visited": nodes_visited,
                "max_level": 0,
                "rtt_ms": total_rtt_ms,
                "early_exit": True,
                "guarded_checks": guarded_checks,
                "guarded_switches": guarded_switches,
            }

        # Select only bands whose learned Surprise Critic exceeds threshold (or all if port drifted)
        active_bands = [b for b in range(self.n_bands) if pred_band_e[b] > tau_refract or port_drift > 0.2]
        if (
            multi_band_epistemic_tau is not None
            and total_epistemic >= multi_band_epistemic_tau
            and len(active_bands) < min(2, self.n_bands)
        ):
            for b in np.argsort(pred_band_e)[::-1][:2]:
                b_idx = int(b)
                if b_idx not in active_bands and float(pred_band_e[b_idx]) >= min_second_band_surprise:
                    active_bands.append(b_idx)
            active_bands.sort()
        if not active_bands:
            return {
                "s_pred": s_curr,
                "s_root": s_curr,
                "epistemic_energy": total_epistemic,
                "pred_band_e": pred_band_e,
                "active_bands": [],
                "chosen_peers": [],
                "nodes_visited": nodes_visited,
                "max_level": 0,
                "rtt_ms": total_rtt_ms,
                "early_exit": True,
                "guarded_checks": guarded_checks,
                "guarded_switches": guarded_switches,
            }

        stage1_rtts: List[float] = []
        stage2_rtts: List[float] = []
        s_refined = s_curr.copy()
        chosen_peers: List[Tuple[int, str, int]] = []

        for b in active_bands:
            s_b, e_b = self.prism.slices[b]
            b_vec = np.zeros(self.dim)
            # Non-negative spectral amplitude profile for band routing
            b_vec[s_b:e_b] = np.abs(s_curr[s_b:e_b]) + 0.1

            ranked_ids = self._rank_peers(root, b_vec, s_state=s_curr, top_k=4)
            chosen_id = ranked_ids[0]
            child = self.holons[chosen_id]
            rtt, chosen_machine = self.net.min_rtt(root.machine_id, chosen_id)
            stage1_rtts.append(rtt)
            nodes_visited += 1
            max_level_reached = max(max_level_reached, 1)

            s_child, child_disagree = self._call_peer(chosen_id, s_curr)
            sl = child.band_slice
            assert sl is not None
            rep = root.children[chosen_id]["reputation"]
            out_norm = float(np.linalg.norm(s_child[sl[0]:sl[1]]))

            # Guarded Refraction: keep Direct top-1 as reference, verify 1 local backup in same band only if uncertain
            if (
                guarded
                and (
                    child_disagree > guard_disagree_threshold
                    or rep < guard_rep_threshold
                    or out_norm >= 8.0
                )
            ):
                alt_id = next(
                    (cid for cid in ranked_ids[1:] if self.holons[cid].band_slice == sl),
                    None,
                )
                if alt_id is not None:
                    alt_child = self.holons[alt_id]
                    guarded_checks += 1
                    alt_rtt, alt_machine = self.net.min_rtt(root.machine_id, alt_id)
                    stage1_rtts.append(alt_rtt)
                    nodes_visited += 1
                    s_alt, alt_disagree = self._call_peer(alt_id, s_curr)
                    alt_rep = root.children[alt_id]["reputation"]
                    alt_norm = float(np.linalg.norm(s_alt[sl[0]:sl[1]]))

                    def _guard_risk(disagree: float, r: float, norm_v: float) -> float:
                        return disagree + max(0.0, 1.0 - r) + (5.0 if norm_v >= 8.0 else 0.0)

                    if _guard_risk(alt_disagree, alt_rep, alt_norm) < _guard_risk(child_disagree, rep, out_norm):
                        chosen_id = alt_id
                        child = alt_child
                        chosen_machine = alt_machine
                        s_child = s_alt
                        child_disagree = alt_disagree
                        rep = alt_rep
                        out_norm = alt_norm
                        guarded_switches += 1

            chosen_peers.append((b, chosen_id, chosen_machine))

            # Accept child prediction only if peer has healthy reputation and bounded output
            if rep >= 0.25 and out_norm < 8.0:
                s_refined[sl[0]:sl[1]] = s_child[sl[0]:sl[1]]

            # Level 2 refraction driven by child's epistemic uncertainty (no oracle!)
            child_surprise = child.predict_band_surprise(s_curr)
            if max_depth >= 2 and (child_disagree > 0.05 or float(np.sum(child_surprise)) > tau_refract * 1.4) and child.children:
                for sub_idx, scid in enumerate(list(child.children.keys())):
                    sub_h = self.holons[scid]
                    ssl = sub_h.band_slice
                    assert ssl is not None
                    if sub_idx < len(child_surprise) and child_surprise[sub_idx] <= tau_refract * 0.7 and child_disagree <= 0.05:
                        continue
                    s_rtt, _ = self.net.min_rtt(chosen_machine, scid)
                    stage2_rtts.append(s_rtt)
                    nodes_visited += 1
                    max_level_reached = 2

                    s_sub, _ = self._call_peer(scid, s_refined)
                    sub_rep = child.children[scid]["reputation"]
                    if sub_rep >= 0.45 and np.linalg.norm(s_sub[ssl[0]:ssl[1]]) < 8.0:
                        s_refined[ssl[0]:ssl[1]] = s_sub[ssl[0]:ssl[1]]

        if stage1_rtts:
            total_rtt_ms += max(stage1_rtts)
        if stage2_rtts:
            total_rtt_ms += max(stage2_rtts)

        return {
            "s_pred": s_refined,
            "s_root": s_curr,
            "epistemic_energy": total_epistemic,
            "pred_band_e": pred_band_e,
            "active_bands": active_bands,
            "chosen_peers": chosen_peers,
            "nodes_visited": nodes_visited,
            "max_level": max_level_reached,
            "rtt_ms": total_rtt_ms,
            "early_exit": False,
            "guarded_checks": guarded_checks,
            "guarded_switches": guarded_switches,
        }

    def run_canary_probe(self) -> None:
        """
        Periodically spot-check peers using cached verified observations (s_in, s_true)
        where the target peer's band is excited, isolating Byzantine/noisy nodes.
        """
        if not self.canary_cache:
            return
        root = self.holons["H0_root"]
        peer_ids = list(root.children.keys())
        target_id = peer_ids[self._canary_cursor % len(peer_ids)]
        self._canary_cursor += 1

        sl = self.holons[target_id].band_slice
        assert sl is not None
        # Pick a cached sample that actually has excitation in target_id's band
        matching = [
            (x, y) for (x, y) in self.canary_cache
            if float(np.sum((y[sl[0]:sl[1]] - x[sl[0]:sl[1]]) ** 2)) > 0.1
        ]
        if not matching:
            return
        s_in, s_true = matching[int(self._rng.integers(0, len(matching)))]
        s_curr, _, _ = root.forward_local(s_in)

        s_child, _ = self._call_peer(target_id, s_curr)
        e_before = float(np.sum((s_true[sl[0]:sl[1]] - s_curr[sl[0]:sl[1]]) ** 2))
        e_after = float(np.sum((s_true[sl[0]:sl[1]] - s_child[sl[0]:sl[1]]) ** 2))
        delta_e = e_before - e_after

        b_vec = np.zeros(self.dim)
        b_vec[sl[0]:sl[1]] = np.abs(s_curr[sl[0]:sl[1]]) + 0.1
        root.update_bgp_route(target_id, b_vec, delta_e)

    def observe(
        self,
        s_in: np.ndarray,
        s_true: np.ndarray,
        tau_stop: float = 0.25,
        tau_refract: float = 0.14,
        enable_hebbian_migration: bool = True,
    ) -> dict:
        """
        Post-hoc JEPA observation step:
        1. Runs blind inference first (or observes actual residual bands).
        2. Updates root locally and trains root's Surprise Critic on actual band residuals.
        3. Updates active (or high-residual) specialist holons strictly locally, updates BGP,
           and triggers Hebbian migration + Canary Probes.
        """
        # Save into canary cache for future Byzantine spot-checks
        if len(self.canary_cache) >= self.canary_cap:
            self.canary_cache.pop(0)
        self.canary_cache.append((s_in.copy(), s_true.copy()))

        blind = self.infer_blind(s_in, tau_stop=tau_stop, tau_refract=tau_refract)
        root = self.holons["H0_root"]

        # 1) Root learns macro dynamics locally
        macro_target = s_in.copy()
        ms, me = self.macro_slice
        macro_target[ms:me] = s_true[ms:me]
        root.local_learn(s_in, macro_target)

        s_curr, _, _ = root.forward_local(s_in)
        # Slow EMA teacher output stabilizes downstream specialist training (360-JEPA cascade)
        s_curr_ema = root.forward_teacher(s_in)
        residual = s_true - s_curr
        actual_band_e = np.array([
            float(np.sum(residual[s:e] ** 2)) for (s, e) in self.prism.slices
        ])
        root.update_surprise_critic(s_in, actual_band_e)

        # 2) Train specialist bands where residual surprise actually occurred
        for b in range(self.n_bands):
            if actual_band_e[b] <= 0.05:
                continue
            s_b, e_b = self.prism.slices[b]
            b_vec = np.zeros(self.dim)
            b_vec[s_b:e_b] = np.abs(s_curr_ema[s_b:e_b]) + 0.1

            chosen_id = self._select_peer(root, b_vec, s_state=s_curr_ema)
            child = self.holons[chosen_id]
            _, chosen_machine = self.net.min_rtt(root.machine_id, chosen_id)
            sl = child.band_slice
            assert sl is not None

            if chosen_id != self.byzantine_child:
                child_target = s_curr_ema.copy()
                child_target[sl[0]:sl[1]] = s_true[sl[0]:sl[1]]
                child.local_learn(s_curr_ema, child_target)

            s_child, _ = self._call_peer(chosen_id, s_curr_ema)
            s_child_ema = child.forward_teacher(s_curr_ema) if chosen_id != self.byzantine_child else s_child
            e_before = float(np.sum((s_true[sl[0]:sl[1]] - s_curr_ema[sl[0]:sl[1]]) ** 2))
            e_after = float(np.sum((s_true[sl[0]:sl[1]] - s_child[sl[0]:sl[1]]) ** 2))
            delta_e = e_before - e_after
            root.update_bgp_route(chosen_id, b_vec, delta_e)

            if delta_e > 0:
                # Train BilinearIntentRouter locally toward detached winning peer centroid (stop-grad)
                root.intent_router.learn(
                    s_curr_ema, b_vec, root.children[chosen_id]["centroid"].copy()
                )
                if enable_hebbian_migration:
                    self.net.record_hebbian_use(root.machine_id, chosen_id, delta_e)

            # Sub-holon surprise critic + local update fed by slow EMA teacher of H1 (when warmed up)
            s_handoff = s_child_ema if child.local_updates >= 20 else s_child
            sub_res = s_true[sl[0]:sl[1]] - s_handoff[sl[0]:sl[1]]
            sub_actual = np.array([
                float(np.sum((s_true[self.holons[scid].band_slice[0]:self.holons[scid].band_slice[1]]
                              - s_handoff[self.holons[scid].band_slice[0]:self.holons[scid].band_slice[1]]) ** 2))
                for scid in child.children.keys()
            ])
            if chosen_id != self.byzantine_child:
                child.update_surprise_critic(s_curr_ema, sub_actual)

            if float(np.sum(sub_res ** 2)) > 0.08:
                for scid in list(child.children.keys()):
                    sub_h = self.holons[scid]
                    ssl = sub_h.band_slice
                    assert ssl is not None
                    if chosen_id != self.byzantine_child:
                        sub_target = s_handoff.copy()
                        sub_target[ssl[0]:ssl[1]] = s_true[ssl[0]:ssl[1]]
                        sub_h.local_learn(s_handoff, sub_target, lr_core=0.005, replay_steps=2)
                    s_sub, _ = self._call_peer(scid, s_handoff)
                    eb = float(np.sum((s_true[ssl[0]:ssl[1]] - s_handoff[ssl[0]:ssl[1]]) ** 2))
                    ea = float(np.sum((s_true[ssl[0]:ssl[1]] - s_sub[ssl[0]:ssl[1]]) ** 2))
                    de = eb - ea
                    child.update_bgp_route(scid, b_vec, de)
                    if de > 0 and enable_hebbian_migration:
                        self.net.record_hebbian_use(chosen_machine, scid, de)

        # Periodic canary spot-check against Byzantine peers
        if self._rng.random() < 0.25:
            self.run_canary_probe()

        energy_root = float(np.sum((s_true - blind["s_root"]) ** 2))
        energy_final = float(np.sum((s_true - blind["s_pred"]) ** 2))
        blind["energy_root"] = energy_root
        blind["energy"] = energy_final
        return blind

    def infer(
        self,
        s_in: np.ndarray,
        s_true: Optional[np.ndarray] = None,
        tau_stop: float = 0.25,
        tau_refract: float = 0.14,
        max_depth: int = 2,
        train_local: bool = False,
        enable_hebbian_migration: bool = True,
        guarded: bool = False,
        multi_band_epistemic_tau: Optional[float] = None,
        min_second_band_surprise: float = 0.05,
    ) -> dict:
        """
        Unified entrypoint:
        - If train_local=True and s_true is provided, runs `observe(s_in, s_true)`.
        - If train_local=False, runs STRICTLY BLIND `infer_blind(s_in)` (never peeking at s_true),
          and only computes evaluation MSE afterward if `s_true` was supplied for scoring.
        """
        if train_local and s_true is not None:
            return self.observe(
                s_in,
                s_true,
                tau_stop=tau_stop,
                tau_refract=tau_refract,
                enable_hebbian_migration=enable_hebbian_migration,
            )

        res = self.infer_blind(
            s_in,
            tau_stop=tau_stop,
            tau_refract=tau_refract,
            max_depth=max_depth,
            guarded=guarded,
            multi_band_epistemic_tau=multi_band_epistemic_tau,
            min_second_band_surprise=min_second_band_surprise,
        )
        if s_true is not None:
            res["energy_root"] = float(np.sum((s_true - res["s_root"]) ** 2))
            res["energy"] = float(np.sum((s_true - res["s_pred"]) ** 2))
        return res


def _apply_band_physics(
    s_in: np.ndarray,
    s_true: np.ndarray,
    band_idx: int,
    sl: Tuple[int, int],
    macro_slice: Tuple[int, int],
    rng: np.random.Generator,
    high_freq: bool = False,
) -> None:
    """Consistent domain-specific physics per band (each band owns a distinct specialization)."""
    s1, e1 = sl
    ms, me = macro_slice
    s_in[s1:e1] = rng.normal(0, 0.80, size=(e1 - s1))
    macro_ctx = 0.20 * float(np.mean(s_in[ms:me]))

    if band_idx % 2 == 0:
        base = 0.9 * np.tanh(1.6 * s_in[s1:e1])
    else:
        base = 0.85 * np.tanh(1.4 * np.roll(s_in[s1:e1], 1)) + macro_ctx

    if high_freq:
        # Extra fine-scale sub-band harmonic for complex queries (resolved at Level 2)
        mid = (s1 + e1) // 2
        base_fine = np.zeros_like(base)
        base_fine[mid - s1:] = 0.50 * np.sin(1.4 * s_in[mid:e1])
        base = base + base_fine

    s_true[s1:e1] = s_in[s1:e1] + base


def generate_sample(
    rng: np.random.Generator,
    dim: int,
    macro_slice: Tuple[int, int],
    prism: SpectralPrism,
    complexity: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate realistic multi-scale state pairs (s_in, s_true) where input regimes
    physically distinguish simple vs medium vs complex without leaking s_true:
      - 'simple': macro regime active, specialist bands quiescent.
      - 'medium': macro + 1 excited specialist band with consistent band physics.
      - 'complex': macro + 2 excited specialist bands + fine sub-band harmonic.
    """
    ms, me = macro_slice
    s_in = np.zeros(dim)
    s_in[ms:me] = rng.normal(0, 0.5, size=(me - ms))
    for s_b, e_b in prism.slices:
        s_in[s_b:e_b] = rng.normal(0, 0.05, size=(e_b - s_b))

    s_true = s_in.copy()
    s_true[ms:me] = s_in[ms:me] + 0.6 * np.tanh(np.roll(s_in[ms:me], 1))

    if complexity == "medium":
        b1 = int(rng.integers(0, prism.n_bands))
        _apply_band_physics(s_in, s_true, b1, prism.slices[b1], macro_slice, rng, high_freq=False)

    elif complexity == "complex":
        b1, b2 = rng.choice(prism.n_bands, size=2, replace=False)
        _apply_band_physics(s_in, s_true, int(b1), prism.slices[int(b1)], macro_slice, rng, high_freq=True)
        _apply_band_physics(s_in, s_true, int(b2), prism.slices[int(b2)], macro_slice, rng, high_freq=True)

    return s_in, s_true
