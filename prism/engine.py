"""Orchestrator for the Fractal JEPA network, conditional refraction, and synthetic dataset."""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np

from prism.holon import FractalHolon, SpectralPrism
from prism.math_utils import SimHashLSH, cosine_sim
from prism.network import PhysicalNetwork, SemanticDHT


class FractalJEPANetwork:
    """Orquesta la jerarquía de holones, el prisma de refracción, la DHT y la red física."""

    def __init__(
        self,
        dim: int = 24,
        n_bands: int = 4,
        band_dim: int = 4,
        anchored: bool = True,
        byzantine_child: Optional[str] = None,
        seed: int = 123,
    ):
        self.dim = dim
        self.n_bands = n_bands
        self.band_dim = band_dim
        self.anchored = anchored
        self.byzantine_child = byzantine_child

        rng = np.random.default_rng(seed)
        self.macro_slice = (0, dim - n_bands * band_dim)
        band_offset = self.macro_slice[1]
        slices = [
            (band_offset + b * band_dim, band_offset + (b + 1) * band_dim)
            for b in range(n_bands)
        ]
        self.prism = SpectralPrism(slices)

        q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
        self.anchor_basis = q[:12]

        self.lsh = SimHashLSH(dim=dim, n_bits=12, seed=seed)
        self.dht = SemanticDHT(self.lsh)
        self.net = PhysicalNetwork.create(n_machines=6, seed=seed)
        self.holons: Dict[str, FractalHolon] = {}

        self._build_hierarchy(seed)

    def _build_hierarchy(self, seed: int) -> None:
        root = FractalHolon(
            "H0_root",
            0,
            self.dim,
            self.macro_slice,
            0,
            self.anchor_basis,
            self.anchored,
            seed,
        )
        self.holons[root.holon_id] = root
        self.net.place_initial(root.holon_id, 0)

        for b in range(self.n_bands):
            sl = self.prism.slices[b]
            centroid = np.zeros(self.dim)
            centroid[sl[0]:sl[1]] = 1.0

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
                    self.anchored,
                    seed + 10 + b * 2 + peer_idx,
                )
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
                        self.anchored,
                        seed + 100 + b * 4 + peer_idx * 2 + sub_idx,
                    )
                    self.holons[shid] = h2
                    self.net.place_initial(shid, sub_m)

                    sub_cent = np.zeros(self.dim)
                    sub_cent[sub_sl[0]:sub_sl[1]] = 1.0
                    h1.register_child(shid, sub_cent)
                    self.dht.register(shid, sub_cent)

    def infer(
        self,
        s_in: np.ndarray,
        s_true: np.ndarray,
        tau_stop: float = 0.25,
        tau_refract: float = 0.12,
        max_depth: int = 2,
        train_local: bool = True,
        enable_hebbian_migration: bool = True,
    ) -> dict:
        total_rtt_ms = 0.0
        nodes_visited = 0
        max_level_reached = 0

        root = self.holons["H0_root"]
        if train_local:
            macro_target = s_in.copy()
            ms, me = self.macro_slice
            macro_target[ms:me] = s_true[ms:me]
            root.local_learn(s_in, macro_target)

        s_curr, _, _ = root.forward_local(s_in)
        nodes_visited += 1

        residual = s_true - s_curr
        energy = float(np.sum(residual ** 2))

        if energy <= tau_stop or max_depth == 0:
            return {
                "s_pred": s_curr,
                "energy_root": energy,
                "energy": energy,
                "nodes_visited": nodes_visited,
                "max_level": 0,
                "rtt_ms": total_rtt_ms,
                "early_exit": True,
            }

        bands = self.prism.split_residual(residual)
        active_branches = [
            (b, b_vec, b_en) for (b, b_vec, b_en) in bands if b_en > tau_refract
        ]

        if not active_branches:
            return {
                "s_pred": s_curr,
                "energy_root": energy,
                "energy": energy,
                "nodes_visited": nodes_visited,
                "max_level": 0,
                "rtt_ms": total_rtt_ms,
                "early_exit": True,
            }

        stage1_rtts = []
        s_refined = s_curr.copy()

        for _, b_vec, _ in active_branches:
            candidates = list(root.children.keys())
            ranked = self.dht.lookup(b_vec, candidates=candidates, top_k=4)
            chosen_id = max(
                ranked,
                key=lambda cid: (
                    cosine_sim(b_vec, root.children[cid]["centroid"])
                    * root.children[cid]["reputation"]
                ),
            )
            child = self.holons[chosen_id]
            rtt, chosen_machine = self.net.min_rtt(root.machine_id, chosen_id)
            stage1_rtts.append(rtt)
            nodes_visited += 1
            max_level_reached = max(max_level_reached, 1)

            sl = child.band_slice
            assert sl is not None
            if chosen_id == self.byzantine_child:
                rng = np.random.default_rng()
                s_child = s_curr + rng.normal(0, 0.9, size=self.dim)
            else:
                if train_local:
                    child_target = s_curr.copy()
                    child_target[sl[0]:sl[1]] = s_true[sl[0]:sl[1]]
                    child.local_learn(s_curr, child_target)
                s_child, _, _ = child.forward_local(s_curr)

            e_before_band = float(np.sum((s_true[sl[0]:sl[1]] - s_curr[sl[0]:sl[1]]) ** 2))
            e_after_band = float(np.sum((s_true[sl[0]:sl[1]] - s_child[sl[0]:sl[1]]) ** 2))
            delta_e = e_before_band - e_after_band

            if train_local:
                root.update_bgp_route(chosen_id, b_vec, delta_e)

            if delta_e > 0:
                s_refined[sl[0]:sl[1]] = s_child[sl[0]:sl[1]]
                if enable_hebbian_migration:
                    self.net.record_hebbian_use(root.machine_id, chosen_id, delta_e)

            sub_res = s_true[sl[0]:sl[1]] - s_refined[sl[0]:sl[1]]
            sub_energy = float(np.sum(sub_res ** 2))
            if max_depth >= 2 and sub_energy > tau_refract * 0.5 and child.children:
                sub_query = np.zeros(self.dim)
                sub_query[sl[0]:sl[1]] = sub_res
                stage2_rtts = []
                for scid in list(child.children.keys()):
                    sub_h = self.holons[scid]
                    ssl = sub_h.band_slice
                    assert ssl is not None
                    part_e = float(
                        np.sum((s_true[ssl[0]:ssl[1]] - s_refined[ssl[0]:ssl[1]]) ** 2)
                    )
                    if part_e <= tau_refract * 0.2:
                        continue
                    s_rtt, _ = self.net.min_rtt(chosen_machine, scid)
                    stage2_rtts.append(s_rtt)
                    nodes_visited += 1
                    max_level_reached = 2

                    if train_local:
                        sub_target = s_refined.copy()
                        sub_target[ssl[0]:ssl[1]] = s_true[ssl[0]:ssl[1]]
                        sub_h.local_learn(s_refined, sub_target)
                    s_sub, _, _ = sub_h.forward_local(s_refined)

                    e_b = float(
                        np.sum((s_true[ssl[0]:ssl[1]] - s_refined[ssl[0]:ssl[1]]) ** 2)
                    )
                    e_a = float(
                        np.sum((s_true[ssl[0]:ssl[1]] - s_sub[ssl[0]:ssl[1]]) ** 2)
                    )
                    d_e = e_b - e_a
                    if train_local:
                        child.update_bgp_route(scid, sub_query, d_e)
                    if d_e > 0:
                        s_refined[ssl[0]:ssl[1]] = s_sub[ssl[0]:ssl[1]]
                        if enable_hebbian_migration:
                            self.net.record_hebbian_use(chosen_machine, scid, d_e)
                if stage2_rtts:
                    total_rtt_ms += max(stage2_rtts)

        if stage1_rtts:
            total_rtt_ms += max(stage1_rtts)

        final_energy = float(np.sum((s_true - s_refined) ** 2))
        return {
            "s_pred": s_refined,
            "energy_root": energy,
            "energy": final_energy,
            "nodes_visited": nodes_visited,
            "max_level": max_level_reached,
            "rtt_ms": total_rtt_ms,
            "early_exit": False,
        }


def generate_sample(
    rng: np.random.Generator,
    dim: int,
    macro_slice: Tuple[int, int],
    prism: SpectralPrism,
    complexity: str,
) -> Tuple[np.ndarray, np.ndarray]:
    s_in = rng.normal(0, 0.5, size=dim)
    s_true = s_in.copy()

    ms, me = macro_slice
    s_true[ms:me] = s_in[ms:me] + 0.6 * np.tanh(np.roll(s_in[ms:me], 1))

    if complexity == "medium":
        b1 = int(rng.integers(0, prism.n_bands))
        s1, e1 = prism.slices[b1]
        s_true[s1:e1] = s_in[s1:e1] + 0.9 * np.sin(1.8 * s_in[s1:e1])

    elif complexity == "complex":
        b1, b2 = rng.choice(prism.n_bands, size=2, replace=False)
        s1, e1 = prism.slices[int(b1)]
        s2, e2 = prism.slices[int(b2)]
        s_true[s1:e1] = s_in[s1:e1] + 0.9 * np.sin(1.8 * s_in[s1:e1])
        s_true[s2:e2] = s_in[s2:e2] + 0.9 * np.cos(2.0 * np.roll(s_in[s2:e2], -1))

    return s_in, s_true
