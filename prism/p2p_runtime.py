"""Asynchronous P2P runtime for PRISM with parallel branch refraction, timeouts, and live holon migration."""

from __future__ import annotations

import asyncio
import time
from typing import Dict, List, Optional, Tuple
import numpy as np

from prism.engine import FractalJEPANetwork
from prism.holon import FractalHolon


class MachineNode:
    """Independent physical peer node hosting local holon replicas and handling async RPCs."""

    def __init__(
        self,
        machine_id: int,
        anchor_basis: np.ndarray,
        expected_signature: str = "",
        straggler_delay_s: float = 0.0,
    ):
        self.machine_id = machine_id
        self.anchor_basis = anchor_basis
        self.expected_signature = expected_signature
        self.straggler_delay_s = straggler_delay_s
        self.hosted_holons: Dict[str, FractalHolon] = {}
        self.rpc_count = 0

    def install_replica(self, holon: FractalHolon) -> None:
        clone = FractalHolon(
            holon_id=holon.holon_id,
            level=holon.level,
            dim=holon.dim,
            band_slice=holon.band_slice,
            machine_id=self.machine_id,
            anchor_basis=self.anchor_basis,
            n_critic_bands=holon.n_critic_bands,
            anchored=holon.anchored,
            objective=holon.objective,
            regularizer=holon.regularizer,
            ema_decay=holon.ema_decay,
            context_weight=holon.context_weight,
            protocol_signature=holon.protocol_signature,
            seed=0,
        )
        clone.import_weights(holon.export_weights(), expected_signature=self.expected_signature or None)
        self.hosted_holons[holon.holon_id] = clone

    def install_from_blob(self, blob: dict, n_critic_bands: int = 2, anchored: bool = True) -> None:
        clone = FractalHolon(
            holon_id=blob["holon_id"],
            level=blob["level"],
            dim=blob["dim"],
            band_slice=blob["band_slice"],
            machine_id=self.machine_id,
            anchor_basis=self.anchor_basis,
            n_critic_bands=n_critic_bands,
            anchored=anchored,
            objective=blob.get("objective", "continuous_l1"),
            regularizer=blob.get("regularizer", "sigreg"),
            protocol_signature=blob.get("protocol_signature", ""),
            seed=0,
        )
        clone.import_weights(blob, expected_signature=self.expected_signature or None)
        self.hosted_holons[blob["holon_id"]] = clone

    async def handle_infer(
        self,
        holon_id: str,
        s_in: np.ndarray,
        rtt_ms: float,
        byzantine_id: Optional[str] = None,
    ) -> Tuple[np.ndarray, float, np.ndarray]:
        self.rpc_count += 1
        delay_s = (rtt_ms / 1000.0) + self.straggler_delay_s
        if delay_s > 0:
            await asyncio.sleep(delay_s)
        if holon_id == byzantine_id:
            rng = np.random.default_rng()
            return s_in + rng.normal(0, 0.9, size=s_in.shape), 0.05, np.zeros(1)
        holon = self.hosted_holons[holon_id]
        s_out, disagree, _ = holon.forward_local(s_in)
        surprise = holon.predict_band_surprise(s_in)
        return s_out, disagree, surprise


class AsyncPrismMesh:
    """
    Async P2P execution layer wrapping a FractalJEPANetwork:
      - Isolates weights per MachineNode (no shared tensor references across nodes)
      - Executes refracted prism branches concurrently with stage timeouts
      - Supports live serialized holon weight migration on Hebbian co-activation
    """

    def __init__(
        self,
        network: FractalJEPANetwork,
        rtt_scale: float = 0.05,
        straggler_machine: Optional[int] = None,
        straggler_delay_s: float = 0.15,
        online_evac: bool = False,
        evac_timeout_streak: int = 1,
        evac_cooldown_queries: int = 5,
    ):
        self.net_model = network
        self.rtt_scale = rtt_scale
        self.online_evac = online_evac
        self.evac_timeout_streak = max(1, int(evac_timeout_streak))
        self.evac_cooldown_queries = max(0, int(evac_cooldown_queries))
        self.query_clock = 0
        self.holon_timeout_streak: Dict[Tuple[int, str], int] = {}
        self.machine_timeout_events: Dict[int, int] = {
            m: 0 for m in range(network.net.n_machines)
        }
        self.holon_last_migrated_query: Dict[str, int] = {}
        self.online_migration_wall_ms = 0.0
        self.online_migration_events: List[dict] = []

        self.nodes: Dict[int, MachineNode] = {}
        for m_id in range(network.net.n_machines):
            extra = straggler_delay_s if m_id == straggler_machine else 0.0
            self.nodes[m_id] = MachineNode(
                m_id,
                network.anchor_basis,
                expected_signature=network.protocol_signature,
                straggler_delay_s=extra,
            )

        for hid, holon in network.holons.items():
            for m_id in network.net.replicas[hid]:
                self.nodes[m_id].install_replica(holon)

        self.live_migrations = 0

    def _select_healthy_evacuation_peer(self, avoid_machine: int, caller_machine: int) -> int:
        """Select a non-root peer other than `avoid_machine` using only observed timeout counts and RTT."""
        root_m = self.net_model.holons["H0_root"].machine_id
        candidates = [
            m for m in range(self.net_model.net.n_machines)
            if m not in (root_m, avoid_machine)
        ]
        if not candidates:
            return root_m
        candidates.sort(
            key=lambda m: (
                self.machine_timeout_events.get(m, 0),
                float(self.net_model.net.rtt_matrix[caller_machine, m]),
            )
        )
        return candidates[0]

    async def _observe_rpc_outcome(
        self,
        machine_id: int,
        holon_id: str,
        caller_machine: int,
        timed_out: bool,
    ) -> float:
        """Update per-(machine, holon) timeout streak and evacuate online when hysteresis/cooldown allow."""
        key = (machine_id, holon_id)
        if not timed_out:
            self.holon_timeout_streak[key] = 0
            return 0.0

        self.machine_timeout_events[machine_id] = self.machine_timeout_events.get(machine_id, 0) + 1
        streak = self.holon_timeout_streak.get(key, 0) + 1
        self.holon_timeout_streak[key] = streak

        if not self.online_evac or streak < self.evac_timeout_streak:
            return 0.0
        last_q = self.holon_last_migrated_query.get(holon_id, -10**9)
        if (self.query_clock - last_q) < self.evac_cooldown_queries:
            return 0.0
        if machine_id not in self.net_model.net.replicas.get(holon_id, set()):
            return 0.0

        dest_m = self._select_healthy_evacuation_peer(
            avoid_machine=machine_id,
            caller_machine=caller_machine,
        )
        t_ev0 = time.perf_counter()
        moved = await self.migrate_holon_live(machine_id, dest_m, holon_id, evict_source=True)
        evac_ms = (time.perf_counter() - t_ev0) * 1000.0
        self.online_migration_wall_ms += evac_ms
        self.holon_timeout_streak[key] = 0
        self.holon_last_migrated_query[holon_id] = self.query_clock
        if moved:
            self.online_migration_events.append(
                {
                    "query_clock": self.query_clock,
                    "holon_id": holon_id,
                    "from_machine": machine_id,
                    "to_machine": dest_m,
                    "migration_ms": evac_ms,
                }
            )
        return evac_ms

    async def migrate_holon_live(
        self,
        from_machine: int,
        to_machine: int,
        holon_id: str,
        evict_source: bool = False,
    ) -> bool:
        """Serialize holon weights on source node and replicate (or evacuate) onto target node asynchronously."""
        if holon_id in self.nodes[to_machine].hosted_holons:
            if evict_source and from_machine != to_machine:
                self.nodes[from_machine].hosted_holons.pop(holon_id, None)
                self.net_model.net.replicas[holon_id].discard(from_machine)
                if self.net_model.holons[holon_id].machine_id == from_machine:
                    self.net_model.holons[holon_id].machine_id = to_machine
            return False
        src_holon = self.nodes[from_machine].hosted_holons[holon_id]
        blob = src_holon.export_weights()
        rtt_ms = float(self.net_model.net.rtt_matrix[from_machine, to_machine]) * self.rtt_scale
        await asyncio.sleep(rtt_ms / 1000.0)
        self.nodes[to_machine].install_from_blob(
            blob,
            n_critic_bands=src_holon.n_critic_bands,
            anchored=src_holon.anchored,
        )
        self.net_model.net.replicas[holon_id].add(to_machine)
        if evict_source and from_machine != to_machine:
            self.nodes[from_machine].hosted_holons.pop(holon_id, None)
            self.net_model.net.replicas[holon_id].discard(from_machine)
            if self.net_model.holons[holon_id].machine_id == from_machine:
                self.net_model.holons[holon_id].machine_id = to_machine
        self.live_migrations += 1
        return True

    async def infer_async(
        self,
        s_in: np.ndarray,
        tau_stop: float = 0.25,
        tau_refract: float = 0.14,
        stage_timeout_s: float = 0.08,
    ) -> dict:
        """
        Asynchronous blind refraction:
        Fires all high-surprise bands concurrently via asyncio tasks with straggler timeouts.
        """
        self.query_clock += 1
        t0 = time.perf_counter()
        root_node = self.nodes[self.net_model.holons["H0_root"].machine_id]
        root = root_node.hosted_holons["H0_root"]

        s_curr, root_disagree, raw_root = root.forward_local(s_in)
        port_drift = float(np.sum((s_curr - raw_root) ** 2))
        pred_band_e = root.predict_band_surprise(s_in)
        total_epistemic = float(np.sum(pred_band_e)) + 0.5 * root_disagree + 1.5 * port_drift

        if total_epistemic <= tau_stop:
            return {
                "s_pred": s_curr,
                "early_exit": True,
                "nodes_visited": 1,
                "timed_out_branches": 0,
                "timeouts_l1": 0,
                "timeouts_l2": 0,
                "rejected_patches_l1": 0,
                "rejected_patches_l2": 0,
                "rejected_patches": 0,
                "timeout_affected": False,
                "online_migrations_triggered": 0,
                "online_migration_ms": 0.0,
                "wall_ms": (time.perf_counter() - t0) * 1000.0,
            }

        active_bands = [b for b in range(self.net_model.n_bands) if pred_band_e[b] > tau_refract]
        if not active_bands:
            return {
                "s_pred": s_curr,
                "early_exit": True,
                "nodes_visited": 1,
                "timed_out_branches": 0,
                "timeouts_l1": 0,
                "timeouts_l2": 0,
                "rejected_patches_l1": 0,
                "rejected_patches_l2": 0,
                "rejected_patches": 0,
                "timeout_affected": False,
                "online_migrations_triggered": 0,
                "online_migration_ms": 0.0,
                "wall_ms": (time.perf_counter() - t0) * 1000.0,
            }

        rpc_outcomes: List[Tuple[int, str, int, bool]] = []

        async def _query_branch(
            band_idx: int,
        ) -> Tuple[int, Optional[Tuple[int, int]], Optional[np.ndarray], int, int, int, int]:
            s_b, e_b = self.net_model.prism.slices[band_idx]
            b_vec = np.zeros(self.net_model.dim)
            b_vec[s_b:e_b] = np.abs(s_curr[s_b:e_b]) + 0.1
            chosen_id = self.net_model._select_peer(root, b_vec, s_state=s_curr)
            rtt_ms, target_m = self.net_model.net.min_rtt(root_node.machine_id, chosen_id)
            scaled_rtt = rtt_ms * self.rtt_scale

            target_node = self.nodes[target_m]
            try:
                s_child, child_disagree, child_surprise = await asyncio.wait_for(
                    target_node.handle_infer(
                        chosen_id,
                        s_curr,
                        rtt_ms=scaled_rtt,
                        byzantine_id=self.net_model.byzantine_child,
                    ),
                    timeout=stage_timeout_s,
                )
                rpc_outcomes.append((target_m, chosen_id, root_node.machine_id, False))
            except asyncio.TimeoutError:
                rpc_outcomes.append((target_m, chosen_id, root_node.machine_id, True))
                return band_idx, None, None, 1, 0, 0, 0

            sl = self.net_model.holons[chosen_id].band_slice
            assert sl is not None
            rep = root.children[chosen_id]["reputation"]
            if rep < 0.25 or np.linalg.norm(s_child[sl[0]:sl[1]]) >= 8.0:
                return band_idx, sl, None, 0, 0, 1, 0

            # Optional Level 2 parallel sub-refraction
            t_l2 = 0
            r_l2 = 0
            child_holon = target_node.hosted_holons[chosen_id]
            if (child_disagree > 0.04 or float(np.sum(child_surprise)) > tau_refract * 0.6) and child_holon.children:
                sub_tasks = []
                sub_slices = []
                for scid in list(child_holon.children.keys()):
                    srtt, sm = self.net_model.net.min_rtt(target_m, scid)
                    sub_slices.append((scid, sm, self.net_model.holons[scid].band_slice))
                    sub_tasks.append(
                        asyncio.wait_for(
                            self.nodes[sm].handle_infer(
                                scid,
                                s_child,
                                rtt_ms=srtt * self.rtt_scale,
                                byzantine_id=self.net_model.byzantine_child,
                            ),
                            timeout=stage_timeout_s,
                        )
                    )
                sub_results = await asyncio.gather(*sub_tasks, return_exceptions=True)
                for (scid, sm, ssl), res in zip(sub_slices, sub_results):
                    if isinstance(res, asyncio.TimeoutError):
                        t_l2 += 1
                        rpc_outcomes.append((sm, scid, target_m, True))
                        continue
                    rpc_outcomes.append((sm, scid, target_m, False))
                    if isinstance(res, Exception):
                        r_l2 += 1
                        continue
                    s_sub, _, _ = res
                    if ssl is not None and child_holon.children[scid]["reputation"] >= 0.25:
                        s_child[ssl[0]:ssl[1]] = s_sub[ssl[0]:ssl[1]]
                    else:
                        r_l2 += 1

            return band_idx, sl, s_child[sl[0]:sl[1]], 0, t_l2, 0, r_l2

        branch_results = await asyncio.gather(*[_query_branch(b) for b in active_bands])
        migs_before = self.live_migrations
        inband_mig_ms = 0.0
        for m_id, hid, caller_m, timed_out in rpc_outcomes:
            inband_mig_ms += await self._observe_rpc_outcome(m_id, hid, caller_m, timed_out)

        s_refined = s_curr.copy()
        timeouts_l1 = 0
        timeouts_l2 = 0
        rejected_l1 = 0
        rejected_l2 = 0
        responded = 0
        for _, sl, patch, t_l1, t_l2, r_l1, r_l2 in branch_results:
            timeouts_l1 += t_l1
            timeouts_l2 += t_l2
            rejected_l1 += r_l1
            rejected_l2 += r_l2
            if sl is not None and patch is not None:
                responded += 1
                s_refined[sl[0]:sl[1]] = patch

        return {
            "s_pred": s_refined,
            "early_exit": False,
            "nodes_visited": 1 + responded,
            "timed_out_branches": timeouts_l1 + timeouts_l2,
            "timeouts_l1": timeouts_l1,
            "timeouts_l2": timeouts_l2,
            "rejected_patches_l1": rejected_l1,
            "rejected_patches_l2": rejected_l2,
            "rejected_patches": rejected_l1 + rejected_l2,
            "timeout_affected": bool(timeouts_l1 > 0 or timeouts_l2 > 0),
            "online_migrations_triggered": self.live_migrations - migs_before,
            "online_migration_ms": inband_mig_ms,
            "wall_ms": (time.perf_counter() - t0) * 1000.0,
        }
