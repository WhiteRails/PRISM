"""Semantic DHT and simulated physical P2P network with Hebbian migration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

from prism.math_utils import SimHashLSH, l2_normalize


class SemanticDHT:
    """DHT semántica: indexa holones por firma LSH de su centroide y resuelve vecinos cercanos."""

    def __init__(self, lsh: SimHashLSH):
        self.lsh = lsh
        self.registry: Dict[str, Tuple[int, np.ndarray]] = {}

    def register(self, holon_id: str, centroid: np.ndarray) -> None:
        c = l2_normalize(centroid)
        self.registry[holon_id] = (self.lsh.signature(c), c)

    def lookup(
        self,
        query_vec: np.ndarray,
        candidates: Optional[List[str]] = None,
        top_k: int = 3,
    ) -> List[str]:
        q = l2_normalize(query_vec)
        q_sig = self.lsh.signature(q)
        pool = candidates if candidates is not None else list(self.registry.keys())
        scored = []
        for hid in pool:
            if hid not in self.registry:
                continue
            h_sig, h_cent = self.registry[hid]
            h_dist = self.lsh.hamming_dist(q_sig, h_sig)
            cos = float(np.dot(q, h_cent))
            scored.append((h_dist, -cos, hid))
        scored.sort()
        return [hid for _, _, hid in scored[:top_k]]


@dataclass
class PhysicalNetwork:
    """Simula nodos físicos distribuidos con matriz de RTT (ms) y caché Hebbiana de holones."""

    n_machines: int
    rtt_matrix: np.ndarray
    replicas: Dict[str, set] = field(default_factory=dict)
    coactivation_score: Dict[Tuple[int, str], float] = field(default_factory=dict)
    migrations: int = 0

    @classmethod
    def create(cls, n_machines: int = 6, seed: int = 7) -> "PhysicalNetwork":
        rng = np.random.default_rng(seed)
        coords = rng.uniform(0, 100, size=(n_machines, 2))
        rtt = np.zeros((n_machines, n_machines))
        for i in range(n_machines):
            for j in range(n_machines):
                if i == j:
                    rtt[i, j] = 0.2
                else:
                    dist = np.linalg.norm(coords[i] - coords[j])
                    rtt[i, j] = 35.0 + 1.5 * dist
        return cls(n_machines=n_machines, rtt_matrix=rtt)

    def place_initial(self, holon_id: str, machine_id: int) -> None:
        self.replicas.setdefault(holon_id, set()).add(machine_id)

    def min_rtt(self, from_machine: int, holon_id: str) -> Tuple[float, int]:
        machines = self.replicas[holon_id]
        best_m = min(machines, key=lambda m: self.rtt_matrix[from_machine, m])
        return float(self.rtt_matrix[from_machine, best_m]), best_m

    def record_hebbian_use(
        self,
        from_machine: int,
        holon_id: str,
        utility: float,
        migrate_threshold: float = 0.9,
    ) -> bool:
        """Accumulate co-activation utility and replicate hot holons locally."""
        if from_machine in self.replicas[holon_id]:
            return False
        key = (from_machine, holon_id)
        prev = self.coactivation_score.get(key, 0.0)
        score = 0.96 * prev + max(0.0, utility)
        self.coactivation_score[key] = score
        if score >= migrate_threshold:
            self.replicas[holon_id].add(from_machine)
            self.migrations += 1
            return True
        return False
