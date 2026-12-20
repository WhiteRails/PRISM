"""Reproducible PoI simulations for WhiteRails/PRISM#1 (Sections 5.1, 5.2, and 6.2).

Includes:
  1. `simulate_burst_saturation`: exact deterministic reproduction of Table 1 (17.1M tasks).
  2. `simulate_partitioned_queues`: Section 5.2 extension separating queues by
     specialization, region, and local certificate verification cost.
  3. `run_falsification_experiment`: Section 6.2 head-to-head comparison of `random`,
     `latency`, and `poi_section3` across hostile advertisements, node churn, demand
     concentration, and novel tasks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from prism.poi import PoISpecialistSelector


def simulate_burst_saturation(
    activation_delay_s: int,
    total_seconds: int = 600,
    spike_start_s: int = 120,
    spike_end_s: int = 179,
    base_demand: int = 15_000,
    spike_multiplier: int = 10,
    base_capacity: int = 25_000,
    reinforced_capacity: int = 150_000,
    queue_limit: int = 50_000,
) -> dict:
    """
    Deterministic Table 1 saturation simulation (Section 5.1).
    Each 1-second interval processes available work first, queues overflow up to
    `queue_limit`, and drops excess tasks.
    """
    queue = 0
    processed = 0
    dropped = 0
    total_arrived = 0

    for sec in range(total_seconds):
        in_spike = spike_start_s <= sec <= spike_end_s
        demand = base_demand * spike_multiplier if in_spike else base_demand
        total_arrived += demand

        if in_spike and (sec - spike_start_s) >= activation_delay_s:
            cap = reinforced_capacity
        else:
            cap = base_capacity

        available = queue + demand
        done = min(available, cap)
        processed += done
        rem = available - done

        if rem > queue_limit:
            dropped += rem - queue_limit
            queue = queue_limit
        else:
            queue = rem

    # Drain any remaining queued tasks counted as unfinished/dropped if still buffered
    loss_pct = 100.0 * dropped / max(1, total_arrived)
    return {
        "activation_delay_s": activation_delay_s,
        "total_tasks": total_arrived,
        "processed": processed,
        "dropped": dropped,
        "remaining_queue": queue,
        "loss_pct": loss_pct,
    }


@dataclass
class PartitionSpec:
    name: str
    region: str
    base_demand: int
    spike_multiplier: int
    base_capacity: int
    reinforced_capacity: int
    queue_limit: int
    activation_delay_s: int
    verify_cpu_units: float  # local verifier cost multiplier per task


def simulate_partitioned_queues(
    partitions: List[PartitionSpec],
    local_verifier_budget_per_s: float = 250_000.0,
    total_seconds: int = 600,
    spike_start_s: int = 120,
    spike_end_s: int = 179,
) -> Dict[str, dict]:
    """
    Section 5.2 next experiment: separates queues by specialization, region, and
    certificate verification cost, showing localized saturation even when aggregate
    capacity across other specializations is abundant.
    """
    queues = {p.name: 0 for p in partitions}
    processed = {p.name: 0 for p in partitions}
    dropped = {p.name: 0 for p in partitions}
    arrived = {p.name: 0 for p in partitions}

    for sec in range(total_seconds):
        in_spike = spike_start_s <= sec <= spike_end_s
        # Compute per-partition effective capacity bounded by shared verifier budget if needed
        raw_caps = {}
        total_verify_need = 0.0
        for p in partitions:
            demand = p.base_demand * p.spike_multiplier if in_spike else p.base_demand
            arrived[p.name] += demand
            cap = (
                p.reinforced_capacity
                if (in_spike and (sec - spike_start_s) >= p.activation_delay_s)
                else p.base_capacity
            )
            avail = queues[p.name] + demand
            want_done = min(avail, cap)
            raw_caps[p.name] = (avail, want_done, p.verify_cpu_units)
            total_verify_need += want_done * p.verify_cpu_units

        scale = 1.0
        if total_verify_need > local_verifier_budget_per_s and total_verify_need > 0:
            scale = local_verifier_budget_per_s / total_verify_need

        for p in partitions:
            avail, want_done, _ = raw_caps[p.name]
            done = int(want_done * scale)
            processed[p.name] += done
            rem = avail - done
            if rem > p.queue_limit:
                dropped[p.name] += rem - p.queue_limit
                queues[p.name] = p.queue_limit
            else:
                queues[p.name] = rem

    out: Dict[str, dict] = {}
    for p in partitions:
        out[p.name] = {
            "region": p.region,
            "verify_cpu_units": p.verify_cpu_units,
            "total_tasks": arrived[p.name],
            "processed": processed[p.name],
            "dropped": dropped[p.name],
            "loss_pct": 100.0 * dropped[p.name] / max(1, arrived[p.name]),
        }
    return out


# ---------------------------------------------------------------------------
# Section 6.2: Falsification experiment (random vs latency vs PoI Section 3)
# ---------------------------------------------------------------------------


@dataclass
class SimulatedSpecialist:
    key_id: str
    operator_id: str
    hostile: bool
    domain_skill: Dict[str, float]  # domain -> probability of valid proof
    base_latency_ms: float
    advertised_latency_ms: float
    cost: float
    cert_bytes: int
    active: bool = True


def _build_specialist_pool(
    rng: np.random.Generator,
    n_specialists: int,
    domains: List[str],
    hostile_fraction: float,
) -> List[SimulatedSpecialist]:
    pool: List[SimulatedSpecialist] = []
    n_hostile = int(round(n_specialists * hostile_fraction))
    n_honest = n_specialists - n_hostile

    for i in range(n_honest):
        op_id = f"op_honest_{i % max(1, n_honest // 2)}"
        # Specialists excel in 1 primary domain and have modest skill elsewhere
        primary = domains[i % len(domains)]
        skills = {}
        for d in domains:
            if d == primary:
                skills[d] = float(rng.uniform(0.84, 0.98))
            else:
                skills[d] = float(rng.uniform(0.15, 0.40))
        lat = float(rng.uniform(45.0, 210.0))
        pool.append(
            SimulatedSpecialist(
                key_id=f"honest_{i}",
                operator_id=op_id,
                hostile=False,
                domain_skill=skills,
                base_latency_ms=lat,
                advertised_latency_ms=lat,
                cost=float(rng.uniform(0.15, 0.65)),
                cert_bytes=int(rng.integers(8_000, 28_000)),
            )
        )

    # Hostile/Sybil nodes advertise ultra-low latency to game latency-based routers
    for j in range(n_hostile):
        pool.append(
            SimulatedSpecialist(
                key_id=f"hostile_{j}",
                operator_id="op_sybil_attacker",
                hostile=True,
                domain_skill={d: 0.02 for d in domains},  # mostly invalid proofs / drops
                base_latency_ms=float(rng.uniform(15.0, 40.0)),
                advertised_latency_ms=float(rng.uniform(8.0, 20.0)),
                cost=0.05,
                cert_bytes=int(rng.integers(12_000, 32_000)),
            )
        )
    return pool


def run_falsification_experiment(
    policy: str,
    n_tasks: int = 800,
    n_specialists: int = 40,
    hostile_fraction: float = 0.40,
    churn_rate: float = 0.05,
    demand_concentration: float = 0.65,
    novel_task_fraction: float = 0.0,
    deadline_ms: float = 260.0,
    max_cost: float = 1.0,
    hedged_retry: bool = True,
    seed: int = 2026,
) -> dict:
    """
    Section 6.2 falsification benchmark comparing:
      - `random`: uniform random selection from active candidates
      - `latency`: chooses peer with lowest advertised/observed latency
      - `poi_section3`: PoISpecialistSelector (Laplace S + 10% Sybil-capped exploration)
      - `poi_domain_fallback`: PoISpecialistSelector with hierarchical domain fallback prior

    Measures:
      - on_time_verified_success
      - p95_latency_ms
      - bytes_per_success
      - top_operator_share (traffic share of busiest known operator)
    """
    if policy not in ("random", "latency", "poi_section3", "poi_domain_fallback"):
        raise ValueError(f"Unknown policy: {policy}")

    rng = np.random.default_rng(seed)
    domains = ["geometry", "graphs", "algebra", "physics"]
    pool = _build_specialist_pool(rng, n_specialists, domains, hostile_fraction)
    by_id = {s.key_id: s for s in pool}

    selector = PoISpecialistSelector(
        window_size=100,
        explore_rate=0.10,
        use_domain_fallback=(policy == "poi_domain_fallback"),
        seed=seed,
    )
    observed_lat: Dict[str, float] = {s.key_id: s.advertised_latency_ms for s in pool}

    # Demand distribution over domains controlled by demand_concentration
    other_w = (1.0 - demand_concentration) / max(1, len(domains) - 1)
    domain_probs = [demand_concentration] + [other_w] * (len(domains) - 1)

    successes = 0
    total_bytes = 0
    latencies: List[float] = []
    op_hits: Dict[str, int] = {}
    total_queries = 0
    next_newcomer_idx = 0

    for t in range(n_tasks):
        # Periodic node churn: retire one active honest node and admit a newcomer with no history
        if churn_rate > 0 and t > 0 and t % 40 == 0:
            active_honest = [s for s in pool if s.active and not s.hostile]
            n_flip = max(1, int(round(len(active_honest) * churn_rate)))
            for victim in active_honest[:n_flip]:
                victim.active = False
                next_newcomer_idx += 1
                primary = domains[next_newcomer_idx % len(domains)]
                new_s = SimulatedSpecialist(
                    key_id=f"newcomer_{next_newcomer_idx}",
                    operator_id=f"op_new_{next_newcomer_idx % 4}",
                    hostile=False,
                    domain_skill={
                        d: (0.94 if d == primary else 0.25) for d in domains
                    },
                    base_latency_ms=float(rng.uniform(55.0, 140.0)),
                    advertised_latency_ms=float(rng.uniform(55.0, 140.0)),
                    cost=0.30,
                    cert_bytes=14_000,
                    active=True,
                )
                pool.append(new_s)
                by_id[new_s.key_id] = new_s
                observed_lat[new_s.key_id] = new_s.advertised_latency_ms

        is_novel = rng.random() < novel_task_fraction
        domain = str(rng.choice(domains, p=domain_probs))
        difficulty = f"novel_{t // 20}" if is_novel else "standard"

        active_keys = [s.key_id for s in pool if s.active]
        if policy == "random":
            chosen = list(rng.choice(active_keys, size=min(2, len(active_keys)), replace=False))
        elif policy == "latency":
            chosen = sorted(active_keys, key=lambda k: observed_lat[k])[:2]
        else:
            chosen, _ = selector.select(domain, difficulty, active_keys, count=2)

        def _attempt(kid: str, budget_ms: float) -> Tuple[bool, float, int, float]:
            sp = by_id[kid]
            # Novel tasks reduce skill correlation with prior domain history
            p_valid = (0.35 if not sp.hostile else 0.02) if is_novel else sp.domain_skill[domain]
            lat = max(5.0, float(sp.base_latency_ms + rng.normal(0, 12.0)))
            valid = bool(rng.random() < p_valid)
            on_time = lat <= budget_ms
            # Local verifier always rejects invalid proofs (sound verifier V(x,y,p)=1)
            accepted = valid and on_time
            return accepted, min(lat, budget_ms), sp.cert_bytes, sp.cost

        k1 = chosen[0]
        total_queries += 1
        op_hits[by_id[k1].operator_id] = op_hits.get(by_id[k1].operator_id, 0) + 1
        acc1, lat1, b1, c1 = _attempt(k1, deadline_ms)
        total_bytes += b1
        observed_lat[k1] = 0.8 * observed_lat[k1] + 0.2 * lat1
        if policy in ("poi_section3", "poi_domain_fallback"):
            selector.record_outcome(domain, difficulty, k1, acc1, lat1, deadline_ms, c1, max_cost)

        final_acc = acc1
        final_lat = lat1

        # Section 3.2 hedged second attempt sharing remaining budget if first fails/misses
        if not acc1 and hedged_retry and len(chosen) > 1 and (deadline_ms - lat1) > 40.0:
            k2 = chosen[1]
            total_queries += 1
            op_hits[by_id[k2].operator_id] = op_hits.get(by_id[k2].operator_id, 0) + 1
            rem_ms = deadline_ms - lat1
            acc2, lat2, b2, c2 = _attempt(k2, rem_ms)
            total_bytes += b2
            observed_lat[k2] = 0.8 * observed_lat[k2] + 0.2 * lat2
            if policy in ("poi_section3", "poi_domain_fallback"):
                selector.record_outcome(domain, difficulty, k2, acc2, lat2, deadline_ms, c2, max_cost)
            final_acc = acc2
            final_lat = min(deadline_ms, lat1 + lat2)

        if final_acc:
            successes += 1
        latencies.append(final_lat)

    success_rate = successes / max(1, n_tasks)
    p95_lat = float(np.percentile(latencies, 95))
    bytes_per_succ = float(total_bytes / max(1, successes))
    top_op_share = max(op_hits.values()) / max(1, total_queries)

    return {
        "policy": policy,
        "n_tasks": n_tasks,
        "hostile_fraction": hostile_fraction,
        "churn_rate": churn_rate,
        "demand_concentration": demand_concentration,
        "novel_task_fraction": novel_task_fraction,
        "on_time_verified_success": success_rate,
        "p95_latency_ms": p95_lat,
        "bytes_per_success": bytes_per_succ,
        "top_operator_share": top_op_share,
    }
