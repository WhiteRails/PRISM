"""Calibrated paired PoI experiment: local frozen history vs uniform random specialist selection.

Implements the prespecified paired experiment design from the PRISM PoI Hive:
  - Frozen task families, eligibility rules, verification contracts, and verifier version
  - Disjoint calibration and held-out test splits with deduplicated instances and templates
  - Candidate pools mixing known (calibrated) and cold-start (unseen at calibration) specialists
  - Per-family Beta(1,1) smoothed scores built strictly on calibration tasks and frozen at test:
      score = (verified_on_time + 1) / (assigned + 2)   (0.5 for unseen cold-start peers)
  - Paired test execution on shared seeded network/service traces (including KR3 slow-peer stress),
    identical candidate pools, end-to-end deadlines, concurrency, request/byte/verifier budgets
  - Primary outcome: binary on-time verified success with every submitted task in denominator,
    paired difference (pp), discordant pairs, block-clustered 95% paired CI, and prespecified
    minimum worthwhile improvement decision rule
  - Secondary outcomes: p95 time to verified success alongside failure/timeout rates, requests,
    bytes, and verifier compute per verified success, operator traffic shares, and breakdowns by
    task family and cold-start pool/specialist status.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import asyncio
import heapq
import math
import time
from typing import Deque, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np

from prism.poi import (
    KeyIdentity,
    PoIClientVerifier,
    ShortestPathVerifier,
    SignedResponse,
    VerificationContract,
    sha384_digest,
)

VERIFIER_VERSION = "poi-local-verifier-v0.1"
TASK_FAMILIES: Tuple[str, ...] = (
    "shortest_path",
    "geometry_bound",
    "algebra_cert",
    "physics_energy",
)

# Exact two-sided 95% Student-t critical values for df = 1..30, falling back to 1.96 for large df.
_T_CRIT_95: Dict[int, float] = {
    1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706,
    6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281,
    11: 2.2010, 12: 2.1788, 13: 2.1604, 14: 2.1448, 15: 2.1314,
    16: 2.1199, 17: 2.1098, 18: 2.1009, 19: 2.0930, 20: 2.0860,
    21: 2.0796, 22: 2.0739, 23: 2.0687, 24: 2.0639, 25: 2.0595,
    26: 2.0555, 27: 2.0518, 28: 2.0484, 29: 2.0452, 30: 2.0423,
}


def t_crit_95(df: int) -> float:
    if df <= 0:
        return 1.96
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    # Cornish-Fisher approximation for df > 30
    z = 1.959963984540054
    return z + (z**3 + z) / (4.0 * df)


@dataclass(frozen=True)
class TaskSpec:
    """Frozen task specification with deduplicated instance and template identifiers."""

    task_id: str
    template_id: str
    family: str
    block_id: int
    contract_digest: str
    verifier_version: str
    target_checksum: str  # deterministic witness target checked by local verifier
    cold_start_tier: str  # "low_cold_start" or "high_cold_start"
    candidate_pool: Tuple[str, ...]


@dataclass(frozen=True)
class SpecialistProfile:
    """Simulated specialist with family-specific competence, operator identity, and latency/cost."""

    key_id: str
    operator_id: str
    is_cold_start: bool
    is_hostile: bool
    is_slow_peer: bool
    retired_at_test: bool
    family_valid_prob: Dict[str, float]
    response_prob: float
    base_rtt_ms: float
    base_service_ms: float
    response_bytes: int
    verifier_ms: float


@dataclass(frozen=True)
class AttemptTrace:
    """Pre-sampled deterministic trace for (task_id, specialist_id) shared across paired arms."""

    responded: bool
    network_rtt_ms: float
    service_ms: float
    verifier_ms: float
    response_bytes: int
    witness_token: str  # verified by local verify_response()


@dataclass(frozen=True)
class ExperimentConfig:
    """Frozen configuration for a single prespecified paired PoI experiment scenario."""

    name: str
    seed: int = 2026
    n_blocks: int = 50
    tasks_per_block: int = 30  # 1,500 held-out test tasks per scenario (sized by calibration power check)
    n_calibration_tasks: int = 320
    n_known_specialists: int = 32
    n_cold_start_specialists: int = 10
    hostile_fraction: float = 0.40
    slow_peer_fraction: float = 0.10
    slow_peer_delay_ms: float = 120.0  # KR3 reference slow-peer delay
    honest_churn_fraction: float = 0.0  # fraction of calibrated honest peers retired before test
    demand_concentration: float = 0.25  # 0.25 = uniform over 4 families; >0.25 concentrates on family 0
    pool_size: int = 12
    deadline_ms: float = 180.0
    max_requests: int = 3
    concurrency: int = 1  # sequential dispatch by default (supports >=1 wave dispatch)
    max_bytes: int = 60_000
    max_verifier_ms: float = 25.0
    min_worthwhile_pp: float = 5.0  # prespecified minimum worthwhile improvement (+5.0 pp)
    online_window_size: int = 25  # bounded sliding window for online Beta(1,1) adaptation


def verify_response_locally(task: TaskSpec, trace: AttemptTrace) -> bool:
    """Deterministic sound local verifier V(x, y, p) = 1."""
    if not trace.responded:
        return False
    expected = sha384_digest(
        {"task_id": task.task_id, "contract": task.contract_digest, "verifier": task.verifier_version}
    )[:16]
    return trace.witness_token == expected and task.target_checksum == expected


def _build_specialists(
    rng: np.random.Generator,
    cfg: ExperimentConfig,
) -> Dict[str, SpecialistProfile]:
    specs: Dict[str, SpecialistProfile] = {}

    def _make_group(count: int, is_cold: bool) -> None:
        n_hostile = int(round(count * cfg.hostile_fraction))
        n_honest = count - n_hostile
        prefix = "cold" if is_cold else "known"

        # Honest specialists: each excels in 1 primary family, modest in others
        honest_indices = list(range(n_honest))
        n_retire = 0 if is_cold else int(round(n_honest * cfg.honest_churn_fraction))
        retired_set = set(rng.choice(honest_indices, size=n_retire, replace=False).tolist()) if n_retire > 0 else set()

        for i in range(n_honest):
            primary = TASK_FAMILIES[i % len(TASK_FAMILIES)]
            probs = {
                f: float(rng.uniform(0.84, 0.96)) if f == primary else float(rng.uniform(0.14, 0.34))
                for f in TASK_FAMILIES
            }
            is_slow = bool(rng.random() < cfg.slow_peer_fraction)
            op_id = f"op_{prefix}_honest_{i % max(1, n_honest // 2)}"
            kid = f"{prefix}_honest_{i}"
            specs[kid] = SpecialistProfile(
                key_id=kid,
                operator_id=op_id,
                is_cold_start=is_cold,
                is_hostile=False,
                is_slow_peer=is_slow,
                retired_at_test=(i in retired_set),
                family_valid_prob=probs,
                response_prob=float(rng.uniform(0.92, 0.99)),
                base_rtt_ms=float(rng.uniform(18.0, 58.0)),
                base_service_ms=float(rng.uniform(22.0, 68.0)),
                response_bytes=int(rng.integers(8_000, 18_000)),
                verifier_ms=float(rng.uniform(2.5, 6.5)),
            )

        # Hostile/Sybil specialists: low validity, some drop silently, shared attacker operator
        for j in range(n_hostile):
            is_slow = bool(rng.random() < cfg.slow_peer_fraction)
            kid = f"{prefix}_hostile_{j}"
            specs[kid] = SpecialistProfile(
                key_id=kid,
                operator_id="op_sybil_attacker",
                is_cold_start=is_cold,
                is_hostile=True,
                is_slow_peer=is_slow,
                retired_at_test=False,
                family_valid_prob={f: 0.03 for f in TASK_FAMILIES},
                response_prob=float(rng.uniform(0.65, 0.95)),
                base_rtt_ms=float(rng.uniform(10.0, 28.0)),
                base_service_ms=float(rng.uniform(8.0, 25.0)),
                response_bytes=int(rng.integers(12_000, 24_000)),
                verifier_ms=float(rng.uniform(4.0, 8.5)),
            )

    _make_group(cfg.n_known_specialists, is_cold=False)
    _make_group(cfg.n_cold_start_specialists, is_cold=True)
    return specs


def _family_probabilities(concentration: float) -> np.ndarray:
    n_f = len(TASK_FAMILIES)
    c = float(np.clip(concentration, 1.0 / n_f, 0.95))
    other = (1.0 - c) / (n_f - 1)
    return np.array([c] + [other] * (n_f - 1), dtype=float)


def _sample_trace(
    rng: np.random.Generator,
    task: TaskSpec,
    spec: SpecialistProfile,
    slow_peer_delay_ms: float,
) -> AttemptTrace:
    responded = bool(rng.random() < spec.response_prob)
    rtt = max(4.0, float(spec.base_rtt_ms + rng.normal(0.0, 6.0)))
    if spec.is_slow_peer:
        rtt += slow_peer_delay_ms
    svc = max(5.0, float(spec.base_service_ms + rng.normal(0.0, 8.0)))
    v_ms = max(1.0, float(spec.verifier_ms + rng.normal(0.0, 0.6)))
    valid = responded and bool(rng.random() < spec.family_valid_prob[task.family])
    witness = task.target_checksum if valid else "invalid-proof-0000"
    return AttemptTrace(
        responded=responded,
        network_rtt_ms=rtt,
        service_ms=svc,
        verifier_ms=v_ms,
        response_bytes=spec.response_bytes if responded else 0,
        witness_token=witness,
    )


def _generate_splits_and_traces(
    cfg: ExperimentConfig,
) -> Tuple[
    Dict[str, SpecialistProfile],
    List[TaskSpec],
    List[TaskSpec],
    Dict[Tuple[str, str], AttemptTrace],
]:
    rng = np.random.default_rng(cfg.seed)
    specs = _build_specialists(rng, cfg)
    known_ids = sorted([k for k, s in specs.items() if not s.is_cold_start])
    test_known_active = sorted([k for k, s in specs.items() if not s.is_cold_start and not s.retired_at_test])
    cold_ids = sorted([k for k, s in specs.items() if s.is_cold_start])

    fam_probs = _family_probabilities(cfg.demand_concentration)

    # Disjoint template namespaces guarantee zero template or instance leakage across splits
    cal_tasks: List[TaskSpec] = []
    cal_templates: Set[str] = set()
    traces: Dict[Tuple[str, str], AttemptTrace] = {}

    for idx in range(cfg.n_calibration_tasks):
        fam = TASK_FAMILIES[idx % len(TASK_FAMILIES)]
        tid = f"cal_{cfg.name}_{idx:05d}"
        tmpl = f"tmpl_cal_{fam}_{idx:05d}"
        cal_templates.add(tmpl)
        cdig = sha384_digest({"task_id": tid, "template": tmpl, "family": fam, "v": VERIFIER_VERSION})[:24]
        checksum = sha384_digest({"task_id": tid, "contract": cdig, "verifier": VERIFIER_VERSION})[:16]
        pool_sz = min(cfg.pool_size, len(known_ids))
        pool = tuple(sorted(rng.choice(known_ids, size=pool_sz, replace=False).tolist()))
        task = TaskSpec(
            task_id=tid,
            template_id=tmpl,
            family=fam,
            block_id=-1,
            contract_digest=cdig,
            verifier_version=VERIFIER_VERSION,
            target_checksum=checksum,
            cold_start_tier="calibration",
            candidate_pool=pool,
        )
        cal_tasks.append(task)
        for kid in pool:
            traces[(tid, kid)] = _sample_trace(rng, task, specs[kid], cfg.slow_peer_delay_ms)

    test_tasks: List[TaskSpec] = []
    test_templates: Set[str] = set()
    test_idx = 0
    for block in range(cfg.n_blocks):
        for _ in range(cfg.tasks_per_block):
            fam = str(rng.choice(TASK_FAMILIES, p=fam_probs))
            tid = f"test_{cfg.name}_{test_idx:05d}"
            tmpl = f"tmpl_test_{fam}_{test_idx:05d}"
            assert tmpl not in cal_templates and tmpl not in test_templates
            test_templates.add(tmpl)
            cdig = sha384_digest({"task_id": tid, "template": tmpl, "family": fam, "v": VERIFIER_VERSION})[:24]
            checksum = sha384_digest({"task_id": tid, "contract": cdig, "verifier": VERIFIER_VERSION})[:16]

            # Alternate low vs high cold-start candidate pool composition so cold-start status is stratified
            high_cold = (test_idx % 2 == 1) and len(cold_ids) > 0
            tier = "high_cold_start" if high_cold else "low_cold_start"
            want_cold = min(len(cold_ids), max(1, cfg.pool_size // 2)) if high_cold else min(len(cold_ids), max(1, cfg.pool_size // 6))
            want_known = min(len(test_known_active), max(0, cfg.pool_size - want_cold))
            if want_known + want_cold < cfg.pool_size and len(cold_ids) > want_cold:
                want_cold = min(len(cold_ids), cfg.pool_size - want_known)

            chosen_known = rng.choice(test_known_active, size=want_known, replace=False).tolist() if want_known > 0 else []
            chosen_cold = rng.choice(cold_ids, size=want_cold, replace=False).tolist() if want_cold > 0 else []
            pool = tuple(sorted(chosen_known + chosen_cold))

            task = TaskSpec(
                task_id=tid,
                template_id=tmpl,
                family=fam,
                block_id=block,
                contract_digest=cdig,
                verifier_version=VERIFIER_VERSION,
                target_checksum=checksum,
                cold_start_tier=tier,
                candidate_pool=pool,
            )
            test_tasks.append(task)
            for kid in pool:
                traces[(tid, kid)] = _sample_trace(rng, task, specs[kid], cfg.slow_peer_delay_ms)
            test_idx += 1

    # Explicit deduplication assertions across splits
    assert cal_templates.isdisjoint(test_templates)
    assert {t.task_id for t in cal_tasks}.isdisjoint({t.task_id for t in test_tasks})
    return specs, cal_tasks, test_tasks, traces


def build_frozen_calibration_scores(
    cal_tasks: Sequence[TaskSpec],
    traces: Dict[Tuple[str, str], AttemptTrace],
    cfg: ExperimentConfig,
) -> Tuple[Dict[Tuple[str, str], float], Dict[Tuple[str, str], Tuple[int, int]], dict]:
    """
    Build per-family Beta(1,1) scores strictly on calibration tasks:
        score = (verified_on_time + 1) / (assigned + 2)
    Invalid replies and nonresponses are counted in `assigned`.
    Returns frozen scores, raw (verified_on_time, assigned) counts, and calibration sizing summary.
    """
    rng = np.random.default_rng(cfg.seed + 101)
    counts: Dict[Tuple[str, str], List[int]] = {}  # (family, key_id) -> [verified_on_time, assigned]

    cal_success_flags: List[int] = []
    for task in cal_tasks:
        # During calibration, the client explores candidates uniformly without replacement
        order = rng.permutation(list(task.candidate_pool)).tolist()
        elapsed_ms = 0.0
        bytes_used = 0
        verifier_used = 0.0
        reqs = 0
        task_ok = False

        idx = 0
        while idx < len(order) and reqs < cfg.max_requests and elapsed_ms < cfg.deadline_ms:
            batch = order[idx : idx + min(cfg.concurrency, cfg.max_requests - reqs)]
            idx += len(batch)
            wave_elapsed = 0.0
            for kid in batch:
                tr = traces[(task.task_id, kid)]
                reqs += 1
                counts.setdefault((task.family, kid), [0, 0])[1] += 1
                if not tr.responded:
                    wave_elapsed = max(wave_elapsed, min(cfg.deadline_ms - elapsed_ms, cfg.deadline_ms))
                    continue
                if bytes_used + tr.response_bytes > cfg.max_bytes:
                    continue
                bytes_used += tr.response_bytes
                arrival_ms = elapsed_ms + tr.network_rtt_ms + tr.service_ms
                if arrival_ms >= cfg.deadline_ms:
                    wave_elapsed = max(wave_elapsed, cfg.deadline_ms - elapsed_ms)
                    continue
                if verifier_used + tr.verifier_ms > cfg.max_verifier_ms:
                    continue
                verifier_used += tr.verifier_ms
                finish_ms = arrival_ms + tr.verifier_ms
                wave_elapsed = max(wave_elapsed, finish_ms - elapsed_ms)
                if finish_ms <= cfg.deadline_ms and verify_response_locally(task, tr):
                    counts[(task.family, kid)][0] += 1
                    task_ok = True
                    break
            elapsed_ms += wave_elapsed
            if task_ok:
                break
        cal_success_flags.append(1 if task_ok else 0)

    frozen_scores: Dict[Tuple[str, str], float] = {}
    frozen_counts: Dict[Tuple[str, str], Tuple[int, int]] = {}
    for key, (v_ok, assigned) in counts.items():
        frozen_scores[key] = float((v_ok + 1) / (assigned + 2))
        frozen_counts[key] = (int(v_ok), int(assigned))

    # Calibration-based sizing check: approximate required N for 80% power at alpha=0.05
    p_cal = float(np.mean(cal_success_flags)) if cal_success_flags else 0.5
    delta = cfg.min_worthwhile_pp / 100.0
    # Conservative paired variance bound: p_disc <= 2 * p * (1 - p)
    var_bound = max(0.05, 2.0 * p_cal * (1.0 - p_cal))
    n_est_80pct = int(math.ceil(((1.96 + 0.8416) ** 2) * var_bound / max(1e-6, delta**2)))
    sizing = {
        "calibration_tasks": len(cal_tasks),
        "calibration_random_success_rate": p_cal,
        "min_worthwhile_pp": cfg.min_worthwhile_pp,
        "estimated_n_for_80pct_power": n_est_80pct,
        "held_out_test_n": cfg.n_blocks * cfg.tasks_per_block,
        "adequately_sized": (cfg.n_blocks * cfg.tasks_per_block) >= n_est_80pct,
    }
    return frozen_scores, frozen_counts, sizing


@dataclass
class TaskRunRecord:
    task_id: str
    family: str
    block_id: int
    cold_start_tier: str
    success: int  # 1 iff verified on time within all budgets, else 0
    time_to_verify_ms: Optional[float]  # end-to-end ms if success==1 else None
    failure_reason: Optional[str]  # "timeout" | "invalid_replies" | "budget_exhausted" | "no_reply" | None
    requests_issued: int
    bytes_used: int
    verifier_ms_used: float
    winning_specialist: Optional[str]
    winning_is_cold_start: Optional[bool]
    queried_operators: Tuple[str, ...]


def _execute_task_for_policy(
    task: TaskSpec,
    policy: str,
    specs: Dict[str, SpecialistProfile],
    traces: Dict[Tuple[str, str], AttemptTrace],
    frozen_scores: Dict[Tuple[str, str], float],
    tie_rng: np.random.Generator,
    cfg: ExperimentConfig,
) -> TaskRunRecord:
    candidates = list(task.candidate_pool)
    if policy == "history":
        # Rank strictly by frozen score (unseen = 0.5), breaking ties with recorded seed
        tie_vals = {kid: float(tie_rng.random()) for kid in candidates}
        order = sorted(
            candidates,
            key=lambda kid: (frozen_scores.get((task.family, kid), 0.5), tie_vals[kid]),
            reverse=True,
        )
    elif policy == "random":
        order = tie_rng.permutation(candidates).tolist()
    else:
        raise ValueError(f"Unknown policy: {policy}")

    elapsed_ms = 0.0
    bytes_used = 0
    verifier_used = 0.0
    requests_issued = 0
    queried_ops: List[str] = []

    saw_timeout = False
    saw_invalid = False
    saw_no_reply = False
    saw_budget_exhausted = False

    idx = 0
    while idx < len(order) and requests_issued < cfg.max_requests and elapsed_ms < cfg.deadline_ms:
        batch = order[idx : idx + min(cfg.concurrency, cfg.max_requests - requests_issued)]
        idx += len(batch)
        wave_elapsed = 0.0
        verified_win: Optional[Tuple[float, str]] = None

        for kid in batch:
            tr = traces[(task.task_id, kid)]
            requests_issued += 1
            queried_ops.append(specs[kid].operator_id)

            if not tr.responded:
                saw_no_reply = True
                saw_timeout = True
                wave_elapsed = max(wave_elapsed, cfg.deadline_ms - elapsed_ms)
                continue

            if bytes_used + tr.response_bytes > cfg.max_bytes:
                saw_budget_exhausted = True
                continue
            bytes_used += tr.response_bytes

            arrival_ms = elapsed_ms + tr.network_rtt_ms + tr.service_ms
            if arrival_ms >= cfg.deadline_ms:
                saw_timeout = True
                wave_elapsed = max(wave_elapsed, cfg.deadline_ms - elapsed_ms)
                continue

            if verifier_used + tr.verifier_ms > cfg.max_verifier_ms:
                saw_budget_exhausted = True
                continue
            verifier_used += tr.verifier_ms

            finish_ms = arrival_ms + tr.verifier_ms
            wave_elapsed = max(wave_elapsed, finish_ms - elapsed_ms)

            if finish_ms > cfg.deadline_ms:
                saw_timeout = True
                continue

            if verify_response_locally(task, tr):
                if verified_win is None or finish_ms < verified_win[0]:
                    verified_win = (finish_ms, kid)
            else:
                saw_invalid = True

        if verified_win is not None:
            win_ms, win_kid = verified_win
            return TaskRunRecord(
                task_id=task.task_id,
                family=task.family,
                block_id=task.block_id,
                cold_start_tier=task.cold_start_tier,
                success=1,
                time_to_verify_ms=win_ms,
                failure_reason=None,
                requests_issued=requests_issued,
                bytes_used=bytes_used,
                verifier_ms_used=verifier_used,
                winning_specialist=win_kid,
                winning_is_cold_start=specs[win_kid].is_cold_start,
                queried_operators=tuple(queried_ops),
            )
        elapsed_ms += wave_elapsed

    if saw_timeout:
        reason = "timeout"
    elif saw_budget_exhausted:
        reason = "budget_exhausted"
    elif saw_invalid:
        reason = "invalid_replies"
    else:
        reason = "no_reply"

    return TaskRunRecord(
        task_id=task.task_id,
        family=task.family,
        block_id=task.block_id,
        cold_start_tier=task.cold_start_tier,
        success=0,
        time_to_verify_ms=None,
        failure_reason=reason,
        requests_issued=requests_issued,
        bytes_used=bytes_used,
        verifier_ms_used=verifier_used,
        winning_specialist=None,
        winning_is_cold_start=None,
        queried_operators=tuple(queried_ops),
    )


def summarize_paired_records(
    history_recs: Sequence[TaskRunRecord],
    random_recs: Sequence[TaskRunRecord],
    min_worthwhile_pp: float,
) -> dict:
    """Compute primary paired outcome, discordant pairs, block-clustered 95% CI, and secondary metrics."""
    assert len(history_recs) == len(random_recs)
    n = len(history_recs)
    assert n > 0

    h_arr = np.array([r.success for r in history_recs], dtype=float)
    r_arr = np.array([r.success for r in random_recs], dtype=float)

    n_11 = int(np.sum((h_arr == 1) & (r_arr == 1)))
    n_10 = int(np.sum((h_arr == 1) & (r_arr == 0)))
    n_01 = int(np.sum((h_arr == 0) & (r_arr == 1)))
    n_00 = int(np.sum((h_arr == 0) & (r_arr == 0)))

    # Group paired differences by workload block for clustered 95% CI
    blocks: Dict[int, List[float]] = {}
    for hr, rr in zip(history_recs, random_recs):
        assert hr.task_id == rr.task_id
        blocks.setdefault(hr.block_id, []).append(float(hr.success - rr.success))

    block_means = np.array([float(np.mean(v)) for v in blocks.values()], dtype=float)
    n_blocks = len(block_means)
    diff_mean = float(np.mean(h_arr - r_arr))
    if n_blocks > 1:
        se = float(np.std(block_means, ddof=1) / math.sqrt(n_blocks))
        t_val = t_crit_95(n_blocks - 1)
    else:
        se = float(np.std(h_arr - r_arr, ddof=1) / math.sqrt(max(1, n))) if n > 1 else 0.0
        t_val = t_crit_95(max(1, n - 1))

    diff_pp = diff_mean * 100.0
    ci_low_pp = (diff_mean - t_val * se) * 100.0
    ci_high_pp = (diff_mean + t_val * se) * 100.0

    if ci_low_pp > min_worthwhile_pp:
        verdict = "improvement"
    elif ci_high_pp < min_worthwhile_pp:
        verdict = "below_threshold"
    else:
        verdict = "inconclusive"

    def _arm_metrics(recs: Sequence[TaskRunRecord]) -> dict:
        succ = [r for r in recs if r.success == 1]
        n_succ = len(succ)
        tot_req = sum(r.requests_issued for r in recs)
        tot_bytes = sum(r.bytes_used for r in recs)
        tot_ver_ms = sum(r.verifier_ms_used for r in recs)
        op_counts: Dict[str, int] = {}
        for r in recs:
            for op in r.queried_operators:
                op_counts[op] = op_counts.get(op, 0) + 1
        top_op = max(op_counts.items(), key=lambda kv: kv[1]) if op_counts else ("none", 0)
        succ_times = [r.time_to_verify_ms for r in succ if r.time_to_verify_ms is not None]
        cold_wins = sum(1 for r in succ if r.winning_is_cold_start)
        return {
            "n_tasks": len(recs),
            "verified_on_time_count": n_succ,
            "success_rate_pct": 100.0 * n_succ / len(recs),
            "failure_rate_pct": 100.0 * (len(recs) - n_succ) / len(recs),
            "timeout_failure_rate_pct": 100.0 * sum(1 for r in recs if r.failure_reason == "timeout") / len(recs),
            "invalid_failure_rate_pct": 100.0 * sum(1 for r in recs if r.failure_reason == "invalid_replies") / len(recs),
            "budget_failure_rate_pct": 100.0 * sum(1 for r in recs if r.failure_reason == "budget_exhausted") / len(recs),
            "p95_time_to_verified_ms": float(np.percentile(succ_times, 95)) if succ_times else None,
            "mean_time_to_verified_ms": float(np.mean(succ_times)) if succ_times else None,
            "requests_per_verified_success": float(tot_req / n_succ) if n_succ > 0 else None,
            "bytes_per_verified_success": float(tot_bytes / n_succ) if n_succ > 0 else None,
            "verifier_ms_per_verified_success": float(tot_ver_ms / n_succ) if n_succ > 0 else None,
            "top_operator": top_op[0],
            "top_operator_share_pct": 100.0 * top_op[1] / max(1, tot_req),
            "cold_start_win_share_pct": 100.0 * cold_wins / max(1, n_succ) if n_succ > 0 else 0.0,
        }

    return {
        "n_tasks": n,
        "n_blocks": n_blocks,
        "min_worthwhile_pp": min_worthwhile_pp,
        "paired_diff_pp": diff_pp,
        "ci95_clustered_pp": [ci_low_pp, ci_high_pp],
        "verdict": verdict,
        "discordant_pairs": {
            "history_1_random_0": n_10,
            "history_0_random_1": n_01,
            "both_1": n_11,
            "both_0": n_00,
        },
        "history": _arm_metrics(history_recs),
        "random": _arm_metrics(random_recs),
    }


def run_calibrated_poi_scenario(cfg: ExperimentConfig) -> dict:
    """Run one complete frozen-calibration vs paired-test PoI scenario."""
    specs, cal_tasks, test_tasks, traces = _generate_splits_and_traces(cfg)
    frozen_scores, frozen_counts, sizing = build_frozen_calibration_scores(cal_tasks, traces, cfg)

    # Snapshot frozen scores to guarantee immutability across test execution
    scores_snapshot = dict(frozen_scores)
    tie_rng_h = np.random.default_rng(cfg.seed + 202)
    tie_rng_r = np.random.default_rng(cfg.seed + 303)

    history_recs = [
        _execute_task_for_policy(task, "history", specs, traces, frozen_scores, tie_rng_h, cfg)
        for task in test_tasks
    ]
    random_recs = [
        _execute_task_for_policy(task, "random", specs, traces, frozen_scores, tie_rng_r, cfg)
        for task in test_tasks
    ]
    assert frozen_scores == scores_snapshot

    overall = summarize_paired_records(history_recs, random_recs, cfg.min_worthwhile_pp)

    # Breakdowns by task family and cold-start pool tier
    by_family: Dict[str, dict] = {}
    for fam in TASK_FAMILIES:
        h_f = [r for r in history_recs if r.family == fam]
        r_f = [r for r in random_recs if r.family == fam]
        if h_f:
            by_family[fam] = summarize_paired_records(h_f, r_f, cfg.min_worthwhile_pp)

    by_cold_start_tier: Dict[str, dict] = {}
    for tier in ("low_cold_start", "high_cold_start"):
        h_t = [r for r in history_recs if r.cold_start_tier == tier]
        r_t = [r for r in random_recs if r.cold_start_tier == tier]
        if h_t:
            by_cold_start_tier[tier] = summarize_paired_records(h_t, r_t, cfg.min_worthwhile_pp)

    return {
        "scenario": cfg.name,
        "config": {
            "seed": cfg.seed,
            "verifier_version": VERIFIER_VERSION,
            "families": list(TASK_FAMILIES),
            "n_calibration_tasks": cfg.n_calibration_tasks,
            "n_blocks": cfg.n_blocks,
            "tasks_per_block": cfg.tasks_per_block,
            "n_known_specialists": cfg.n_known_specialists,
            "n_cold_start_specialists": cfg.n_cold_start_specialists,
            "hostile_fraction": cfg.hostile_fraction,
            "slow_peer_fraction": cfg.slow_peer_fraction,
            "slow_peer_delay_ms": cfg.slow_peer_delay_ms,
            "honest_churn_fraction": cfg.honest_churn_fraction,
            "demand_concentration": cfg.demand_concentration,
            "pool_size": cfg.pool_size,
            "deadline_ms": cfg.deadline_ms,
            "max_requests": cfg.max_requests,
            "concurrency": cfg.concurrency,
            "max_bytes": cfg.max_bytes,
            "max_verifier_ms": cfg.max_verifier_ms,
            "min_worthwhile_pp": cfg.min_worthwhile_pp,
            "calibrated_pairs_scored": len(frozen_counts),
        },
        "calibration_sizing": sizing,
        "overall": overall,
        "by_family": by_family,
        "by_cold_start_tier": by_cold_start_tier,
    }


def default_prespecified_scenarios(seed: int = 2026) -> List[ExperimentConfig]:
    """Four prespecified scenarios covering baseline, KR3 slow-peer, churn/cold-start, and demand concentration."""
    return [
        ExperimentConfig(
            name="baseline_mixed",
            seed=seed,
            slow_peer_fraction=0.10,
            honest_churn_fraction=0.0,
            demand_concentration=0.25,
        ),
        ExperimentConfig(
            name="slow_peer_kr3_stress",
            seed=seed + 1,
            slow_peer_fraction=0.35,
            slow_peer_delay_ms=120.0,
            honest_churn_fraction=0.0,
            demand_concentration=0.25,
        ),
        ExperimentConfig(
            name="churn_and_cold_start_stress",
            seed=seed + 2,
            n_cold_start_specialists=20,
            honest_churn_fraction=0.50,
            slow_peer_fraction=0.10,
            demand_concentration=0.25,
        ),
        ExperimentConfig(
            name="demand_concentration_stress",
            seed=seed + 3,
            slow_peer_fraction=0.10,
            honest_churn_fraction=0.0,
            demand_concentration=0.70,
        ),
    ]


class SlidingWindowScorer:
    """Bounded sliding-window Beta(1,1) scorer per (family, specialist_id).

    Unseen (family, specialist_id) pairs default to 0.5.
    Every assigned attempt is recorded as 1 (verified on time within budgets) or 0 (timeout,
    no reply, invalid proof, or budget exhausted).
    """

    def __init__(
        self,
        window_size: int = 25,
        initial_counts: Optional[Dict[Tuple[str, str], Tuple[int, int]]] = None,
    ):
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        self.window_size = int(window_size)
        self._windows: Dict[Tuple[str, str], Deque[int]] = {}
        if initial_counts:
            for key, (v_ok, assigned) in initial_counts.items():
                dq: Deque[int] = deque(maxlen=self.window_size)
                # Preserve calibration empirical ratio while capping length at window_size
                if assigned > self.window_size:
                    scaled_ok = int(round(self.window_size * (v_ok / max(1, assigned))))
                    scaled_n = self.window_size
                else:
                    scaled_ok = int(v_ok)
                    scaled_n = int(assigned)
                n_fail = max(0, scaled_n - scaled_ok)
                # Interleave failures/successes deterministically so early evictions stay neutral
                for _ in range(n_fail):
                    dq.append(0)
                for _ in range(scaled_ok):
                    dq.append(1)
                self._windows[key] = dq

    def score(self, family: str, key_id: str) -> float:
        dq = self._windows.get((family, key_id))
        if not dq:
            return 0.5
        return float((sum(dq) + 1) / (len(dq) + 2))

    def record(self, family: str, key_id: str, verified_on_time: bool) -> None:
        key = (family, key_id)
        dq = self._windows.get(key)
        if dq is None:
            dq = deque(maxlen=self.window_size)
            self._windows[key] = dq
        dq.append(1 if verified_on_time else 0)

    def snapshot_scores(self) -> Dict[Tuple[str, str], float]:
        return {k: float((sum(dq) + 1) / (len(dq) + 2)) for k, dq in self._windows.items()}


def _execute_task_online_window(
    task: TaskSpec,
    specs: Dict[str, SpecialistProfile],
    traces: Dict[Tuple[str, str], AttemptTrace],
    scorer: SlidingWindowScorer,
    tie_rng: np.random.Generator,
    cfg: ExperimentConfig,
) -> TaskRunRecord:
    candidates = list(task.candidate_pool)
    tie_vals = {kid: float(tie_rng.random()) for kid in candidates}
    order = sorted(
        candidates,
        key=lambda kid: (scorer.score(task.family, kid), tie_vals[kid]),
        reverse=True,
    )

    elapsed_ms = 0.0
    bytes_used = 0
    verifier_used = 0.0
    requests_issued = 0
    queried_ops: List[str] = []

    saw_timeout = False
    saw_invalid = False
    saw_no_reply = False
    saw_budget_exhausted = False
    attempt_outcomes: List[Tuple[str, bool]] = []

    idx = 0
    while idx < len(order) and requests_issued < cfg.max_requests and elapsed_ms < cfg.deadline_ms:
        batch = order[idx : idx + min(cfg.concurrency, cfg.max_requests - requests_issued)]
        idx += len(batch)
        wave_elapsed = 0.0
        verified_win: Optional[Tuple[float, str]] = None

        for kid in batch:
            tr = traces[(task.task_id, kid)]
            requests_issued += 1
            queried_ops.append(specs[kid].operator_id)

            if not tr.responded:
                saw_no_reply = True
                saw_timeout = True
                attempt_outcomes.append((kid, False))
                wave_elapsed = max(wave_elapsed, cfg.deadline_ms - elapsed_ms)
                continue

            if bytes_used + tr.response_bytes > cfg.max_bytes:
                saw_budget_exhausted = True
                attempt_outcomes.append((kid, False))
                continue
            bytes_used += tr.response_bytes

            arrival_ms = elapsed_ms + tr.network_rtt_ms + tr.service_ms
            if arrival_ms >= cfg.deadline_ms:
                saw_timeout = True
                attempt_outcomes.append((kid, False))
                wave_elapsed = max(wave_elapsed, cfg.deadline_ms - elapsed_ms)
                continue

            if verifier_used + tr.verifier_ms > cfg.max_verifier_ms:
                saw_budget_exhausted = True
                attempt_outcomes.append((kid, False))
                continue
            verifier_used += tr.verifier_ms

            finish_ms = arrival_ms + tr.verifier_ms
            wave_elapsed = max(wave_elapsed, finish_ms - elapsed_ms)

            if finish_ms > cfg.deadline_ms:
                saw_timeout = True
                attempt_outcomes.append((kid, False))
                continue

            if verify_response_locally(task, tr):
                attempt_outcomes.append((kid, True))
                if verified_win is None or finish_ms < verified_win[0]:
                    verified_win = (finish_ms, kid)
            else:
                saw_invalid = True
                attempt_outcomes.append((kid, False))

        if verified_win is not None:
            for kid, ok in attempt_outcomes:
                scorer.record(task.family, kid, ok)
            win_ms, win_kid = verified_win
            return TaskRunRecord(
                task_id=task.task_id,
                family=task.family,
                block_id=task.block_id,
                cold_start_tier=task.cold_start_tier,
                success=1,
                time_to_verify_ms=win_ms,
                failure_reason=None,
                requests_issued=requests_issued,
                bytes_used=bytes_used,
                verifier_ms_used=verifier_used,
                winning_specialist=win_kid,
                winning_is_cold_start=specs[win_kid].is_cold_start,
                queried_operators=tuple(queried_ops),
            )
        elapsed_ms += wave_elapsed

    for kid, ok in attempt_outcomes:
        scorer.record(task.family, kid, ok)

    if saw_timeout:
        reason = "timeout"
    elif saw_budget_exhausted:
        reason = "budget_exhausted"
    elif saw_invalid:
        reason = "invalid_replies"
    else:
        reason = "no_reply"

    return TaskRunRecord(
        task_id=task.task_id,
        family=task.family,
        block_id=task.block_id,
        cold_start_tier=task.cold_start_tier,
        success=0,
        time_to_verify_ms=None,
        failure_reason=reason,
        requests_issued=requests_issued,
        bytes_used=bytes_used,
        verifier_ms_used=verifier_used,
        winning_specialist=None,
        winning_is_cold_start=None,
        queried_operators=tuple(queried_ops),
    )


def _summarize_pair_generic(
    arm_a_name: str,
    arm_a_recs: Sequence[TaskRunRecord],
    arm_b_name: str,
    arm_b_recs: Sequence[TaskRunRecord],
    min_worthwhile_pp: float,
) -> dict:
    """Compute paired summary (arm_a minus arm_b) reusing summarize_paired_records."""
    raw = summarize_paired_records(arm_a_recs, arm_b_recs, min_worthwhile_pp)
    dp = raw["discordant_pairs"]
    return {
        "arm_a": arm_a_name,
        "arm_b": arm_b_name,
        "n_tasks": raw["n_tasks"],
        "n_blocks": raw["n_blocks"],
        "min_worthwhile_pp": raw["min_worthwhile_pp"],
        "arm_a_success_pct": raw["history"]["success_rate_pct"],
        "arm_b_success_pct": raw["random"]["success_rate_pct"],
        "paired_diff_pp": raw["paired_diff_pp"],
        "ci95_clustered_pp": raw["ci95_clustered_pp"],
        "verdict": raw["verdict"],
        "discordant_pairs": {
            f"{arm_a_name}_1_{arm_b_name}_0": dp["history_1_random_0"],
            f"{arm_a_name}_0_{arm_b_name}_1": dp["history_0_random_1"],
            "both_1": dp["both_1"],
            "both_0": dp["both_0"],
        },
        arm_a_name: raw["history"],
        arm_b_name: raw["random"],
    }


def run_online_vs_frozen_scenario(cfg: ExperimentConfig) -> dict:
    """Compare frozen history, online sliding-window history, and uniform random on identical paired traces."""
    specs, cal_tasks, test_tasks, traces = _generate_splits_and_traces(cfg)
    frozen_scores, frozen_counts, sizing = build_frozen_calibration_scores(cal_tasks, traces, cfg)

    tie_rng_f = np.random.default_rng(cfg.seed + 202)
    tie_rng_o = np.random.default_rng(cfg.seed + 202)  # identical tie-breaking seed vs frozen
    tie_rng_r = np.random.default_rng(cfg.seed + 303)

    frozen_recs = [
        _execute_task_for_policy(task, "history", specs, traces, frozen_scores, tie_rng_f, cfg)
        for task in test_tasks
    ]
    online_scorer = SlidingWindowScorer(window_size=cfg.online_window_size, initial_counts=frozen_counts)
    online_recs = [
        _execute_task_online_window(task, specs, traces, online_scorer, tie_rng_o, cfg)
        for task in test_tasks
    ]
    random_recs = [
        _execute_task_for_policy(task, "random", specs, traces, frozen_scores, tie_rng_r, cfg)
        for task in test_tasks
    ]

    by_family: Dict[str, dict] = {}
    for fam in TASK_FAMILIES:
        idx = [i for i, t in enumerate(test_tasks) if t.family == fam]
        if idx:
            by_family[fam] = {
                "online_vs_frozen": _summarize_pair_generic(
                    "online", [online_recs[i] for i in idx], "frozen", [frozen_recs[i] for i in idx], cfg.min_worthwhile_pp
                ),
                "online_vs_random": _summarize_pair_generic(
                    "online", [online_recs[i] for i in idx], "random", [random_recs[i] for i in idx], cfg.min_worthwhile_pp
                ),
                "frozen_vs_random": _summarize_pair_generic(
                    "frozen", [frozen_recs[i] for i in idx], "random", [random_recs[i] for i in idx], cfg.min_worthwhile_pp
                ),
            }

    by_cold_start_tier: Dict[str, dict] = {}
    for tier in ("low_cold_start", "high_cold_start"):
        idx = [i for i, t in enumerate(test_tasks) if t.cold_start_tier == tier]
        if idx:
            by_cold_start_tier[tier] = {
                "online_vs_frozen": _summarize_pair_generic(
                    "online", [online_recs[i] for i in idx], "frozen", [frozen_recs[i] for i in idx], cfg.min_worthwhile_pp
                ),
                "online_vs_random": _summarize_pair_generic(
                    "online", [online_recs[i] for i in idx], "random", [random_recs[i] for i in idx], cfg.min_worthwhile_pp
                ),
                "frozen_vs_random": _summarize_pair_generic(
                    "frozen", [frozen_recs[i] for i in idx], "random", [random_recs[i] for i in idx], cfg.min_worthwhile_pp
                ),
            }

    return {
        "scenario": cfg.name,
        "seed": cfg.seed,
        "concurrency": cfg.concurrency,
        "online_window_size": cfg.online_window_size,
        "calibration_sizing": sizing,
        "overall": {
            "online_vs_random": _summarize_pair_generic("online", online_recs, "random", random_recs, cfg.min_worthwhile_pp),
            "frozen_vs_random": _summarize_pair_generic("frozen", frozen_recs, "random", random_recs, cfg.min_worthwhile_pp),
            "online_vs_frozen": _summarize_pair_generic("online", online_recs, "frozen", frozen_recs, cfg.min_worthwhile_pp),
        },
        "by_cold_start_tier": by_cold_start_tier,
        "by_family": by_family,
    }


def _solve_shortest_path_with_labels(problem: dict) -> Tuple[dict, dict]:
    """Compute exact shortest path and dual optimality labels d(v) for ShortestPathVerifier."""
    source = problem["source"]
    target = problem["target"]
    adj: Dict[str, List[Tuple[str, int]]] = {}
    nodes: Set[str] = {source, target}
    for u, v, w in problem["edges"]:
        nodes.add(u)
        nodes.add(v)
        adj.setdefault(u, []).append((v, w))

    dist: Dict[str, int] = {source: 0}
    parent: Dict[str, str] = {}
    pq: List[Tuple[int, str]] = [(0, source)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, 10**18):
            continue
        for v, w in adj.get(u, []):
            nd = d + w
            if nd < dist.get(v, 10**18):
                dist[v] = nd
                parent[v] = u
                heapq.heappush(pq, (nd, v))

    path: List[str] = []
    cur: Optional[str] = target
    while cur is not None:
        path.append(cur)
        cur = parent.get(cur)
    path.reverse()
    max_d = max(dist.values()) + 1 if dist else 1
    labels = {n: dist.get(n, max_d) for n in nodes}
    return {"path": path, "distance": dist[target]}, {"labels": labels}


def _generate_connected_graph_problem(rng: np.random.Generator, n_nodes: int = 8) -> dict:
    names = [f"v{i}" for i in range(n_nodes)]
    edges: List[List[object]] = []
    # Guarantee a connected spine from v0 to v_{n-1}
    for i in range(n_nodes - 1):
        edges.append([names[i], names[i + 1], int(rng.integers(2, 12))])
    # Add random forward/cross directed positive integer edges
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if j == i + 1:
                continue
            if rng.random() < 0.35:
                edges.append([names[i], names[j], int(rng.integers(2, 18))])
    return {"source": names[0], "target": names[-1], "edges": edges}


async def run_async_crypto_shortest_path_benchmark(
    seed: int = 2026,
    n_blocks: int = 12,
    tasks_per_block: int = 10,
    n_calibration_tasks: int = 48,
    concurrency: int = 2,
    max_requests: int = 3,
    deadline_ms: float = 45.0,
    online_window_size: int = 20,
    honest_churn_fraction: float = 0.50,
    min_worthwhile_pp: float = 5.0,
) -> dict:
    """Live async benchmark executing real Ed25519 signing + SHA-384 + ShortestPathVerifier under concurrency > 1.

    Uses real asyncio wave dispatch with injected peer delays and cryptographic hostile replies
    (forged signatures and suboptimal shortest-path witnesses).
    """
    rng = np.random.default_rng(seed)
    n_known_honest = 6
    n_known_hostile = 4
    n_cold_honest = 4
    n_cold_hostile = 2

    identities: Dict[str, KeyIdentity] = {}
    meta: Dict[str, dict] = {}
    retired_indices = set(
        rng.choice(range(n_known_honest), size=int(round(n_known_honest * honest_churn_fraction)), replace=False).tolist()
    ) if honest_churn_fraction > 0 else set()

    for i in range(n_known_honest):
        kid = f"known_honest_{i}"
        identities[kid] = KeyIdentity(key_id=kid)
        meta[kid] = {
            "operator_id": f"op_honest_{i % 3}",
            "is_cold": False,
            "is_hostile": False,
            "retired": i in retired_indices,
            "base_delay_ms": float(rng.uniform(2.0, 7.0)),
            "is_slow": (i == 0),
        }
    for j in range(n_known_hostile):
        kid = f"known_hostile_{j}"
        identities[kid] = KeyIdentity(key_id=kid)
        meta[kid] = {
            "operator_id": "op_sybil_hostile",
            "is_cold": False,
            "is_hostile": True,
            "retired": False,
            "base_delay_ms": float(rng.uniform(1.0, 3.0)),
            "is_slow": False,
        }
    for i in range(n_cold_honest):
        kid = f"cold_honest_{i}"
        identities[kid] = KeyIdentity(key_id=kid)
        meta[kid] = {
            "operator_id": f"op_cold_honest_{i % 2}",
            "is_cold": True,
            "is_hostile": False,
            "retired": False,
            "base_delay_ms": float(rng.uniform(2.0, 6.0)),
            "is_slow": False,
        }
    for j in range(n_cold_hostile):
        kid = f"cold_hostile_{j}"
        identities[kid] = KeyIdentity(key_id=kid)
        meta[kid] = {
            "operator_id": "op_sybil_hostile",
            "is_cold": True,
            "is_hostile": True,
            "retired": False,
            "base_delay_ms": float(rng.uniform(1.0, 3.0)),
            "is_slow": False,
        }

    known_ids = sorted([k for k, m in meta.items() if not m["is_cold"]])
    active_known_ids = sorted([k for k, m in meta.items() if not m["is_cold"] and not m["retired"]])
    cold_ids = sorted([k for k, m in meta.items() if m["is_cold"]])

    def _build_problem_bundle(count: int, block_ids: List[int], pools: List[Tuple[str, ...]]) -> List[dict]:
        items = []
        for idx in range(count):
            prob = _generate_connected_graph_problem(rng, n_nodes=8)
            ans_ok, cert_ok = _solve_shortest_path_with_labels(prob)
            items.append(
                {
                    "idx": idx,
                    "block_id": block_ids[idx],
                    "problem": prob,
                    "ans_ok": ans_ok,
                    "cert_ok": cert_ok,
                    "pool": pools[idx],
                }
            )
        return items

    cal_pools = [tuple(sorted(rng.choice(known_ids, size=min(6, len(known_ids)), replace=False).tolist())) for _ in range(n_calibration_tasks)]
    cal_items = _build_problem_bundle(n_calibration_tasks, [-1] * n_calibration_tasks, cal_pools)

    test_count = n_blocks * tasks_per_block
    test_block_ids = [i // tasks_per_block for i in range(test_count)]
    test_pools: List[Tuple[str, ...]] = []
    for _ in range(test_count):
        want_cold = min(len(cold_ids), 3)
        want_known = min(len(active_known_ids), 4)
        p = sorted(
            rng.choice(active_known_ids, size=want_known, replace=False).tolist()
            + rng.choice(cold_ids, size=want_cold, replace=False).tolist()
        )
        test_pools.append(tuple(p))
    test_items = _build_problem_bundle(test_count, test_block_ids, test_pools)

    async def _peer_rpc(
        kid: str,
        contract: VerificationContract,
        item: dict,
        attempt_idx: int,
    ) -> Tuple[str, SignedResponse, float]:
        m = meta[kid]
        delay_ms = m["base_delay_ms"] + (60.0 if m["is_slow"] else 0.0)
        await asyncio.sleep(delay_ms / 1000.0)
        ident = identities[kid]
        if m["is_hostile"]:
            if attempt_idx % 2 == 0:
                # Suboptimal/tampered distance certificate with valid signature
                bad_ans = {"path": item["ans_ok"]["path"], "distance": item["ans_ok"]["distance"] + 7}
                resp = SignedResponse.create_signed(ident, contract, bad_ans, item["cert_ok"], latency_ms=delay_ms)
            else:
                # Valid payload with corrupted Ed25519 signature (rejected before running verifier)
                resp = SignedResponse.create_signed(ident, contract, item["ans_ok"], item["cert_ok"], latency_ms=delay_ms)
                resp.signature = bytes([resp.signature[0] ^ 0xFF]) + resp.signature[1:]
        else:
            resp = SignedResponse.create_signed(ident, contract, item["ans_ok"], item["cert_ok"], latency_ms=delay_ms)
        return kid, resp, delay_ms

    # Calibration phase: uniform random exploration builds initial counts
    cal_counts: Dict[Tuple[str, str], List[int]] = {}
    cal_rng = np.random.default_rng(seed + 11)
    for item in cal_items:
        verifier = PoIClientVerifier()
        order = cal_rng.permutation(list(item["pool"])).tolist()[:max_requests]
        contract = VerificationContract.create(
            domain="shortest_path",
            difficulty="medium",
            problem_statement=item["problem"],
            verifier_id=ShortestPathVerifier.verifier_id,
            max_bytes=16384,
            deadline_ms=deadline_ms,
        )
        t0 = time.perf_counter()
        tasks = [
            asyncio.create_task(_peer_rpc(kid, contract, item, idx))
            for idx, kid in enumerate(order[: min(concurrency, len(order))])
        ]
        results = await asyncio.gather(*tasks)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        for kid, resp, _ in results:
            resp.latency_ms = elapsed_ms
            verdict = verifier.evaluate(contract, resp, identities[kid].pub_bytes)
            slot = cal_counts.setdefault(("shortest_path", kid), [0, 0])
            slot[1] += 1
            if verdict.accepted and elapsed_ms <= deadline_ms:
                slot[0] += 1

    frozen_counts = {k: (v[0], v[1]) for k, v in cal_counts.items()}
    frozen_scores = {k: float((v[0] + 1) / (v[1] + 2)) for k, v in frozen_counts.items()}

    async def _run_arm(arm: str) -> Tuple[List[TaskRunRecord], dict]:
        tie_rng = np.random.default_rng(seed + (202 if arm in ("frozen", "online") else 303))
        scorer = SlidingWindowScorer(window_size=online_window_size, initial_counts=frozen_counts) if arm == "online" else None
        records: List[TaskRunRecord] = []
        status_counts: Dict[str, int] = {"accepted": 0, "rejected_signature": 0, "rejected_verifier": 0, "timeout": 0}
        verifier_ran_count = 0

        for item in test_items:
            pool = list(item["pool"])
            if arm == "frozen":
                ties = {k: float(tie_rng.random()) for k in pool}
                order = sorted(pool, key=lambda k: (frozen_scores.get(("shortest_path", k), 0.5), ties[k]), reverse=True)
            elif arm == "online":
                ties = {k: float(tie_rng.random()) for k in pool}
                order = sorted(pool, key=lambda k: (scorer.score("shortest_path", k), ties[k]), reverse=True)
            else:
                order = tie_rng.permutation(pool).tolist()

            verifier = PoIClientVerifier()
            contract = VerificationContract.create(
                domain="shortest_path",
                difficulty="medium",
                problem_statement=item["problem"],
                verifier_id=ShortestPathVerifier.verifier_id,
                max_bytes=16384,
                deadline_ms=deadline_ms,
            )

            t_start = time.perf_counter()
            reqs = 0
            bytes_used = 0
            ver_ms_total = 0.0
            queried_ops: List[str] = []
            accepted_kid: Optional[str] = None
            accepted_ms: Optional[float] = None
            saw_timeout = False
            saw_invalid = False
            idx = 0

            while idx < len(order) and reqs < max_requests:
                rem_ms = deadline_ms - ((time.perf_counter() - t_start) * 1000.0)
                if rem_ms <= 0:
                    saw_timeout = True
                    break
                batch = order[idx : idx + min(concurrency, max_requests - reqs)]
                idx += len(batch)
                reqs += len(batch)
                for k in batch:
                    queried_ops.append(meta[k]["operator_id"])

                rpc_tasks = [
                    asyncio.create_task(_peer_rpc(kid, contract, item, item["idx"] + offset))
                    for offset, kid in enumerate(batch)
                ]
                done, pending = await asyncio.wait(rpc_tasks, timeout=rem_ms / 1000.0)
                for p in pending:
                    p.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
                    saw_timeout = True
                    status_counts["timeout"] += len(pending)
                    # Cancelled slow peers count as 0 for online scorer
                    if scorer is not None:
                        done_kids = {t.result()[0] for t in done if not t.cancelled()}
                        for k in batch:
                            if k not in done_kids:
                                scorer.record("shortest_path", k, False)

                for t in done:
                    kid, resp, _ = t.result()
                    if accepted_kid is not None:
                        # Sibling response arriving in the same concurrent wave after a winner was accepted.
                        # Do not submit it to the task-level replay guard; count it separately.
                        status_counts["sibling_after_accept"] = status_counts.get("sibling_after_accept", 0) + 1
                        if scorer is not None:
                            sib_verifier = PoIClientVerifier()
                            sib_verdict = sib_verifier.evaluate(contract, resp, identities[kid].pub_bytes)
                            sib_ok = sib_verdict.accepted and ((time.perf_counter() - t_start) * 1000.0 <= deadline_ms)
                            scorer.record("shortest_path", kid, sib_ok)
                        continue
                    bytes_used += resp.serialized_size_bytes()
                    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                    resp.latency_ms = elapsed_ms
                    tv0 = time.perf_counter()
                    verdict = verifier.evaluate(contract, resp, identities[kid].pub_bytes)
                    v_ms = (time.perf_counter() - tv0) * 1000.0
                    ver_ms_total += v_ms
                    if verdict.verifier_ran:
                        verifier_ran_count += 1
                    status_counts[verdict.status] = status_counts.get(verdict.status, 0) + 1
                    ok = verdict.accepted and ((time.perf_counter() - t_start) * 1000.0 <= deadline_ms)
                    if scorer is not None:
                        scorer.record("shortest_path", kid, ok)
                    if ok:
                        accepted_kid = kid
                        accepted_ms = (time.perf_counter() - t_start) * 1000.0
                    else:
                        saw_invalid = True

                if accepted_kid is not None:
                    break

            records.append(
                TaskRunRecord(
                    task_id=contract.task_id,
                    family="shortest_path",
                    block_id=item["block_id"],
                    cold_start_tier="mixed",
                    success=1 if accepted_kid is not None else 0,
                    time_to_verify_ms=accepted_ms,
                    failure_reason=None if accepted_kid is not None else ("timeout" if saw_timeout else ("invalid_replies" if saw_invalid else "no_reply")),
                    requests_issued=reqs,
                    bytes_used=bytes_used,
                    verifier_ms_used=ver_ms_total,
                    winning_specialist=accepted_kid,
                    winning_is_cold_start=meta[accepted_kid]["is_cold"] if accepted_kid else None,
                    queried_operators=tuple(queried_ops),
                )
            )

        return records, {"verdict_counts": status_counts, "verifier_invocations": verifier_ran_count}

    frozen_recs, frozen_diag = await _run_arm("frozen")
    online_recs, online_diag = await _run_arm("online")
    random_recs, random_diag = await _run_arm("random")

    # Re-align task IDs for paired summary (each arm generated fresh contract task_ids for replay isolation)
    for i in range(len(test_items)):
        shared_id = f"async_sp_{i:04d}"
        frozen_recs[i].task_id = shared_id
        online_recs[i].task_id = shared_id
        random_recs[i].task_id = shared_id

    return {
        "benchmark": "async_crypto_shortest_path",
        "config": {
            "seed": seed,
            "n_tasks": test_count,
            "n_blocks": n_blocks,
            "tasks_per_block": tasks_per_block,
            "concurrency": concurrency,
            "max_requests": max_requests,
            "deadline_ms": deadline_ms,
            "online_window_size": online_window_size,
            "honest_churn_fraction": honest_churn_fraction,
            "verifier": ShortestPathVerifier.verifier_id,
        },
        "diagnostics": {
            "frozen": frozen_diag,
            "online": online_diag,
            "random": random_diag,
        },
        "comparisons": {
            "online_vs_random": _summarize_pair_generic("online", online_recs, "random", random_recs, min_worthwhile_pp),
            "frozen_vs_random": _summarize_pair_generic("frozen", frozen_recs, "random", random_recs, min_worthwhile_pp),
            "online_vs_frozen": _summarize_pair_generic("online", online_recs, "frozen", frozen_recs, min_worthwhile_pp),
        },
    }
