"""Unit and integration tests for the calibrated paired PoI experiment."""

from __future__ import annotations

import asyncio
import pytest

from prism.poi_experiment import (
    ExperimentConfig,
    SlidingWindowScorer,
    TaskRunRecord,
    _generate_splits_and_traces,
    build_frozen_calibration_scores,
    run_async_crypto_shortest_path_benchmark,
    run_calibrated_poi_scenario,
    run_online_vs_frozen_scenario,
    summarize_paired_records,
)


def test_disjoint_splits_and_template_deduplication():
    cfg = ExperimentConfig(name="split_check", seed=123, n_blocks=6, tasks_per_block=10, n_calibration_tasks=80)
    specs, cal_tasks, test_tasks, traces = _generate_splits_and_traces(cfg)

    cal_ids = {t.task_id for t in cal_tasks}
    test_ids = {t.task_id for t in test_tasks}
    cal_tmpls = {t.template_id for t in cal_tasks}
    test_tmpls = {t.template_id for t in test_tasks}

    assert cal_ids.isdisjoint(test_ids)
    assert cal_tmpls.isdisjoint(test_tmpls)
    assert len(test_tmpls) == len(test_tasks)
    assert len(cal_tmpls) == len(cal_tasks)

    # Cold-start specialists must NEVER appear in calibration candidate pools
    cold_ids = {k for k, s in specs.items() if s.is_cold_start}
    assert len(cold_ids) == cfg.n_cold_start_specialists
    for t in cal_tasks:
        assert set(t.candidate_pool).isdisjoint(cold_ids)

    # Test pools must include cold-start specialists
    assert any(set(t.candidate_pool) & cold_ids for t in test_tasks)
    assert len(traces) > 0


def test_frozen_beta11_scoring_and_unseen_cold_start_prior():
    cfg = ExperimentConfig(name="score_check", seed=456, n_blocks=4, tasks_per_block=10, n_calibration_tasks=100)
    specs, cal_tasks, _, traces = _generate_splits_and_traces(cfg)
    frozen_scores, frozen_counts, sizing = build_frozen_calibration_scores(cal_tasks, traces, cfg)

    assert len(frozen_scores) > 0
    for key, score in frozen_scores.items():
        v_ok, assigned = frozen_counts[key]
        assert assigned >= 1
        assert score == pytest.approx((v_ok + 1) / (assigned + 2), abs=1e-12)

    # Every cold-start specialist has zero calibration entries and defaults to 0.5
    for kid, sp in specs.items():
        if sp.is_cold_start:
            for fam in ("shortest_path", "geometry_bound", "algebra_cert", "physics_energy"):
                assert (fam, kid) not in frozen_scores
                assert frozen_scores.get((fam, kid), 0.5) == 0.5
    assert sizing["calibration_tasks"] == 100


def test_clustered_ci_discordant_pairs_and_decision_rule():
    # Construct deterministic paired records across 10 blocks:
    # H succeeds 9/10 per block (90%), R succeeds 4/10 per block (40%) -> +50 pp, zero variance across blocks
    h_recs, r_recs = [], []
    for b in range(10):
        for i in range(10):
            tid = f"t_{b}_{i}"
            hs = 1 if i < 9 else 0
            rs = 1 if i < 4 else 0
            h_recs.append(
                TaskRunRecord(tid, "shortest_path", b, "low_cold_start", hs, 50.0 if hs else None, None if hs else "timeout", 1, 10000, 3.0, "k1" if hs else None, False if hs else None, ("op1",))
            )
            r_recs.append(
                TaskRunRecord(tid, "shortest_path", b, "low_cold_start", rs, 80.0 if rs else None, None if rs else "invalid_replies", 2, 20000, 6.0, "k2" if rs else None, False if rs else None, ("op2", "op3"))
            )

    summary = summarize_paired_records(h_recs, r_recs, min_worthwhile_pp=5.0)
    dp = summary["discordant_pairs"]
    assert dp["history_1_random_0"] == 50
    assert dp["history_0_random_1"] == 0
    assert dp["both_1"] == 40
    assert dp["both_0"] == 10
    assert summary["paired_diff_pp"] == pytest.approx(50.0, abs=1e-9)
    assert summary["verdict"] == "improvement"

    # Inconclusive case: threshold inside CI
    summary_inc = summarize_paired_records(h_recs, r_recs, min_worthwhile_pp=50.0)
    assert summary_inc["verdict"] == "inconclusive"

    # Below-threshold case: threshold above CI
    summary_low = summarize_paired_records(h_recs, r_recs, min_worthwhile_pp=60.0)
    assert summary_low["verdict"] == "below_threshold"


def test_calibrated_poi_reproducibility_and_baseline_gain():
    cfg = ExperimentConfig(
        name="baseline_test",
        seed=2026,
        n_blocks=10,
        tasks_per_block=20,
        n_calibration_tasks=240,
        slow_peer_fraction=0.15,
    )
    res1 = run_calibrated_poi_scenario(cfg)
    res2 = run_calibrated_poi_scenario(cfg)
    assert res1 == res2  # bit-for-bit reproducible under fixed seed

    ov = res1["overall"]
    dp = ov["discordant_pairs"]
    n = ov["n_tasks"]
    assert dp["history_1_random_0"] + dp["history_0_random_1"] + dp["both_1"] + dp["both_0"] == n
    assert (dp["history_1_random_0"] - dp["history_0_random_1"]) == (
        ov["history"]["verified_on_time_count"] - ov["random"]["verified_on_time_count"]
    )
    # In baseline mixed regime, frozen per-family calibration history must beat uniform random
    assert ov["paired_diff_pp"] > 10.0
    assert ov["ci95_clustered_pp"][0] > cfg.min_worthwhile_pp
    assert ov["verdict"] == "improvement"
    assert ov["history"]["bytes_per_verified_success"] < ov["random"]["bytes_per_verified_success"]


def test_sliding_window_scorer_eviction_and_cold_start():
    scorer = SlidingWindowScorer(window_size=4, initial_counts={("shortest_path", "k1"): (1, 1)})
    assert scorer.score("shortest_path", "unseen") == pytest.approx(0.5, abs=1e-12)
    assert scorer.score("shortest_path", "k1") == pytest.approx(2 / 3, abs=1e-12)

    # Four consecutive failures evict the initial success completely
    for _ in range(4):
        scorer.record("shortest_path", "k1", False)
    assert scorer.score("shortest_path", "k1") == pytest.approx(1 / 6, abs=1e-12)

    # Cold-start peer climbs above degraded known peer after 3 successes
    for _ in range(3):
        scorer.record("shortest_path", "unseen", True)
    assert scorer.score("shortest_path", "unseen") == pytest.approx(4 / 5, abs=1e-12)
    assert scorer.score("shortest_path", "unseen") > scorer.score("shortest_path", "k1")


def test_online_vs_frozen_reproducible_and_recovers_under_churn():
    cfg = ExperimentConfig(
        name="churn_test",
        seed=2028,
        n_blocks=20,
        tasks_per_block=25,
        n_cold_start_specialists=20,
        honest_churn_fraction=0.50,
        online_window_size=25,
    )
    res1 = run_online_vs_frozen_scenario(cfg)
    res2 = run_online_vs_frozen_scenario(cfg)
    assert res1 == res2

    ov_of = res1["overall"]["online_vs_frozen"]
    assert ov_of["arm_a_success_pct"] > ov_of["arm_b_success_pct"]
    assert ov_of["paired_diff_pp"] > 0.0

    # Frozen arm must match the original standalone runner bit-for-bit
    standalone = run_calibrated_poi_scenario(cfg)
    assert res1["overall"]["frozen_vs_random"]["paired_diff_pp"] == pytest.approx(
        standalone["overall"]["paired_diff_pp"], abs=1e-12
    )


def test_async_crypto_shortest_path_benchmark_concurrency_gt_1():
    res = asyncio.run(
        run_async_crypto_shortest_path_benchmark(
            seed=2026,
            n_blocks=6,
            tasks_per_block=6,
            n_calibration_tasks=24,
            concurrency=2,
            max_requests=3,
            deadline_ms=45.0,
            online_window_size=15,
            honest_churn_fraction=0.50,
        )
    )
    assert res["config"]["concurrency"] == 2
    assert res["config"]["verifier"] == "shortest-path-opt-v1"
    for arm in ("online", "frozen", "random"):
        vc = res["diagnostics"][arm]["verdict_counts"]
        assert vc["accepted"] > 0
        # Real cryptographic gating rejects forged signatures and suboptimal paths
        assert vc["rejected_signature"] + vc["rejected_verifier"] > 0
        # Sibling responses from the same concurrent wave must not inflate rejected_replay
        assert vc.get("rejected_replay", 0) == 0
    assert res["comparisons"]["online_vs_random"]["n_tasks"] == 36

