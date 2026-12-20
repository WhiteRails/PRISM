"""Verification tests for the reproducible PRISM Pilot KR1-KR3 evaluation harness."""

import asyncio

from examples.run_pilot_kr_eval import (
    build_trained_network,
    evaluate_kr1_and_kr2,
    evaluate_kr3_async_mesh,
    generate_paired_dataset,
)


def test_pilot_kr1_and_kr2_paired_tradeoff():
    net, _ = build_trained_network(net_seed=42, train_seed=2026, train_steps=600, enable_hebbian_migration=True)
    dataset = generate_paired_dataset(net, eval_seed=3030, n_per_complexity=20)
    res = evaluate_kr1_and_kr2(net, dataset)

    kr1 = res["kr1_baseline"]
    kr2 = res["kr2_routing_tradeoff"]

    # KR1 sanity
    assert kr1["simple"]["early_exit_pct"] >= 85.0
    assert kr1["complex"]["energy_final_mean"] < 0.5 * kr1["complex"]["energy_root_mean"]

    # KR2 paired trade-off: blind routing saves substantial nodes on simple/medium/complex
    assert kr2["simple"]["node_reduction_pct"] > 75.0
    assert kr2["medium"]["node_reduction_pct"] > 45.0
    assert kr2["complex"]["node_reduction_pct"] > 20.0
    # Paired energy on simple must remain at least as good as always-route
    assert kr2["simple"]["blind_energy_mean"] <= kr2["simple"]["always_energy_mean"] + 0.05


def test_pilot_kr3_async_mesh_migration_tradeoff():
    kr3 = asyncio.run(
        evaluate_kr3_async_mesh(
            net_seed=42,
            train_seed=2026,
            eval_seed=3030,
            train_steps=500,
            n_per_complexity=15,
            straggler_machine=2,
            straggler_delay_s=0.12,
            rtt_scale=0.05,
            stage_timeout_s=0.04,
        )
    )
    dis = kr3["migration_disabled"]["complex"]
    ena = kr3["migration_enabled"]["complex"]

    assert kr3["config"]["live_migrations"] > 0
    assert ena["timeouts_total"] == 0
    assert ena["wall_ms_mean"] < 0.5 * dis["wall_ms_mean"]
    assert ena["energy_final_mean"] <= dis["energy_final_mean"] + 0.05
