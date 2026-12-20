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
    dist = kr3["straggler_evacuation_distributed"]["complex"]
    ena = kr3["migration_enabled"]["complex"]

    assert kr3["config"]["straggler_evacuation_migrations"] > 0
    assert kr3["config"]["straggler_evacuation_migrations"] < kr3["config"]["live_migrations"]

    # Accounting invariants: L1 + L2 == total timeouts; affected_queries <= n
    assert dis["timeouts_l1_total"] + dis["timeouts_l2_total"] == dis["timeouts_total"]
    assert dis["timeouts_l1_total"] > 0 and dis["timeouts_l2_total"] > 0
    assert dis["affected_queries"] >= dis["timeouts_l1_total"]
    assert dis["rejected_patches_total"] == 0

    # Distributed straggler-only evacuation eliminates all L1/L2 timeouts while keeping ordinary remote hops
    assert dist["timeouts_l1_total"] == 0 and dist["timeouts_l2_total"] == 0
    assert dist["affected_queries"] == 0
    assert dist["wall_ms_mean"] < 0.6 * dis["wall_ms_mean"]
    assert dist["wall_ms_mean"] > ena["wall_ms_mean"]
    assert dist["energy_final_mean"] <= dis["energy_final_mean"] + 0.05

    # Full colocation to machine 0 removes remaining ordinary remote hops
    assert ena["timeouts_total"] == 0
    assert ena["affected_queries"] == 0
    assert ena["wall_ms_mean"] < 0.5 * dis["wall_ms_mean"]
    assert ena["energy_final_mean"] <= dis["energy_final_mean"] + 0.05


def test_async_mesh_separates_rejected_patches_from_timeouts():
    from prism.p2p_runtime import AsyncPrismMesh

    net, _ = build_trained_network(net_seed=42, train_seed=2026, train_steps=400, enable_hebbian_migration=False)
    # Mark all Level 1 children low-reputation so they get rejected (not timed out)
    for meta in net.holons["H0_root"].children.values():
        meta["reputation"] = 0.05
    mesh = AsyncPrismMesh(net, rtt_scale=0.005, straggler_machine=None, straggler_delay_s=0.0)
    dataset = generate_paired_dataset(net, eval_seed=3030, n_per_complexity=5)

    async def _run():
        s_in, _ = dataset["complex"][0]
        return await mesh.infer_async(s_in, stage_timeout_s=0.5)

    res = asyncio.run(_run())
    assert not res["early_exit"]
    assert res["rejected_patches_l1"] >= 1
    assert res["rejected_patches"] >= 1
    assert res["timeouts_l1"] == 0
    assert res["timeouts_l2"] == 0
    assert res["timed_out_branches"] == 0
    assert res["timeout_affected"] is False
