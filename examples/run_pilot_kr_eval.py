"""Reproducible evaluation harness for PRISM Pilot Key Results (KR1, KR2, KR3).

Run:
    PYTHONPATH=. python3 examples/run_pilot_kr_eval.py
    PYTHONPATH=. python3 examples/run_pilot_kr_eval.py --json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import time
from typing import Dict, List, Tuple
import numpy as np

from prism import AsyncPrismMesh, FractalJEPANetwork, generate_sample


def build_trained_network(
    net_seed: int = 42,
    train_seed: int = 2026,
    train_steps: int = 1000,
    enable_hebbian_migration: bool = True,
) -> Tuple[FractalJEPANetwork, float]:
    """Train a PRISM v0.4 network strictly locally and return (network, train_seconds)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(train_seed)
    net = FractalJEPANetwork(
        dim=24,
        n_bands=4,
        band_dim=4,
        anchored=True,
        objective="continuous_l1",
        regularizer="sigreg",
        seed=net_seed,
    )
    for _ in range(train_steps):
        comp = str(rng.choice(["simple", "medium", "complex"], p=[0.4, 0.35, 0.25]))
        s_in, s_true = generate_sample(rng, net.dim, net.macro_slice, net.prism, comp)
        net.observe(s_in, s_true, enable_hebbian_migration=enable_hebbian_migration)
    return net, time.perf_counter() - t0


def generate_paired_dataset(
    net: FractalJEPANetwork,
    eval_seed: int = 3030,
    n_per_complexity: int = 60,
) -> Dict[str, List[Tuple[np.ndarray, np.ndarray]]]:
    rng = np.random.default_rng(eval_seed)
    data: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    for comp in ("simple", "medium", "complex"):
        data[comp] = [
            generate_sample(rng, net.dim, net.macro_slice, net.prism, comp)
            for _ in range(n_per_complexity)
        ]
    return data


def evaluate_kr1_and_kr2(
    net: FractalJEPANetwork,
    dataset: Dict[str, List[Tuple[np.ndarray, np.ndarray]]],
) -> dict:
    """
    KR1: Blind routing baseline metrics per complexity.
    KR2: Paired comparison of blind routing (`tau_stop=0.25, tau_refract=0.14`)
         vs always-route control (`tau_stop=-1.0, tau_refract=-1.0`) on identical samples.
    """
    root = net.holons["H0_root"]
    kr1: Dict[str, dict] = {}
    kr2: Dict[str, dict] = {}

    for comp, pairs in dataset.items():
        b_e, b_e_root, b_nodes, b_rtt, b_exits = [], [], [], [], []
        a_e, a_nodes, a_rtt = [], [], []
        d_e, d_nodes, d_rtt = [], [], []
        regressions = 0

        for s_in, s_true in pairs:
            # Reset stateful router memory before each paired call for strict independence
            root.intent_router.last_route = np.zeros(net.dim)
            r_blind = net.infer(s_in, s_true, train_local=False, tau_stop=0.25, tau_refract=0.14)

            root.intent_router.last_route = np.zeros(net.dim)
            r_always = net.infer(s_in, s_true, train_local=False, tau_stop=-1.0, tau_refract=-1.0)

            b_e.append(r_blind["energy"])
            b_e_root.append(r_blind["energy_root"])
            b_nodes.append(r_blind["nodes_visited"])
            b_rtt.append(r_blind["rtt_ms"])
            b_exits.append(1.0 if r_blind["early_exit"] else 0.0)

            a_e.append(r_always["energy"])
            a_nodes.append(r_always["nodes_visited"])
            a_rtt.append(r_always["rtt_ms"])

            diff_e = r_blind["energy"] - r_always["energy"]
            d_e.append(diff_e)
            d_nodes.append(r_blind["nodes_visited"] - r_always["nodes_visited"])
            d_rtt.append(r_blind["rtt_ms"] - r_always["rtt_ms"])
            if diff_e > 1e-6:
                regressions += 1

        kr1[comp] = {
            "n": len(pairs),
            "energy_root_mean": float(np.mean(b_e_root)),
            "energy_final_mean": float(np.mean(b_e)),
            "active_nodes_mean": float(np.mean(b_nodes)),
            "total_holons": len(net.holons),
            "early_exit_pct": 100.0 * float(np.mean(b_exits)),
            "rtt_ms_mean": float(np.mean(b_rtt)),
        }
        kr2[comp] = {
            "n": len(pairs),
            "blind_energy_mean": float(np.mean(b_e)),
            "always_energy_mean": float(np.mean(a_e)),
            "paired_delta_energy_mean": float(np.mean(d_e)),
            "paired_delta_energy_max": float(np.max(d_e)),
            "energy_regressions_count": regressions,
            "energy_regressions_pct": 100.0 * regressions / max(1, len(pairs)),
            "blind_nodes_mean": float(np.mean(b_nodes)),
            "always_nodes_mean": float(np.mean(a_nodes)),
            "paired_delta_nodes_mean": float(np.mean(d_nodes)),
            "node_reduction_pct": 100.0 * (1.0 - float(np.mean(b_nodes)) / max(1e-9, float(np.mean(a_nodes)))),
            "blind_rtt_ms_mean": float(np.mean(b_rtt)),
            "always_rtt_ms_mean": float(np.mean(a_rtt)),
            "paired_delta_rtt_ms_mean": float(np.mean(d_rtt)),
        }

    return {"kr1_baseline": kr1, "kr2_routing_tradeoff": kr2}


async def evaluate_kr3_async_mesh(
    net_seed: int = 42,
    train_seed: int = 2026,
    eval_seed: int = 3030,
    train_steps: int = 1000,
    n_per_complexity: int = 30,
    straggler_machine: int = 2,
    straggler_delay_s: float = 0.12,
    rtt_scale: float = 0.05,
    stage_timeout_s: float = 0.04,
) -> dict:
    """
    KR3: Paired AsyncPrismMesh comparison under identical network conditions and
    a configured slow peer (`straggler_machine=2`, 120 ms extra delay, 40 ms stage timeout):
      - migration_disabled (0 live migrations; all holons stay on initial distributed machines)
      - straggler_evacuation_distributed (distributed control: evacuate ONLY holons on
        `straggler_machine` to healthy non-root peers, preserving ordinary network hops)
      - migration_enabled (full colocation: replicate all 24 non-root holons onto machine 0)
    """
    net_base, _ = build_trained_network(
        net_seed=net_seed,
        train_seed=train_seed,
        train_steps=train_steps,
        enable_hebbian_migration=False,
    )
    dataset = generate_paired_dataset(net_base, eval_seed=eval_seed, n_per_complexity=n_per_complexity)

    mesh_disabled = AsyncPrismMesh(
        net_base,
        rtt_scale=rtt_scale,
        straggler_machine=straggler_machine,
        straggler_delay_s=straggler_delay_s,
    )

    async def _eval_mesh(mesh: AsyncPrismMesh) -> Dict[str, dict]:
        out: Dict[str, dict] = {}
        root_h = mesh.nodes[0].hosted_holons["H0_root"]
        for comp, pairs in dataset.items():
            walls, energies, nodes = [], [], []
            t_l1_list, t_l2_list, t_tot_list, rej_list, affected_list = [], [], [], [], []
            for s_in, s_true in pairs:
                root_h.intent_router.last_route = np.zeros(net_base.dim)
                res = await mesh.infer_async(s_in, stage_timeout_s=stage_timeout_s)
                walls.append(res["wall_ms"])
                energies.append(float(np.sum((s_true - res["s_pred"]) ** 2)))
                t_l1_list.append(res["timeouts_l1"])
                t_l2_list.append(res["timeouts_l2"])
                t_tot_list.append(res["timed_out_branches"])
                rej_list.append(res["rejected_patches"])
                affected_list.append(1 if res["timeout_affected"] else 0)
                nodes.append(res["nodes_visited"])
            out[comp] = {
                "n": len(pairs),
                "wall_ms_mean": float(np.mean(walls)),
                "wall_ms_p95": float(np.percentile(walls, 95)),
                "timeouts_l1_total": int(np.sum(t_l1_list)),
                "timeouts_l2_total": int(np.sum(t_l2_list)),
                "timeouts_total": int(np.sum(t_tot_list)),
                "rejected_patches_total": int(np.sum(rej_list)),
                "affected_queries": int(np.sum(affected_list)),
                "energy_final_mean": float(np.mean(energies)),
                "nodes_visited_mean": float(np.mean(nodes)),
            }
        return out

    disabled_stats = await _eval_mesh(mesh_disabled)

    # Distributed control: evacuate ONLY holons hosted on straggler_machine to healthy non-root peers
    net_dist, _ = build_trained_network(
        net_seed=net_seed,
        train_seed=train_seed,
        train_steps=train_steps,
        enable_hebbian_migration=False,
    )
    mesh_distributed = AsyncPrismMesh(
        net_dist,
        rtt_scale=rtt_scale,
        straggler_machine=straggler_machine,
        straggler_delay_s=straggler_delay_s,
    )
    healthy_remote_machines = [
        m for m in range(net_dist.net.n_machines) if m not in (0, straggler_machine)
    ]
    t_dist0 = time.perf_counter()
    evac_idx = 0
    for hid, holon in list(net_dist.holons.items()):
        if holon.level >= 1 and straggler_machine in net_dist.net.replicas[hid]:
            target_m = healthy_remote_machines[evac_idx % len(healthy_remote_machines)]
            evac_idx += 1
            await mesh_distributed.migrate_holon_live(
                straggler_machine, target_m, hid, evict_source=True
            )
    straggler_evac_wall_ms = (time.perf_counter() - t_dist0) * 1000.0
    distributed_stats = await _eval_mesh(mesh_distributed)

    # Full colocation: replicate all 24 Level 1 & 2 holons onto machine 0
    net_mig, _ = build_trained_network(
        net_seed=net_seed,
        train_seed=train_seed,
        train_steps=train_steps,
        enable_hebbian_migration=False,
    )
    mesh_enabled = AsyncPrismMesh(
        net_mig,
        rtt_scale=rtt_scale,
        straggler_machine=straggler_machine,
        straggler_delay_s=straggler_delay_s,
    )
    t_mig0 = time.perf_counter()
    for hid, holon in list(net_mig.holons.items()):
        if holon.level >= 1:
            await mesh_enabled.migrate_holon_live(holon.machine_id, 0, hid)
    migration_wall_ms = (time.perf_counter() - t_mig0) * 1000.0
    enabled_stats = await _eval_mesh(mesh_enabled)

    return {
        "config": {
            "straggler_machine": straggler_machine,
            "straggler_delay_s": straggler_delay_s,
            "rtt_scale": rtt_scale,
            "stage_timeout_s": stage_timeout_s,
            "n_per_complexity": n_per_complexity,
            "straggler_evacuation_migrations": mesh_distributed.live_migrations,
            "straggler_evacuation_wall_ms": straggler_evac_wall_ms,
            "straggler_evacuation_targets": healthy_remote_machines,
            "live_migrations": mesh_enabled.live_migrations,
            "migration_wall_ms": migration_wall_ms,
        },
        "migration_disabled": disabled_stats,
        "straggler_evacuation_distributed": distributed_stats,
        "migration_enabled": enabled_stats,
    }


def run_all_pilot_krs() -> dict:
    t_total0 = time.perf_counter()
    net_hebb, train_s = build_trained_network(
        net_seed=42, train_seed=2026, train_steps=1000, enable_hebbian_migration=True
    )
    dataset = generate_paired_dataset(net_hebb, eval_seed=3030, n_per_complexity=60)
    kr12 = evaluate_kr1_and_kr2(net_hebb, dataset)
    kr3 = asyncio.run(
        evaluate_kr3_async_mesh(
            net_seed=42,
            train_seed=2026,
            eval_seed=3030,
            train_steps=1000,
            n_per_complexity=30,
            straggler_machine=2,
            straggler_delay_s=0.12,
            rtt_scale=0.05,
            stage_timeout_s=0.04,
        )
    )
    return {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "seeds": {"net_seed": 42, "train_seed": 2026, "eval_seed": 3030},
        "train_steps": 1000,
        "hebbian_migrations_during_train": net_hebb.net.migrations,
        "train_seconds": train_s,
        "total_eval_seconds": time.perf_counter() - t_total0,
        **kr12,
        "kr3_mesh_tradeoff": kr3,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="PRISM Pilot KR1-KR3 Reproducible Evaluation")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON only")
    args = parser.parse_args()

    report = run_all_pilot_krs()
    if args.json:
        print(json.dumps(report, indent=2))
        return

    print("=== PRISM Pilot Evaluation (KR1, KR2, KR3) ===")
    print(
        f"Seeds: net={report['seeds']['net_seed']}, train={report['seeds']['train_seed']}, "
        f"eval={report['seeds']['eval_seed']} | train_steps={report['train_steps']} "
        f"| train_s={report['train_seconds']:.2f}s | total_s={report['total_eval_seconds']:.2f}s\n"
    )

    print("--- KR1: Blind Routing Baseline (n=60/complexity, Hebbian migrations="
          f"{report['hebbian_migrations_during_train']}) ---")
    for comp, row in report["kr1_baseline"].items():
        print(
            f"  [{comp:7s}] E_root={row['energy_root_mean']:.4f} -> E_final={row['energy_final_mean']:.4f} "
            f"| nodes={row['active_nodes_mean']:.2f}/{row['total_holons']} "
            f"| early_exit={row['early_exit_pct']:5.1f}% | RTT={row['rtt_ms_mean']:6.2f} ms"
        )

    print("\n--- KR2: Blind Routing vs Always-Route Control (paired, n=60/complexity) ---")
    for comp, row in report["kr2_routing_tradeoff"].items():
        print(
            f"  [{comp:7s}] E_blind={row['blind_energy_mean']:.4f} vs E_always={row['always_energy_mean']:.4f} "
            f"(delta={row['paired_delta_energy_mean']:+.4f}, regressions={row['energy_regressions_count']}/{row['n']}) "
            f"| nodes={row['blind_nodes_mean']:.2f} vs {row['always_nodes_mean']:.2f} (-{row['node_reduction_pct']:.1f}%) "
            f"| RTT={row['blind_rtt_ms_mean']:.2f} vs {row['always_rtt_ms_mean']:.2f} ms"
        )

    kr3 = report["kr3_mesh_tradeoff"]
    cfg = kr3["config"]
    print(
        f"\n--- KR3: Async Mesh 3-Arm Comparison "
        f"(straggler=machine {cfg['straggler_machine']} +{int(cfg['straggler_delay_s']*1000)}ms, "
        f"timeout={int(cfg['stage_timeout_s']*1000)}ms, n={cfg['n_per_complexity']}/complexity) ---"
    )
    print(
        f"  Migration overhead (outside query timing): "
        f"straggler_only={cfg['straggler_evacuation_migrations']} holons in {cfg['straggler_evacuation_wall_ms']:.2f} ms | "
        f"all_local={cfg['live_migrations']} holons in {cfg['migration_wall_ms']:.2f} ms"
    )
    for comp in ("simple", "medium", "complex"):
        d = kr3["migration_disabled"][comp]
        s = kr3["straggler_evacuation_distributed"][comp]
        e = kr3["migration_enabled"][comp]
        print(
            f"  [{comp:7s}] disabled    : wall={d['wall_ms_mean']:5.2f} ms (p95={d['wall_ms_p95']:5.2f}) "
            f"| timeouts L1={d['timeouts_l1_total']:2d}, L2={d['timeouts_l2_total']:2d} "
            f"(affected={d['affected_queries']:2d}/{d['n']}, rej={d['rejected_patches_total']}) "
            f"| E={d['energy_final_mean']:.4f}"
        )
        print(
            f"  [{comp:7s}] straggler_ev: wall={s['wall_ms_mean']:5.2f} ms (p95={s['wall_ms_p95']:5.2f}) "
            f"| timeouts L1={s['timeouts_l1_total']:2d}, L2={s['timeouts_l2_total']:2d} "
            f"(affected={s['affected_queries']:2d}/{s['n']}, rej={s['rejected_patches_total']}) "
            f"| E={s['energy_final_mean']:.4f}"
        )
        print(
            f"  [{comp:7s}] all_local_m0: wall={e['wall_ms_mean']:5.2f} ms (p95={e['wall_ms_p95']:5.2f}) "
            f"| timeouts L1={e['timeouts_l1_total']:2d}, L2={e['timeouts_l2_total']:2d} "
            f"(affected={e['affected_queries']:2d}/{e['n']}, rej={e['rejected_patches_total']}) "
            f"| E={e['energy_final_mean']:.4f}"
        )


if __name__ == "__main__":
    main()
