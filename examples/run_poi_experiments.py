"""Reproducible Proof of Intelligence (PoI) experiments for WhiteRails/PRISM#1."""

from __future__ import annotations

from prism import (
    KeyIdentity,
    PartitionSpec,
    PoIClientVerifier,
    ShortestPathVerifier,
    SignedResponse,
    VerificationContract,
    run_falsification_experiment,
    simulate_burst_saturation,
    simulate_partitioned_queues,
)


def run_section_2_2_demo() -> None:
    print("=== Section 2.2: Shortest-Path Optimality Certificate (Ed25519 + SHA-384) ===")
    problem = {
        "source": "A",
        "target": "D",
        "edges": [
            ["A", "B", 10],
            ["B", "D", 27],
            ["A", "C", 15],
            ["C", "D", 30],
            ["B", "C", 4],
        ],
    }
    specialist = KeyIdentity()
    client = PoIClientVerifier()
    contract = VerificationContract.create(
        domain="graphs",
        difficulty="standard",
        problem_statement=problem,
        verifier_id=ShortestPathVerifier.verifier_id,
    )
    # Optimal path A->B->D has length 37; dual labels d(A)=0, d(B)=10, d(C)=14, d(D)=37
    ans_ok = {"path": ["A", "B", "D"], "distance": 37}
    cert_ok = {"labels": {"A": 0, "B": 10, "C": 14, "D": 37}}
    resp_ok = SignedResponse.create_signed(specialist, contract, ans_ok, cert_ok, latency_ms=18.0, cost=0.2)
    v_ok = client.evaluate(contract, resp_ok, specialist.pub_bytes)
    v_replay = client.evaluate(contract, resp_ok, specialist.pub_bytes)

    contract2 = VerificationContract.create(
        domain="graphs",
        difficulty="standard",
        problem_statement=problem,
        verifier_id=ShortestPathVerifier.verifier_id,
    )
    # Suboptimal path A->C->D length 45 with fake labels fails d(D)-d(B) <= 27
    ans_bad = {"path": ["A", "C", "D"], "distance": 45}
    cert_bad = {"labels": {"A": 0, "B": 10, "C": 15, "D": 45}}
    resp_bad = SignedResponse.create_signed(specialist, contract2, ans_bad, cert_bad, latency_ms=12.0, cost=0.1)
    v_bad = client.evaluate(contract2, resp_bad, specialist.pub_bytes)

    print(f"  Optimal proof:   accepted={v_ok.accepted} ({v_ok.status})")
    print(f"  Replayed proof:  accepted={v_replay.accepted} ({v_replay.status})")
    print(f"  Suboptimal path: accepted={v_bad.accepted} ({v_bad.status})\n")


def run_table_1_reproduction() -> None:
    print("=== Section 5.1: Table 1 Burst Saturation Reproduction (17.1M tasks) ===")
    print(f"{'Activation delay':>18s} | {'Processed':>12s} | {'Dropped':>10s} | {'Total loss':>10s}")
    print("-" * 60)
    for delay in (60, 30, 5, 0):
        r = simulate_burst_saturation(activation_delay_s=delay)
        print(
            f"{str(delay) + ' s':>18s} | {r['processed']:12,d} | {r['dropped']:10,d} | {r['loss_pct']:9.2f}%"
        )
    print()


def run_section_5_2_partitioned() -> None:
    print("=== Section 5.2: Partitioned Queues by Specialization, Region, and Verifier Cost ===")
    parts = [
        PartitionSpec("translation-us", "us-east", 10_000, 1, 20_000, 30_000, 30_000, 5, verify_cpu_units=0.5),
        PartitionSpec("geometry-eu", "eu-west", 5_000, 10, 6_000, 50_000, 20_000, 15, verify_cpu_units=4.0),
    ]
    res = simulate_partitioned_queues(parts, local_verifier_budget_per_s=120_000.0)
    for name, row in res.items():
        print(
            f"  [{name:15s} | {row['region']:7s} | v_cost={row['verify_cpu_units']:.1f}] "
            f"processed={row['processed']:,d} dropped={row['dropped']:,d} loss={row['loss_pct']:.2f}%"
        )
    print()


def run_section_6_2_falsification() -> None:
    print("=== Section 6.2: Falsification Experiment (Random vs Latency vs PoI Section 3) ===")
    regimes = [
        ("Baseline (40% hostile, 5% churn, conc=0.65)", dict(hostile_fraction=0.40, churn_rate=0.05, demand_concentration=0.65, novel_task_fraction=0.0)),
        ("Heavy Sybil (60% hostile, 10% churn)", dict(hostile_fraction=0.60, churn_rate=0.10, demand_concentration=0.70, novel_task_fraction=0.0)),
        ("Novel Tasks (100% novel, 40% hostile)", dict(hostile_fraction=0.40, churn_rate=0.05, demand_concentration=0.65, novel_task_fraction=1.0)),
    ]
    for title, kwargs in regimes:
        print(f"--- {title} ---")
        for policy in ("random", "latency", "poi_section3", "poi_domain_fallback"):
            r = run_falsification_experiment(policy=policy, n_tasks=800, seed=2026, **kwargs)
            print(
                f"  {policy:20s} | success={100*r['on_time_verified_success']:5.1f}% "
                f"| p95={r['p95_latency_ms']:6.1f} ms "
                f"| bytes/succ={r['bytes_per_success']:9.0f} "
                f"| top_op_share={100*r['top_operator_share']:5.1f}%"
            )
        print()


def main() -> None:
    run_section_2_2_demo()
    run_table_1_reproduction()
    run_section_5_2_partitioned()
    run_section_6_2_falsification()


if __name__ == "__main__":
    main()
