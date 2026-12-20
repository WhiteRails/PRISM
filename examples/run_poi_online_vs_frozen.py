"""Reproducible CLI comparing frozen vs online sliding-window PoI history & async crypto ShortestPathVerifier.

Usage:
    PYTHONPATH=. python3 examples/run_poi_online_vs_frozen.py
    PYTHONPATH=. python3 examples/run_poi_online_vs_frozen.py --json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import time
import numpy as np

from prism.poi_experiment import (
    VERIFIER_VERSION,
    default_prespecified_scenarios,
    run_async_crypto_shortest_path_benchmark,
    run_online_vs_frozen_scenario,
)


def run_suite(seed: int = 2026, window_size: int = 25) -> dict:
    t0 = time.perf_counter()
    scenarios = []
    for base_cfg in default_prespecified_scenarios(seed=seed):
        cfg = type(base_cfg)(
            **{
                **base_cfg.__dict__,
                "online_window_size": window_size,
            }
        )
        scenarios.append(run_online_vs_frozen_scenario(cfg))

    # Also test concurrency=2 wave dispatch on churn_and_cold_start_stress
    churn_cfg = default_prespecified_scenarios(seed=seed)[2]
    churn_conc2_cfg = type(churn_cfg)(
        **{
            **churn_cfg.__dict__,
            "name": "churn_and_cold_start_stress_conc2",
            "concurrency": 2,
            "online_window_size": window_size,
        }
    )
    scenarios.append(run_online_vs_frozen_scenario(churn_conc2_cfg))

    async_crypto = asyncio.run(
        run_async_crypto_shortest_path_benchmark(
            seed=seed,
            n_blocks=12,
            tasks_per_block=10,
            n_calibration_tasks=48,
            concurrency=2,
            max_requests=3,
            deadline_ms=45.0,
            online_window_size=20,
            honest_churn_fraction=0.50,
        )
    )
    return {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "verifier_version": VERIFIER_VERSION,
        },
        "base_seed": seed,
        "online_window_size": window_size,
        "total_seconds": time.perf_counter() - t0,
        "scenarios": scenarios,
        "async_crypto_shortest_path": async_crypto,
    }


def _fmt_cmp(cmp_data: dict) -> str:
    lo, hi = cmp_data["ci95_clustered_pp"]
    return (
        f"{cmp_data['arm_a']}={cmp_data['arm_a_success_pct']:.1f}% vs "
        f"{cmp_data['arm_b']}={cmp_data['arm_b_success_pct']:.1f}% | "
        f"diff={cmp_data['paired_diff_pp']:+.2f} pp [{lo:+.2f}, {hi:+.2f}] | "
        f"verdict={cmp_data['verdict']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Online Sliding-Window vs Frozen PoI History & Async Crypto Benchmark")
    parser.add_argument("--seed", type=int, default=2026, help="Base RNG seed (default: 2026)")
    parser.add_argument("--window-size", type=int, default=25, help="Online sliding window size (default: 25)")
    parser.add_argument("--json", action="store_true", help="Emit JSON only")
    args = parser.parse_args()

    report = run_suite(seed=args.seed, window_size=args.window_size)
    if args.json:
        print(json.dumps(report, indent=2))
        return

    print("=== PoI Online Sliding-Window vs Frozen History Benchmark ===")
    print(
        f"Env: Python {report['environment']['python']} | NumPy {report['environment']['numpy']} "
        f"| base_seed={report['base_seed']} | window={report['online_window_size']} "
        f"| runtime={report['total_seconds']:.2f}s\n"
    )

    for sc in report["scenarios"]:
        print(f"--- {sc['scenario']} (seed={sc['seed']}, conc={sc['concurrency']}, W={sc['online_window_size']}) ---")
        ov = sc["overall"]
        print(f"  online vs random : {_fmt_cmp(ov['online_vs_random'])}")
        print(f"  frozen vs random : {_fmt_cmp(ov['frozen_vs_random'])}")
        print(f"  online vs frozen : {_fmt_cmp(ov['online_vs_frozen'])}")
        hc = sc["by_cold_start_tier"].get("high_cold_start")
        if hc:
            print(f"  [high_cold_start] online vs random: {_fmt_cmp(hc['online_vs_random'])}")
            print(f"  [high_cold_start] online vs frozen: {_fmt_cmp(hc['online_vs_frozen'])}")
        gb = sc["by_family"].get("geometry_bound")
        if gb:
            print(f"  [geometry_bound ] online vs random: {_fmt_cmp(gb['online_vs_random'])}")
            print(f"  [geometry_bound ] frozen vs random: {_fmt_cmp(gb['frozen_vs_random'])}")
            print(f"  [geometry_bound ] online vs frozen: {_fmt_cmp(gb['online_vs_frozen'])}")
        print()

    ac = report["async_crypto_shortest_path"]
    cfg = ac["config"]
    print(
        f"=== Live Async Crypto ShortestPathVerifier (N={cfg['n_tasks']}, conc={cfg['concurrency']}, "
        f"deadline={cfg['deadline_ms']}ms, churn={cfg['honest_churn_fraction']*100:.0f}%) ==="
    )
    for key in ("online_vs_random", "frozen_vs_random", "online_vs_frozen"):
        print(f"  {key:16s}: {_fmt_cmp(ac['comparisons'][key])}")
    for arm in ("online", "frozen", "random"):
        d = ac["diagnostics"][arm]
        print(f"  diag[{arm:6s}]    : verifier_runs={d['verifier_invocations']} | verdicts={d['verdict_counts']}")


if __name__ == "__main__":
    main()
