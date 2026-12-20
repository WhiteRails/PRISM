"""Reproducible CLI runner for the calibrated paired PoI experiment (WhiteRails/PRISM#1).

Runs all four prespecified scenarios:
  1. baseline_mixed
  2. slow_peer_kr3_stress (+120 ms slow-peer condition inspired by KR3)
  3. churn_and_cold_start_stress (50% calibrated honest churn + 20 cold-start newcomers)
  4. demand_concentration_stress (70% demand in primary task family)

Usage:
    PYTHONPATH=. python3 examples/run_poi_calibrated_experiment.py
    PYTHONPATH=. python3 examples/run_poi_calibrated_experiment.py --json
"""

from __future__ import annotations

import argparse
import json
import platform
import time
import numpy as np

from prism.poi_experiment import (
    VERIFIER_VERSION,
    default_prespecified_scenarios,
    run_calibrated_poi_scenario,
)


def run_all_scenarios(seed: int = 2026) -> dict:
    t0 = time.perf_counter()
    results = [run_calibrated_poi_scenario(cfg) for cfg in default_prespecified_scenarios(seed=seed)]
    return {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "verifier_version": VERIFIER_VERSION,
        },
        "base_seed": seed,
        "total_seconds": time.perf_counter() - t0,
        "scenarios": results,
    }


def _fmt_opt(val, suffix: str = "") -> str:
    if val is None:
        return "n/a"
    return f"{val:.1f}{suffix}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrated Paired PoI Experiment (History vs Random)")
    parser.add_argument("--seed", type=int, default=2026, help="Base RNG seed (default: 2026)")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON only")
    args = parser.parse_args()

    report = run_all_scenarios(seed=args.seed)
    if args.json:
        print(json.dumps(report, indent=2))
        return

    print("=== PoI Calibrated Paired Experiment: Frozen Local History vs Uniform Random ===")
    print(
        f"Env: Python {report['environment']['python']} | NumPy {report['environment']['numpy']} "
        f"| verifier={report['environment']['verifier_version']} | base_seed={report['base_seed']} "
        f"| runtime={report['total_seconds']:.2f}s\n"
    )

    for sc in report["scenarios"]:
        ov = sc["overall"]
        h = ov["history"]
        r = ov["random"]
        dp = ov["discordant_pairs"]
        sz = sc["calibration_sizing"]
        lo, hi = ov["ci95_clustered_pp"]

        print(f"--- Scenario: {sc['scenario']} (seed={sc['config']['seed']}, N={ov['n_tasks']}, blocks={ov['n_blocks']}) ---")
        print(
            f"  Sizing: cal_N={sz['calibration_tasks']}, cal_rand={sz['calibration_random_success_rate']*100:.1f}%, "
            f"est_N_80%={sz['estimated_n_for_80pct_power']}, test_N={sz['held_out_test_n']} "
            f"(adequately_sized={sz['adequately_sized']})"
        )
        print(
            f"  Primary: history={h['success_rate_pct']:.1f}% vs random={r['success_rate_pct']:.1f}% "
            f"| diff={ov['paired_diff_pp']:+.2f} pp | 95% clustered CI=[{lo:+.2f}, {hi:+.2f}] pp "
            f"| threshold=+{ov['min_worthwhile_pp']:.1f} pp -> VERDICT={ov['verdict']}"
        )
        print(
            f"  Pairs  : (H=1,R=0)={dp['history_1_random_0']} | (H=0,R=1)={dp['history_0_random_1']} "
            f"| (1,1)={dp['both_1']} | (0,0)={dp['both_0']}"
        )
        print(
            f"  History: fail={h['failure_rate_pct']:.1f}% (timeout={h['timeout_failure_rate_pct']:.1f}%, "
            f"invalid={h['invalid_failure_rate_pct']:.1f}%, budget={h['budget_failure_rate_pct']:.1f}%) "
            f"| p95_ok={_fmt_opt(h['p95_time_to_verified_ms'], ' ms')} "
            f"| req/ok={_fmt_opt(h['requests_per_verified_success'])} "
            f"| bytes/ok={_fmt_opt(h['bytes_per_verified_success'])} "
            f"| ver_ms/ok={_fmt_opt(h['verifier_ms_per_verified_success'])} "
            f"| top_op={h['top_operator_share_pct']:.1f}% ({h['top_operator']})"
        )
        print(
            f"  Random : fail={r['failure_rate_pct']:.1f}% (timeout={r['timeout_failure_rate_pct']:.1f}%, "
            f"invalid={r['invalid_failure_rate_pct']:.1f}%, budget={r['budget_failure_rate_pct']:.1f}%) "
            f"| p95_ok={_fmt_opt(r['p95_time_to_verified_ms'], ' ms')} "
            f"| req/ok={_fmt_opt(r['requests_per_verified_success'])} "
            f"| bytes/ok={_fmt_opt(r['bytes_per_verified_success'])} "
            f"| ver_ms/ok={_fmt_opt(r['verifier_ms_per_verified_success'])} "
            f"| top_op={r['top_operator_share_pct']:.1f}% ({r['top_operator']})"
        )
        print("  By cold-start tier:")
        for tier, td in sc["by_cold_start_tier"].items():
            tlo, thi = td["ci95_clustered_pp"]
            print(
                f"    [{tier:15s}] H={td['history']['success_rate_pct']:.1f}% vs R={td['random']['success_rate_pct']:.1f}% "
                f"| diff={td['paired_diff_pp']:+.2f} pp [{tlo:+.2f}, {thi:+.2f}] | verdict={td['verdict']} "
                f"| cold_win_share(H)={td['history']['cold_start_win_share_pct']:.1f}%"
            )
        print("  By task family:")
        for fam, fd in sc["by_family"].items():
            flo, fhi = fd["ci95_clustered_pp"]
            print(
                f"    [{fam:15s}] N={fd['n_tasks']:3d} | H={fd['history']['success_rate_pct']:.1f}% vs "
                f"R={fd['random']['success_rate_pct']:.1f}% | diff={fd['paired_diff_pp']:+.2f} pp [{flo:+.2f}, {fhi:+.2f}]"
            )
        print()


if __name__ == "__main__":
    main()
