#!/usr/bin/env python3
"""Compare three matched PRISM bench runs across specialist topologies."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random


def load_run(directory):
    config = json.loads((directory / "benchmark_config.json").read_text())
    rows = {}
    with (directory / "queries.jsonl").open() as log:
        for line in log:
            row = json.loads(line)
            key = row["policy"], row["query_id"]
            if key in rows:
                raise ValueError(f"{directory}: duplicate outcome {key}")
            rows[key] = row
    expected = {
        (policy.strip(), query)
        for policy in config["policies"].split(",")
        for query in range(config["queries_per_policy"])
    }
    if not expected or rows.keys() != expected:
        raise ValueError(f"{directory}: incomplete or unexpected query outcomes")
    return config, rows


def contrast(reference, candidate):
    wins = sum(b and not a for _, a, b in candidate)
    losses = sum(a and not b for _, a, b in candidate)
    blocks = defaultdict(list)
    for block, a, b in candidate:
        blocks[block].append(int(b) - int(a))
    groups = [(sum(values), len(values)) for values in blocks.values()]
    interval = None
    if len(groups) > 1:
        rng = random.Random(2026)
        estimates = []
        for _ in range(2000):
            sample = rng.choices(groups, k=len(groups))
            estimates.append(100 * sum(x for x, _ in sample) / sum(n for _, n in sample))
        estimates.sort()
        interval = [estimates[50], estimates[1949]]
    return {
        "reference": reference,
        "delta_pp": 100 * (wins - losses) / len(candidate),
        "newly_solved": wins,
        "lost": losses,
        "clusters": len(groups),
        "cluster_bootstrap_ci95_pp": interval,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("solo", "replica", "diverse"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    runs = {name: load_run(path) for name, path in vars(args).items()}
    baseline, solo = runs["solo"]
    for name, (config, rows) in runs.items():
        if config != baseline or any(
            (row["block_id"], row["domain"], row["difficulty"])
            != (solo[key]["block_id"], solo[key]["domain"], solo[key]["difficulty"])
            for key, row in rows.items()
        ):
            parser.error(f"{name}: workload or budgets differ from solo run")
    report = {}
    for policy in sorted({key[0] for key in solo}):
        keys = sorted(key for key in solo if key[0] == policy)
        results = {name: [rows[key] for key in keys] for name, (_, rows) in runs.items()}
        rates = {}
        for name, rows in results.items():
            traffic = Counter(operator for row in rows for operator in row["selected_operators"])
            rates[name] = {
                "tasks": len(rows),
                "verified_on_time_pct": 100 * sum(row["verified_on_time"] for row in rows) / len(rows),
                "top_operator_request_share_pct": (
                    100 * max(traffic.values()) / sum(traffic.values()) if traffic else None
                ),
            }
        report[policy] = {
            "arms": rates,
            "contrasts": [
                contrast(name, [
                    (a["block_id"], a["verified_on_time"], b["verified_on_time"])
                    for a, b in zip(results[name], results["diverse"])
                ])
                for name in ("solo", "replica")
            ],
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
