"""Benchmark comparativo de PRISM sobre escenarios anclados, deriva, Hebbian y bizantinos."""

from __future__ import annotations

from typing import Optional
import numpy as np

from prism import FractalJEPANetwork, generate_sample


def run_benchmark(
    anchored: bool,
    enable_hebbian: bool = True,
    byzantine_child: Optional[str] = None,
    label: str = "",
) -> dict:
    rng = np.random.default_rng(2026)
    net = FractalJEPANetwork(
        dim=24,
        n_bands=4,
        band_dim=4,
        anchored=anchored,
        byzantine_child=byzantine_child,
        seed=42,
    )

    for _ in range(1500):
        comp = rng.choice(["simple", "medium", "complex"], p=[0.4, 0.35, 0.25])
        s_in, s_true = generate_sample(rng, net.dim, net.macro_slice, net.prism, comp)
        net.infer(s_in, s_true, train_local=True, enable_hebbian_migration=enable_hebbian)

    stats = {"simple": [], "medium": [], "complex": []}
    for comp in ("simple", "medium", "complex"):
        for _ in range(50):
            s_in, s_true = generate_sample(rng, net.dim, net.macro_slice, net.prism, comp)
            res = net.infer(s_in, s_true, train_local=False, enable_hebbian_migration=False)
            stats[comp].append(res)

    total_holons = len(net.holons)
    summary = {"label": label, "total_holons": total_holons, "migrations": net.net.migrations}
    for comp, rows in stats.items():
        summary[comp] = {
            "energy_root": float(np.mean([r["energy_root"] for r in rows])),
            "energy": float(np.mean([r["energy"] for r in rows])),
            "nodes": float(np.mean([r["nodes_visited"] for r in rows])),
            "rtt_ms": float(np.mean([r["rtt_ms"] for r in rows])),
            "early_exit_pct": 100.0 * float(np.mean([1.0 if r["early_exit"] else 0.0 for r in rows])),
            "max_level": float(np.mean([r["max_level"] for r in rows])),
        }
    if byzantine_child:
        summary["byzantine_rep"] = net.holons["H0_root"].children[byzantine_child]["reputation"]
        honest_peer = byzantine_child.replace("_p0", "_p1")
        summary["honest_rep"] = net.holons["H0_root"].children[honest_peer]["reputation"]
    return summary


def main() -> None:
    print("=== Simulación PRISM (Fractal JEPA P2P sin backprop global) ===\n")

    scenarios = [
        run_benchmark(anchored=True, enable_hebbian=True, label="Con protocolo anclado + Hebbian"),
        run_benchmark(anchored=True, enable_hebbian=False, label="Con protocolo anclado SIN migración Hebbiana"),
        run_benchmark(anchored=False, enable_hebbian=True, label="SIN protocolo anclado (deriva de representación)"),
        run_benchmark(anchored=True, enable_hebbian=True, byzantine_child="H1_band0_p0", label="Con nodo bizantino en H1_band0_p0"),
    ]

    for s in scenarios:
        print(f"--- {s['label']} (holones totales: {s['total_holons']}, migraciones: {s['migrations']}) ---")
        for comp in ("simple", "medium", "complex"):
            c = s[comp]
            print(
                f"  [{comp:7s}] E_root={c['energy_root']:.4f} -> E_final={c['energy']:.4f} "
                f"| nodos={c['nodes']:.2f}/{s['total_holons']} | nivel={c['max_level']:.2f} "
                f"| early_exit={c['early_exit_pct']:5.1f}% | RTT={c['rtt_ms']:6.2f} ms"
            )
        if "byzantine_rep" in s:
            print(
                f"  -> Reputación BGP raíz: bizantino={s['byzantine_rep']:.3f} vs par honesto={s['honest_rep']:.3f}"
            )
        print()


if __name__ == "__main__":
    main()
