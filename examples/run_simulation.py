"""Comparative benchmark for PRISM v0.2 (Oracle-free refraction, Adam+Replay, Procrustes, Canary probes)."""

from __future__ import annotations

from typing import Optional
import numpy as np

from prism import FractalHolon, FractalJEPANetwork, generate_sample


def run_benchmark(
    anchored: bool,
    enable_hebbian: bool = True,
    byzantine_child: Optional[str] = None,
    objective: str = "continuous_l1",
    regularizer: str = "sigreg",
    guarded: bool = False,
    label: str = "",
) -> dict:
    rng = np.random.default_rng(2026)
    net = FractalJEPANetwork(
        dim=24,
        n_bands=4,
        band_dim=4,
        anchored=anchored,
        byzantine_child=byzantine_child,
        objective=objective,
        regularizer=regularizer,
        seed=42,
    )

    for _ in range(1000):
        comp = rng.choice(["simple", "medium", "complex"], p=[0.4, 0.35, 0.25])
        s_in, s_true = generate_sample(rng, net.dim, net.macro_slice, net.prism, comp)
        net.observe(s_in, s_true, enable_hebbian_migration=enable_hebbian)

    # Evaluation runs STRICTLY BLIND (infer_blind never sees s_true; s_true only scores MSE afterward)
    stats = {"simple": [], "medium": [], "complex": []}
    for comp in ("simple", "medium", "complex"):
        for _ in range(50):
            s_in, s_true = generate_sample(rng, net.dim, net.macro_slice, net.prism, comp)
            res = net.infer(s_in, s_true, train_local=False, guarded=guarded)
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


def demo_procrustes_cold_start() -> None:
    rng = np.random.default_rng(77)
    dim = 24
    q_anchor, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    rot_q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))

    # Cold-start holon whose internal latent space is rotated by an arbitrary orthogonal matrix rot_q
    cold = FractalHolon(
        "H_cold_start",
        level=1,
        dim=dim,
        band_slice=None,
        machine_id=2,
        anchor_basis=q_anchor[:12],
        internal_rotation=rot_q,
        seed=9,
    )
    # Deliberately misalign W_port initially as if coming from a foreign latent space
    cold.W_port = rot_q.T

    calib_in = rng.normal(0, 0.5, size=(32, dim))
    calib_target = np.stack([cold.forward_local(x)[2] for x in calib_in], axis=0)

    before_err = float(
        np.mean([np.sum((cold.forward_local(x)[0] - y) ** 2) for x, y in zip(calib_in, calib_target)])
    )
    after_err = cold.align_procrustes(calib_in, calib_target)
    print(f"--- Alineación en frío (Procrustes ortogonal, nodo rotado 24D) ---")
    print(f"  Error de protocolo antes={before_err:.4f} -> después={after_err:.6e}\n")


def main() -> None:
    print("=== PRISM v0.4 Simulation (Oracle-Free + SIGReg + Bilinear Router + Guarded Refraction + EMA) ===\n")

    scenarios = [
        run_benchmark(anchored=True, enable_hebbian=True, objective="continuous_l1", regularizer="sigreg", label="Anchored + Hebbian (SIGReg + continuous_l1 + EMA)"),
        run_benchmark(anchored=True, enable_hebbian=True, objective="continuous_l1", regularizer="sigreg", guarded=True, label="Anchored + Hebbian + Guarded Refraction"),
        run_benchmark(anchored=True, enable_hebbian=True, objective="patch_ce", regularizer="sigreg", label="Anchored + Hebbian (SIGReg + patch_ce prototypes)"),
        run_benchmark(anchored=True, enable_hebbian=False, objective="continuous_l1", regularizer="sigreg", label="Anchored WITHOUT Hebbian migration"),
        run_benchmark(anchored=False, enable_hebbian=True, objective="continuous_l1", regularizer="sigreg", label="UNANCHORED (Cayley rotational drift)"),
        run_benchmark(anchored=True, enable_hebbian=True, byzantine_child="H1_band0_p0", guarded=True, label="Byzantine peer H1_band0_p0 (Canary + Guarded)"),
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

    demo_procrustes_cold_start()


if __name__ == "__main__":
    main()
