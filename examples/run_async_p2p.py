"""Async P2P execution demo: parallel branch refraction, straggler timeouts, and live weight migration."""

from __future__ import annotations

import asyncio
import numpy as np

from prism import AsyncPrismMesh, FractalJEPANetwork, generate_sample


async def run_async_demo() -> None:
    rng = np.random.default_rng(2026)
    net = FractalJEPANetwork(dim=24, n_bands=4, band_dim=4, anchored=True, seed=42)

    for _ in range(900):
        comp = rng.choice(["simple", "medium", "complex"], p=[0.4, 0.35, 0.25])
        s_in, s_true = generate_sample(rng, net.dim, net.macro_slice, net.prism, comp)
        net.observe(s_in, s_true, enable_hebbian_migration=False)

    # Pick a sample and find which remote machine handles one of its active branches
    s_complex, y_complex = generate_sample(rng, net.dim, net.macro_slice, net.prism, "complex")
    preview = net.infer_blind(s_complex)
    straggler_m = preview["chosen_peers"][0][2] if preview["chosen_peers"] else 3

    # Create async mesh where that active remote machine is a slow straggler (150 ms)
    mesh = AsyncPrismMesh(net, rtt_scale=0.1, straggler_machine=straggler_m, straggler_delay_s=0.15)

    s_simple, y_simple = generate_sample(rng, net.dim, net.macro_slice, net.prism, "simple")
    r_simple = await mesh.infer_async(s_simple, stage_timeout_s=0.05)
    e_simple = float(np.sum((y_simple - r_simple["s_pred"]) ** 2))

    r_before = await mesh.infer_async(s_complex, stage_timeout_s=0.05)
    e_before = float(np.sum((y_complex - r_before["s_pred"]) ** 2))

    # Live Hebbian migration: serialize and move all Level-1 and Level-2 specialists to machine 0
    for hid, holon in list(net.holons.items()):
        if holon.level >= 1:
            await mesh.migrate_holon_live(holon.machine_id, 0, hid)

    r_after = await mesh.infer_async(s_complex, stage_timeout_s=0.05)
    e_after = float(np.sum((y_complex - r_after["s_pred"]) ** 2))

    print("=== PRISM Async P2P Runtime ===")
    print(f"Simple  (early_exit={r_simple['early_exit']}): E={e_simple:.4f}, wall={r_simple['wall_ms']:.2f} ms")
    print(
        f"Complex BEFORE live migration (straggler machine={straggler_m}, timeouts={r_before['timed_out_branches']}): "
        f"E={e_before:.4f}, wall={r_before['wall_ms']:.2f} ms"
    )
    print(
        f"Complex AFTER  live migration (migrations={mesh.live_migrations}, timeouts={r_after['timed_out_branches']}): "
        f"E={e_after:.4f}, wall={r_after['wall_ms']:.2f} ms"
    )


if __name__ == "__main__":
    asyncio.run(run_async_demo())
