"""Unit and integration tests for PRISM v0.2."""

import asyncio
import numpy as np

from prism import (
    AsyncPrismMesh,
    FractalHolon,
    FractalJEPANetwork,
    SimHashLSH,
    generate_sample,
    l2_normalize,
)


def _train_network(
    anchored: bool = True,
    enable_hebbian: bool = True,
    byzantine_child: str | None = None,
    steps: int = 900,
):
    rng = np.random.default_rng(2026)
    net = FractalJEPANetwork(
        dim=24,
        n_bands=4,
        band_dim=4,
        anchored=anchored,
        byzantine_child=byzantine_child,
        seed=42,
    )
    for _ in range(steps):
        comp = rng.choice(["simple", "medium", "complex"], p=[0.4, 0.35, 0.25])
        s_in, s_true = generate_sample(rng, net.dim, net.macro_slice, net.prism, comp)
        net.observe(s_in, s_true, enable_hebbian_migration=enable_hebbian)
    return net, rng


def test_simhash_lsh_locality():
    lsh = SimHashLSH(dim=16, n_bits=16, seed=1)
    rng = np.random.default_rng(1)
    base = l2_normalize(rng.normal(size=16))
    near = l2_normalize(base + rng.normal(0, 0.08, size=16))
    opposite = -base

    assert lsh.hamming_dist(lsh.signature(base), lsh.signature(near)) < lsh.hamming_dist(
        lsh.signature(base), lsh.signature(opposite)
    )


def test_oracle_free_blind_refraction_and_convergence():
    net, rng = _train_network(anchored=True, enable_hebbian=True, steps=1000)

    simple_exits = 0
    simple_nodes = []
    simple_energies = []
    for _ in range(30):
        s_in, s_true = generate_sample(rng, net.dim, net.macro_slice, net.prism, "simple")
        # Strictly blind call without passing s_true!
        res = net.infer_blind(s_in)
        if res["early_exit"]:
            simple_exits += 1
        simple_nodes.append(res["nodes_visited"])
        simple_energies.append(float(np.sum((s_true - res["s_pred"]) ** 2)))

    complex_energies_root = []
    complex_energies_final = []
    complex_nodes = []
    for _ in range(30):
        s_in, s_true = generate_sample(rng, net.dim, net.macro_slice, net.prism, "complex")
        res = net.infer_blind(s_in)
        complex_energies_root.append(float(np.sum((s_true - res["s_root"]) ** 2)))
        complex_energies_final.append(float(np.sum((s_true - res["s_pred"]) ** 2)))
        complex_nodes.append(res["nodes_visited"])

    assert simple_exits >= 25
    assert np.mean(simple_energies) < 0.10
    assert np.mean(simple_nodes) < np.mean(complex_nodes)
    # Adam + Replay drives specialist energy well below root energy without global backprop
    assert np.mean(complex_energies_final) < 0.65 * np.mean(complex_energies_root)


def test_procrustes_cold_start_alignment():
    rng = np.random.default_rng(77)
    dim = 24
    q_anchor, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    rot_q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))

    cold = FractalHolon(
        "H_cold",
        level=1,
        dim=dim,
        band_slice=None,
        machine_id=2,
        anchor_basis=q_anchor[:12],
        internal_rotation=rot_q,
        seed=5,
    )
    cold.W_port = rot_q.T

    calib_in = rng.normal(0, 0.5, size=(32, dim))
    calib_target = np.stack([cold.forward_local(x)[2] for x in calib_in], axis=0)
    before_err = float(
        np.mean([np.sum((cold.forward_local(x)[0] - y) ** 2) for x, y in zip(calib_in, calib_target)])
    )
    after_err = cold.align_procrustes(calib_in, calib_target)

    assert before_err > 1.0
    assert after_err < 1e-8


def test_anchored_protocol_prevents_drift():
    net_anchored, rng_a = _train_network(anchored=True, steps=800)
    net_drift, rng_d = _train_network(anchored=False, steps=800)

    e_anchored = []
    e_drift = []
    for _ in range(25):
        s_in_a, s_true_a = generate_sample(
            rng_a, net_anchored.dim, net_anchored.macro_slice, net_anchored.prism, "simple"
        )
        e_anchored.append(net_anchored.infer(s_in_a, s_true_a, train_local=False)["energy"])

        s_in_d, s_true_d = generate_sample(
            rng_d, net_drift.dim, net_drift.macro_slice, net_drift.prism, "simple"
        )
        e_drift.append(net_drift.infer(s_in_d, s_true_d, train_local=False)["energy"])

    assert np.mean(e_anchored) < 0.15
    assert np.mean(e_drift) > 5.0 * np.mean(e_anchored)


def test_hebbian_migration_reduces_rtt():
    net_hebb, rng_h = _train_network(anchored=True, enable_hebbian=True, steps=800)
    net_static, rng_s = _train_network(anchored=True, enable_hebbian=False, steps=800)

    assert net_hebb.net.migrations > 0
    assert net_static.net.migrations == 0

    rtt_hebb = []
    rtt_static = []
    for _ in range(25):
        s_in_h, _ = generate_sample(rng_h, net_hebb.dim, net_hebb.macro_slice, net_hebb.prism, "complex")
        rtt_hebb.append(net_hebb.infer_blind(s_in_h)["rtt_ms"])

        s_in_s, _ = generate_sample(rng_s, net_static.dim, net_static.macro_slice, net_static.prism, "complex")
        rtt_static.append(net_static.infer_blind(s_in_s)["rtt_ms"])

    assert np.mean(rtt_hebb) < 0.40 * np.mean(rtt_static)


def test_byzantine_peer_isolation_via_canary_probes():
    net, _ = _train_network(anchored=True, byzantine_child="H1_band0_p0", steps=900)
    root_children = net.holons["H0_root"].children
    assert root_children["H1_band0_p0"]["reputation"] < 0.3
    assert root_children["H1_band0_p1"]["reputation"] > root_children["H1_band0_p0"]["reputation"]


def test_vicreg_prevents_representation_collapse():
    net, _ = _train_network(anchored=True, steps=500)
    root = net.holons["H0_root"]
    buf = np.stack(root.buffer, axis=0)
    assert np.mean(np.std(buf, axis=0)) > 0.1


def test_async_p2p_mesh_timeout_and_live_migration():
    net, rng = _train_network(anchored=True, enable_hebbian=False, steps=600)
    mesh = AsyncPrismMesh(net, rtt_scale=0.05, straggler_machine=3, straggler_delay_s=0.12)

    async def _run():
        s_complex, _ = generate_sample(rng, net.dim, net.macro_slice, net.prism, "complex")
        r_before = await mesh.infer_async(s_complex, stage_timeout_s=0.04)
        for hid in ("H1_band0_p0", "H1_band1_p0", "H1_band2_p0", "H1_band3_p0"):
            await mesh.migrate_holon_live(net.holons[hid].machine_id, 0, hid)
        r_after = await mesh.infer_async(s_complex, stage_timeout_s=0.04)
        return r_before, r_after

    r_before, r_after = asyncio.run(_run())
    assert mesh.live_migrations >= 1
    assert not r_after["early_exit"]
    assert r_after["nodes_visited"] >= r_before["nodes_visited"]
