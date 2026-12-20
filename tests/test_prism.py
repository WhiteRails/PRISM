"""Unit and integration tests for PRISM Fractal JEPA P2P."""

import numpy as np

from prism import FractalJEPANetwork, SimHashLSH, generate_sample, l2_normalize


def _train_network(anchored: bool = True, enable_hebbian: bool = True, byzantine_child: str | None = None):
    rng = np.random.default_rng(2026)
    net = FractalJEPANetwork(
        dim=24,
        n_bands=4,
        band_dim=4,
        anchored=anchored,
        byzantine_child=byzantine_child,
        seed=42,
    )
    for _ in range(900):
        comp = rng.choice(["simple", "medium", "complex"], p=[0.4, 0.35, 0.25])
        s_in, s_true = generate_sample(rng, net.dim, net.macro_slice, net.prism, comp)
        net.infer(s_in, s_true, train_local=True, enable_hebbian_migration=enable_hebbian)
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


def test_conditional_compute_and_energy_reduction():
    net, rng = _train_network(anchored=True, enable_hebbian=True)

    simple_exits = 0
    simple_nodes = []
    for _ in range(25):
        s_in, s_true = generate_sample(rng, net.dim, net.macro_slice, net.prism, "simple")
        res = net.infer(s_in, s_true, train_local=False, enable_hebbian_migration=False)
        if res["early_exit"]:
            simple_exits += 1
        simple_nodes.append(res["nodes_visited"])

    complex_energies_root = []
    complex_energies_final = []
    complex_nodes = []
    for _ in range(25):
        s_in, s_true = generate_sample(rng, net.dim, net.macro_slice, net.prism, "complex")
        res = net.infer(s_in, s_true, train_local=False, enable_hebbian_migration=False)
        complex_energies_root.append(res["energy_root"])
        complex_energies_final.append(res["energy"])
        complex_nodes.append(res["nodes_visited"])

    assert simple_exits >= 22
    assert np.mean(simple_nodes) < np.mean(complex_nodes)
    assert np.mean(complex_energies_final) < np.mean(complex_energies_root)


def test_anchored_protocol_prevents_drift():
    net_anchored, rng_a = _train_network(anchored=True)
    net_drift, rng_d = _train_network(anchored=False)

    e_anchored = []
    e_drift = []
    for _ in range(25):
        s_in_a, s_true_a = generate_sample(rng_a, net_anchored.dim, net_anchored.macro_slice, net_anchored.prism, "simple")
        e_anchored.append(net_anchored.infer(s_in_a, s_true_a, train_local=False)["energy"])

        s_in_d, s_true_d = generate_sample(rng_d, net_drift.dim, net_drift.macro_slice, net_drift.prism, "simple")
        e_drift.append(net_drift.infer(s_in_d, s_true_d, train_local=False)["energy"])

    assert np.mean(e_anchored) < 0.2
    assert np.mean(e_drift) > 5.0 * np.mean(e_anchored)


def test_hebbian_migration_reduces_rtt():
    net_hebb, rng_h = _train_network(anchored=True, enable_hebbian=True)
    net_static, rng_s = _train_network(anchored=True, enable_hebbian=False)

    assert net_hebb.net.migrations > 0
    assert net_static.net.migrations == 0

    rtt_hebb = []
    rtt_static = []
    for _ in range(25):
        s_in_h, s_true_h = generate_sample(rng_h, net_hebb.dim, net_hebb.macro_slice, net_hebb.prism, "complex")
        rtt_hebb.append(net_hebb.infer(s_in_h, s_true_h, train_local=False)["rtt_ms"])

        s_in_s, s_true_s = generate_sample(rng_s, net_static.dim, net_static.macro_slice, net_static.prism, "complex")
        rtt_static.append(net_static.infer(s_in_s, s_true_s, train_local=False)["rtt_ms"])

    assert np.mean(rtt_hebb) < 0.35 * np.mean(rtt_static)


def test_byzantine_peer_isolation():
    net, _ = _train_network(anchored=True, byzantine_child="H1_band0_p0")
    root_children = net.holons["H0_root"].children
    assert root_children["H1_band0_p0"]["reputation"] < 0.3
    assert root_children["H1_band0_p1"]["reputation"] > root_children["H1_band0_p0"]["reputation"]


def test_vicreg_prevents_representation_collapse():
    net, _ = _train_network(anchored=True)
    root = net.holons["H0_root"]
    buf = np.stack(root.buffer, axis=0)
    assert np.mean(np.std(buf, axis=0)) > 0.1
