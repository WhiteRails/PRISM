"""Unit and integration tests for PRISM v0.2."""

import asyncio
import numpy as np
import pytest

from prism import (
    AsyncPrismMesh,
    BilinearIntentRouter,
    FractalHolon,
    FractalJEPANetwork,
    SIGReg,
    SimHashLSH,
    cosine_sim,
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


def test_ema_teacher_tracks_slowly():
    net, rng = _train_network(anchored=True, enable_hebbian=False, steps=200)
    root = net.holons["H0_root"]
    s_in, _ = generate_sample(rng, net.dim, net.macro_slice, net.prism, "simple")
    s_student, _, _ = root.forward_local(s_in)
    s_teacher = root.forward_teacher(s_in)
    # EMA teacher tracks student closely without being bit-identical
    diff = float(np.linalg.norm(s_student - s_teacher))
    assert 0.0 < diff < 0.5


def test_centered_prototype_objective_patch_ce():
    rng = np.random.default_rng(2026)
    net = FractalJEPANetwork(
        dim=24,
        n_bands=4,
        band_dim=4,
        anchored=True,
        objective="patch_ce",
        seed=42,
    )
    for _ in range(700):
        comp = rng.choice(["simple", "medium", "complex"], p=[0.4, 0.35, 0.25])
        s_in, s_true = generate_sample(rng, net.dim, net.macro_slice, net.prism, comp)
        net.observe(s_in, s_true, enable_hebbian_migration=True)

    root = net.holons["H0_root"]
    assert root.proto_head is not None
    assert float(np.linalg.norm(root.proto_head.center)) > 0.0
    assert np.isfinite(root.last_proto_ce)

    e_root, e_final = [], []
    for _ in range(25):
        s_in, s_true = generate_sample(rng, net.dim, net.macro_slice, net.prism, "complex")
        res = net.infer(s_in, s_true, train_local=False)
        e_root.append(res["energy_root"])
        e_final.append(res["energy"])
    assert np.mean(e_final) < 0.70 * np.mean(e_root)


def test_visible_context_preservation_and_protocol_signature():
    net, rng = _train_network(anchored=True, enable_hebbian=False, steps=400)
    h1 = net.holons["H1_band0_p0"]
    s_in, _ = generate_sample(rng, net.dim, net.macro_slice, net.prism, "medium")
    s_out, _, _ = h1.forward_local(s_in)
    ms, me = net.macro_slice
    # Dual loss with context_weight=0.5 keeps visible trunk coordinates intact
    trunk_drift = float(np.mean((s_out[ms:me] - s_in[ms:me]) ** 2))
    assert trunk_drift < 0.02

    # Protocol signature verification rejects mismatched/forged weight blobs during P2P migration
    mesh = AsyncPrismMesh(net, rtt_scale=0.01)
    blob = h1.export_weights()
    assert blob["protocol_signature"] == net.protocol_signature

    forged = dict(blob)
    forged["protocol_signature"] = "0" * 64
    with pytest.raises(ValueError, match="Protocol signature mismatch"):
        mesh.nodes[0].install_from_blob(forged)


def test_sigreg_analytical_gradient_matches_finite_diff():
    rng = np.random.default_rng(123)
    sigreg = SIGReg(knots=17, num_proj=24, seed=7)
    batch = rng.normal(0, 0.8, size=(12, 8))
    dirs = rng.normal(size=(8, 24))
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True)

    loss, grad = sigreg.loss_and_grad_last(batch, directions=dirs)
    assert loss >= 0.0

    eps = 1e-6
    num_grad = np.zeros(8)
    for j in range(8):
        b_plus = batch.copy()
        b_minus = batch.copy()
        b_plus[-1, j] += eps
        b_minus[-1, j] -= eps
        l_plus, _ = sigreg.loss_and_grad_last(b_plus, directions=dirs)
        l_minus, _ = sigreg.loss_and_grad_last(b_minus, directions=dirs)
        num_grad[j] = (l_plus - l_minus) / (2.0 * eps)

    assert np.allclose(grad, num_grad, atol=1e-5, rtol=1e-4)

    # Collapsed constant batch must have much higher SIGReg loss than isotropic normal
    collapsed = np.zeros((32, 8))
    iso = rng.normal(0, 1.0, size=(32, 8))
    l_col, _ = sigreg.loss_and_grad_last(collapsed, directions=dirs)
    l_iso, _ = sigreg.loss_and_grad_last(iso, directions=dirs)
    assert l_col > 3.0 * l_iso


def test_bilinear_intent_router_learns_direct_routing():
    rng = np.random.default_rng(19)
    router = BilinearIntentRouter(dim=16, hidden=24, seed=3)
    z = rng.normal(0, 0.5, size=16)
    m = np.zeros(16)
    m[4:8] = 1.0
    target = l2_normalize(np.concatenate([np.zeros(8), np.ones(4), np.zeros(4)]))

    sim_before = cosine_sim(router.route(z, m), target)
    for _ in range(80):
        router.learn(z, m, target, lr=0.05)
    sim_after = cosine_sim(router.route(z, m), target)
    assert sim_after > sim_before + 0.35


def test_guarded_refraction_switches_from_uncertain_peer():
    net, rng = _train_network(anchored=True, enable_hebbian=False, steps=500)
    root = net.holons["H0_root"]

    # Pick a sample that activates at least one band in blind inference
    s_complex = None
    for _ in range(20):
        cand, _ = generate_sample(rng, net.dim, net.macro_slice, net.prism, "complex")
        prev = net.infer_blind(cand, guarded=False)
        if prev["chosen_peers"]:
            s_complex = cand
            top_b, top_id, _ = prev["chosen_peers"][0]
            break
    assert s_complex is not None

    # Keep top_id ranked first via higher reputation, then spike its epistemic disagreement
    sibling_id = top_id.replace("_p0", "_p1") if "_p0" in top_id else top_id.replace("_p1", "_p0")
    root.children[top_id]["reputation"] = 0.85
    root.children[sibling_id]["reputation"] = 0.55
    net.holons[top_id].head_a.b2 += 1.0
    net.holons[top_id].head_b.b2 -= 1.0

    res_guarded = net.infer_blind(s_complex, guarded=True)
    assert res_guarded["guarded_checks"] >= 1
    assert res_guarded["guarded_switches"] >= 1


