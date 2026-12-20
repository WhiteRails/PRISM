"""Unit and integration tests for Proof of Intelligence (PoI) in PRISM (WhiteRails/PRISM#1)."""

import time
import numpy as np
import pytest

from prism import (
    DelegationBudget,
    FractalJEPANetwork,
    KeyIdentity,
    LatentEnergyVerifier,
    PartitionSpec,
    PoIClientVerifier,
    PoISpecialistSelector,
    SecurityPolicy,
    ShortestPathVerifier,
    SignedResponse,
    VerificationContract,
    false_acceptance_bound,
    generate_sample,
    run_falsification_experiment,
    simulate_burst_saturation,
    simulate_partitioned_queues,
)


def test_section_2_2_shortest_path_verifier_and_contract_gating():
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
    attacker = KeyIdentity()
    client = PoIClientVerifier()

    contract = VerificationContract.create(
        domain="graphs",
        difficulty="standard",
        problem_statement=problem,
        verifier_id=ShortestPathVerifier.verifier_id,
        max_bytes=4096,
        max_cost=1.0,
        deadline_ms=200.0,
        ttl_s=60.0,
    )
    ans = {"path": ["A", "B", "D"], "distance": 37}
    cert = {"labels": {"A": 0, "B": 10, "C": 14, "D": 37}}
    resp = SignedResponse.create_signed(specialist, contract, ans, cert, latency_ms=25.0, cost=0.3)

    # Wrong public key -> rejected BEFORE verifier runs
    v_bad_sig = client.evaluate(contract, resp, attacker.pub_bytes)
    assert not v_bad_sig.accepted
    assert v_bad_sig.status == "rejected_signature"
    assert not v_bad_sig.verifier_ran

    # Expired contract -> rejected BEFORE verifier runs
    v_exp = client.evaluate(contract, resp, specialist.pub_bytes, now=contract.expires_at + 1.0)
    assert not v_exp.accepted
    assert v_exp.status == "rejected_contract"
    assert not v_exp.verifier_ran

    # Exhausted local verifier budget -> explicitly preserved as pending_verification
    v_pend = client.evaluate(contract, resp, specialist.pub_bytes, verifier_budget_exhausted=True)
    assert not v_pend.accepted
    assert v_pend.status == "pending_verification"
    assert not v_pend.verifier_ran

    # Valid optimal proof -> accepted
    v_ok = client.evaluate(contract, resp, specialist.pub_bytes)
    assert v_ok.accepted
    assert v_ok.status == "accepted"
    assert v_ok.verifier_ran

    # Replay of same task_id -> rejected
    v_rep = client.evaluate(contract, resp, specialist.pub_bytes)
    assert not v_rep.accepted
    assert v_rep.status == "rejected_replay"

    # Suboptimal path (length 45) -> dual inequality violated -> rejected by verifier
    c2 = VerificationContract.create(
        domain="graphs",
        difficulty="standard",
        problem_statement=problem,
        verifier_id=ShortestPathVerifier.verifier_id,
    )
    resp_sub = SignedResponse.create_signed(
        specialist,
        c2,
        {"path": ["A", "C", "D"], "distance": 45},
        {"labels": {"A": 0, "B": 10, "C": 15, "D": 45}},
    )
    v_sub = client.evaluate(c2, resp_sub, specialist.pub_bytes)
    assert not v_sub.accepted
    assert v_sub.status == "rejected_verifier"


def test_prism_holon_latent_energy_poi_bridge():
    rng = np.random.default_rng(7)
    net = FractalJEPANetwork(dim=24, n_bands=4, band_dim=4, anchored=True, seed=42)
    for _ in range(200):
        s_in, s_true = generate_sample(rng, net.dim, net.macro_slice, net.prism, "simple")
        net.observe(s_in, s_true, enable_hebbian_migration=False)

    s_in, s_true = generate_sample(rng, net.dim, net.macro_slice, net.prism, "simple")
    s_pred, disagree, _ = net.holons["H0_root"].forward_local(s_in)

    specialist = KeyIdentity()
    client = PoIClientVerifier()
    contract = VerificationContract.create(
        domain="prism-macro",
        difficulty="simple",
        problem_statement={
            "protocol_signature": net.protocol_signature,
            "max_norm": 8.0,
            "max_disagreement": 0.25,
            "s_true": s_true.tolist(),
            "max_energy": 0.25,
        },
        verifier_id=LatentEnergyVerifier.verifier_id,
    )
    resp = SignedResponse.create_signed(
        specialist,
        contract,
        {"s_pred": s_pred.tolist()},
        {"protocol_signature": net.protocol_signature, "epistemic_disagreement": disagree},
    )
    assert client.evaluate(contract, resp, specialist.pub_bytes).accepted


def test_section_3_1_laplace_scoring_and_sybil_capped_exploration():
    sel = PoISpecialistSelector(window_size=100, explore_rate=0.10, seed=11)
    # 90/100 must score higher than 3/3 at equal cost and latency (explicit property in Section 3.1)
    for i in range(100):
        sel.record_outcome("math", "hard", "k_90_100", i < 90, 50.0, 200.0, 0.2, 1.0)
    for _ in range(3):
        sel.record_outcome("math", "hard", "k_3_3", True, 50.0, 200.0, 0.2, 1.0)

    s_90 = sel.score("math", "hard", "k_90_100")
    s_3 = sel.score("math", "hard", "k_3_3")
    assert s_90 > s_3

    # Flood with 500 Sybil keys: aggregate exploration must remain capped <= ~10%
    sybils = [f"sybil_{i}" for i in range(500)]
    candidates = ["k_90_100"] + sybils
    explorations = 0
    for _ in range(300):
        _, was_exp = sel.select("math", "hard", candidates, count=1)
        if was_exp:
            explorations += 1
    assert explorations / 300.0 <= 0.11


def test_section_4_security_policy_key_rotation_and_bound():
    policy = SecurityPolicy()
    assert policy.negotiate("TLS1.3-X25519MLKEM768+AES256GCM+ML-DSA-65+SHA384")
    with pytest.raises(ValueError, match="downgraded or prohibited"):
        policy.negotiate("TLS1.2-RSA1024")
    with pytest.raises(ValueError, match="downgraded or prohibited"):
        policy.negotiate("NONE")

    old_id = KeyIdentity()
    new_id = KeyIdentity()
    rec = old_id.create_rotation(new_id)
    assert KeyIdentity.verify_rotation(rec, old_id.pub_bytes, last_seen_counter=0)
    # Replay of same counter must fail monotonic check
    assert not KeyIdentity.verify_rotation(rec, old_id.pub_bytes, last_seen_counter=1)
    # Tampered signature fails
    bad_rec = old_id.create_rotation(new_id)
    bad_rec.sig_by_old = b"\x00" * len(bad_rec.sig_by_old)
    assert not KeyIdentity.verify_rotation(bad_rec, old_id.pub_bytes, last_seen_counter=1)

    assert false_acceptance_bound(10, 1e-4) == pytest.approx(1e-3)
    assert false_acceptance_bound(1000, 0.01) == 1.0


def test_section_5_1_exact_table_1_reproduction():
    expected = {
        60: (9_650_000, 7_450_000, 43.57),
        30: (13_400_000, 3_700_000, 21.64),
        5: (16_525_000, 575_000, 3.36),
        0: (17_100_000, 0, 0.00),
    }
    for delay, (exp_proc, exp_drop, exp_loss) in expected.items():
        r = simulate_burst_saturation(activation_delay_s=delay)
        assert r["total_tasks"] == 17_100_000
        assert r["processed"] == exp_proc
        assert r["dropped"] == exp_drop
        assert round(r["loss_pct"], 2) == exp_loss


def test_section_5_2_partitioned_queues_localized_drop():
    parts = [
        PartitionSpec("translation-us", "us-east", 10_000, 1, 20_000, 30_000, 30_000, 5, verify_cpu_units=0.5),
        PartitionSpec("geometry-eu", "eu-west", 5_000, 10, 6_000, 50_000, 20_000, 15, verify_cpu_units=4.0),
    ]
    res = simulate_partitioned_queues(parts, local_verifier_budget_per_s=120_000.0)
    assert res["translation-us"]["dropped"] == 0
    assert res["geometry-eu"]["dropped"] > 0


def test_section_6_1_delegation_budget_recipient_bound_and_disconnect():
    budget = DelegationBudget(max_tasks=5, max_bytes=10_000, max_cost=2.0, max_depth=2)
    a1 = budget.issue_allowance("peer_A", tasks=3, n_bytes=6_000, cost=1.2, current_depth=0)
    assert a1 is not None
    # Cannot double-spend remaining budget across a second branch
    assert budget.issue_allowance("peer_B", tasks=3, n_bytes=6_000, cost=1.2, current_depth=0) is None
    # Depth cap enforced
    assert budget.issue_allowance("peer_B", tasks=1, n_bytes=1_000, cost=0.1, current_depth=2) is None
    # Recipient binding enforced
    assert not a1.consume("peer_B", tasks=1, n_bytes=100, cost=0.1)
    assert a1.consume("peer_A", tasks=2, n_bytes=2_000, cost=0.5)
    # Disconnect immediately revokes allowances and halts new issuances
    budget.disconnect()
    assert not a1.consume("peer_A", tasks=1, n_bytes=100, cost=0.1)
    assert budget.issue_allowance("peer_B", tasks=1, n_bytes=100, cost=0.1, current_depth=0) is None


def test_section_6_2_falsification_poi_beats_random_and_latency():
    r_rand = run_falsification_experiment("random", n_tasks=600, hostile_fraction=0.45, churn_rate=0.05, seed=2026)
    r_lat = run_falsification_experiment("latency", n_tasks=600, hostile_fraction=0.45, churn_rate=0.05, seed=2026)
    r_poi = run_falsification_experiment("poi_section3", n_tasks=600, hostile_fraction=0.45, churn_rate=0.05, seed=2026)

    assert r_poi["on_time_verified_success"] > r_rand["on_time_verified_success"] + 0.15
    assert r_poi["on_time_verified_success"] > r_lat["on_time_verified_success"] + 0.30
    assert r_poi["bytes_per_success"] < r_rand["bytes_per_success"]


def test_domain_fallback_prior_improves_novel_tasks_and_preserves_newcomers():
    sel = PoISpecialistSelector(window_size=100, explore_rate=0.10, use_domain_fallback=True, seed=11)
    # Newcomer with zero domain history gets exact neutral 0.5 prior
    assert sel.score("geometry", "novel_99", "k_newcomer") == pytest.approx(0.5)

    # Known hostile key in domain gets deprioritized on a brand-new unseen difficulty bucket
    for _ in range(8):
        sel.record_outcome("geometry", "standard", "k_hostile", False, 30.0, 260.0, 0.05, 1.0)
        sel.record_outcome("geometry", "standard", "k_honest", True, 80.0, 260.0, 0.20, 1.0)
    assert sel.score("geometry", "novel_99", "k_honest") > sel.score("geometry", "novel_99", "k_newcomer")
    assert sel.score("geometry", "novel_99", "k_newcomer") > sel.score("geometry", "novel_99", "k_hostile")

    # Paired novel-tasks benchmark (seed=2026, n_tasks=800, 100% novel, 40% hostile)
    r_rand = run_falsification_experiment(
        "random", n_tasks=800, hostile_fraction=0.40, churn_rate=0.05, novel_task_fraction=1.0, seed=2026
    )
    r_base = run_falsification_experiment(
        "poi_section3", n_tasks=800, hostile_fraction=0.40, churn_rate=0.05, novel_task_fraction=1.0, seed=2026
    )
    r_fb = run_falsification_experiment(
        "poi_domain_fallback", n_tasks=800, hostile_fraction=0.40, churn_rate=0.05, novel_task_fraction=1.0, seed=2026
    )
    assert r_fb["on_time_verified_success"] > r_base["on_time_verified_success"] + 0.08
    assert r_fb["on_time_verified_success"] > r_rand["on_time_verified_success"] + 0.05
    assert r_fb["bytes_per_success"] < r_rand["bytes_per_success"]

