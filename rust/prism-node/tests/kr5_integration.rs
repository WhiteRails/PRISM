//! Real multi-node P2P integration tests for KR5 over actual TCP sockets and hybrid PQ channels.

use std::fs::File;
use std::io::BufWriter;
use std::sync::Arc;
use std::time::Duration;

use prism_node::bench::{
    analyze_run_dir, compute_statistics, run_live_migration_experiment, run_poi_benchmark,
    write_sha384_checksums, BenchConfig,
};
use prism_node::crypto::NodeIdentity;
use prism_node::node::{NodeConfig, NodeMode, PrismNode};
use prism_node::poi::{
    generate_graph_problem, LocalVerifierGate, SelectionPolicy, VerificationVerdict,
    VERIFIER_SHORTEST_PATH,
};
use prism_node::protocol::{RpcRequest, RpcResponse, VerificationContract};

#[tokio::test]
async fn test_kr5_decentralization_bootstrap_kill_continuity() {
    let boot_id = Arc::new(NodeIdentity::generate().unwrap());
    let boot = PrismNode::start(
        boot_id,
        NodeConfig {
            listen_addr: "127.0.0.1:0".into(),
            operator_id: "op_boot".into(),
            network_group: "net_a".into(),
            initial_holons: vec!["H1_b0".into()],
            ..NodeConfig::default()
        },
    )
    .await
    .unwrap();
    let boot_addr = boot.advertise_addr.clone();

    let mut nodes = vec![boot.clone()];
    for i in 1..7 {
        let id = Arc::new(NodeIdentity::generate().unwrap());
        let n = PrismNode::start(
            id,
            NodeConfig {
                listen_addr: "127.0.0.1:0".into(),
                operator_id: format!("op_{i}"),
                network_group: format!("net_{}", i % 3),
                ..NodeConfig::default()
            },
        )
        .await
        .unwrap();
        n.bootstrap_join(&[boot_addr.clone()]).await.unwrap();
        nodes.push(n);
    }
    for n in &nodes {
        n.announce_all_to_dht().await;
    }

    let client = PrismNode::start(
        Arc::new(NodeIdentity::generate().unwrap()),
        NodeConfig {
            listen_addr: "127.0.0.1:0".into(),
            operator_id: "op_client".into(),
            capabilities: Vec::new(),
            ..NodeConfig::default()
        },
    )
    .await
    .unwrap();
    client.bootstrap_join(&[boot_addr.clone()]).await.unwrap();

    // KILL the initial bootstrap node
    boot.shutdown();
    tokio::time::sleep(Duration::from_millis(60)).await;

    // Discover surviving providers purely through remaining DHT peers
    let providers = client
        .dht_find_providers("task:shortest_path:medium", 32)
        .await;
    assert!(
        providers.len() >= 5,
        "expected >=5 surviving providers after bootstrap kill, got {}",
        providers.len()
    );
    assert!(
        !providers.iter().any(|p| p.addr == boot_addr),
        "dead bootstrap node should be evicted"
    );

    // Execute 20 locally verified queries after bootstrap shutdown
    let mut gate = LocalVerifierGate::new(client.protocol_signature.clone());
    let mut accepted = 0usize;
    for q in 0..20 {
        let g = generate_graph_problem(500 + q as u64, "medium");
        let contract = VerificationContract::create(
            "shortest_path",
            "medium",
            serde_json::to_value(&g).unwrap(),
            VERIFIER_SHORTEST_PATH,
            65536,
            1.0,
            200.0,
            30.0,
        );
        let target = &providers[q % providers.len()];
        let res = client
            .call_rpc(
                &target.addr,
                RpcRequest::SolveTask {
                    contract: contract.clone(),
                },
                Duration::from_millis(200),
            )
            .await
            .unwrap();
        if let RpcResponse::TaskResult { response } = res.response {
            let out = gate.verify_response(&contract, &response, 25.0);
            if out.verdict == VerificationVerdict::Accepted {
                accepted += 1;
            }
        }
    }
    assert_eq!(accepted, 20, "100% continuity expected on healthy surviving peers");

    for n in nodes {
        n.shutdown();
    }
    client.shutdown();
}

#[tokio::test]
async fn test_kr5_autonomous_live_holon_migration_during_traffic() {
    let slow_node = PrismNode::start(
        Arc::new(NodeIdentity::generate().unwrap()),
        NodeConfig {
            listen_addr: "127.0.0.1:0".into(),
            operator_id: "op_slow".into(),
            network_group: "net_b".into(),
            mode: NodeMode::Slow,
            delay_ms: 140,
            initial_holons: vec!["H1_b2".into()],
            ..NodeConfig::default()
        },
    )
    .await
    .unwrap();
    let slow_addr = slow_node.advertise_addr.clone();

    let healthy_node = PrismNode::start(
        Arc::new(NodeIdentity::generate().unwrap()),
        NodeConfig {
            listen_addr: "127.0.0.1:0".into(),
            operator_id: "op_healthy".into(),
            network_group: "net_c".into(),
            mode: NodeMode::Honest,
            delay_ms: 2,
            initial_holons: Vec::new(),
            ..NodeConfig::default()
        },
    )
    .await
    .unwrap();
    healthy_node
        .bootstrap_join(&[slow_addr.clone()])
        .await
        .unwrap();

    let client = PrismNode::start(
        Arc::new(NodeIdentity::generate().unwrap()),
        NodeConfig {
            listen_addr: "127.0.0.1:0".into(),
            operator_id: "op_client".into(),
            capabilities: Vec::new(),
            ..NodeConfig::default()
        },
    )
    .await
    .unwrap();
    client.bootstrap_join(&[slow_addr.clone()]).await.unwrap();

    let summary = run_live_migration_experiment(
        &client,
        "H1_b2",
        2,
        24,
        45.0,
        Some(healthy_node.advertise_addr.clone()),
    )
    .await;

    assert_eq!(summary.migrations.len(), 1, "summary={summary:?}");
    assert!(summary.migrations[0].ok, "live migration must succeed: {summary:?}");
    assert!(summary.migrations[0].bytes_transferred > 0);
    assert!(summary.pre_timeouts >= 2, "summary={summary:?}");
    assert_eq!(summary.post_timeouts, 0, "summary={summary:?}");
    assert_eq!(summary.post_rejected, 0, "summary={summary:?}");
    assert!(
        summary.post_p95_ms < summary.pre_p95_ms * 0.5,
        "post-migration p95 ({}) should drop sharply vs pre ({})",
        summary.post_p95_ms,
        summary.pre_p95_ms
    );
    assert!(
        summary.post_mean_energy_after < summary.pre_mean_energy_after,
        "post-migration energy ({}) should beat timed-out pre energy ({})",
        summary.post_mean_energy_after,
        summary.pre_mean_energy_after
    );

    slow_node.shutdown();
    healthy_node.shutdown();
    client.shutdown();
}

#[tokio::test]
async fn test_kr5_poi_beats_random_and_latency_and_offline_analyzer_verifies_sha384() {
    let tmp_dir = std::env::temp_dir().join(format!("prism_kr5_test_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let boot = PrismNode::start(
        Arc::new(NodeIdentity::generate().unwrap()),
        NodeConfig {
            listen_addr: "127.0.0.1:0".into(),
            operator_id: "op_honest_0".into(),
            mode: NodeMode::Honest,
            delay_ms: 4,
            ..NodeConfig::default()
        },
    )
    .await
    .unwrap();
    let boot_addr = boot.advertise_addr.clone();

    let mut nodes = vec![boot.clone()];
    let specs = [
        (NodeMode::Honest, 5, "op_honest_1"),
        (NodeMode::Honest, 6, "op_honest_2"),
        (NodeMode::Slow, 130, "op_slow_3"),
        (NodeMode::Hostile, 0, "op_hostile_4"),
        (NodeMode::Hostile, 0, "op_hostile_5"),
        (NodeMode::Hostile, 0, "op_hostile_6"),
    ];
    for (mode, delay_ms, op) in specs {
        let n = PrismNode::start(
            Arc::new(NodeIdentity::generate().unwrap()),
            NodeConfig {
                listen_addr: "127.0.0.1:0".into(),
                operator_id: op.into(),
                mode,
                delay_ms,
                ..NodeConfig::default()
            },
        )
        .await
        .unwrap();
        n.bootstrap_join(&[boot_addr.clone()]).await.unwrap();
        nodes.push(n);
    }
    for n in &nodes {
        n.announce_all_to_dht().await;
    }

    let client = PrismNode::start(
        Arc::new(NodeIdentity::generate().unwrap()),
        NodeConfig {
            listen_addr: "127.0.0.1:0".into(),
            operator_id: "op_client".into(),
            capabilities: Vec::new(),
            ..NodeConfig::default()
        },
    )
    .await
    .unwrap();
    client.bootstrap_join(&[boot_addr.clone()]).await.unwrap();

    let cfg = BenchConfig {
        queries_per_policy: 180,
        block_size: 15,
        policies: vec![
            SelectionPolicy::Random,
            SelectionPolicy::Latency,
            SelectionPolicy::Poi,
        ],
        deadline_ms: 80.0,
        max_requests: 2,
        verifier_budget_ms: 25.0,
        seed: 2026,
        stage_label: "kr5_integration_7node".into(),
    };
    let qfile = File::create(tmp_dir.join("queries.jsonl")).unwrap();
    let mut writer = BufWriter::new(qfile);
    let (rows, wall) = run_poi_benchmark(&client, &cfg, &mut writer).await.unwrap();
    write_sha384_checksums(&tmp_dir, &["queries.jsonl"]).unwrap();

    let (stats, comparisons) = compute_statistics(&rows, &wall);
    let poi_stat = stats.iter().find(|s| s.policy == "poi").unwrap();
    let rnd_stat = stats.iter().find(|s| s.policy == "random").unwrap();
    let lat_stat = stats.iter().find(|s| s.policy == "latency").unwrap();

    assert!(
        poi_stat.success_rate_pct > rnd_stat.success_rate_pct + 5.0,
        "PoI ({:.1}%) should beat random ({:.1}%) by >5pp",
        poi_stat.success_rate_pct,
        rnd_stat.success_rate_pct
    );
    assert!(
        poi_stat.success_rate_pct > lat_stat.success_rate_pct + 20.0,
        "PoI ({:.1}%) should strongly beat latency ({:.1}%) under fast hostile peers",
        poi_stat.success_rate_pct,
        lat_stat.success_rate_pct
    );

    // Offline analyzer must verify SHA-384 and reproduce exact stats
    let (re_stats, re_cmps, verified_files) = analyze_run_dir(&tmp_dir).unwrap();
    assert_eq!(verified_files, 1);
    assert_eq!(re_stats.len(), stats.len());
    assert_eq!(re_cmps.len(), comparisons.len());
    for (a, b) in stats.iter().zip(re_stats.iter()) {
        assert_eq!(a.verified_on_time, b.verified_on_time);
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
    for n in nodes {
        n.shutdown();
    }
    client.shutdown();
}
