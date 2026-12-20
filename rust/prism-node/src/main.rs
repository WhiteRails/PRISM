//! `prism-node` — Single-command Rust P2P node and KR5 benchmark suite for PRISM + PoI.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use clap::{Parser, Subcommand};

use prism_node::bench::{
    analyze_run_dir, collect_cluster_manifests, compute_statistics, run_live_migration_experiment,
    run_poi_benchmark, write_sha384_checksums, BenchConfig, DecentralizationSummary,
    Kr5RunSummary, FROZEN_DECENTRALIZATION_CONTINUITY_PCT,
};
use prism_node::crypto::NodeIdentity;
use prism_node::holon::default_holon_ids;
use prism_node::node::{NodeConfig, NodeMode, PrismNode};
use prism_node::poi::{
    generate_graph_problem, LocalVerifierGate, SelectionPolicy, VerificationVerdict,
    VERIFIER_SHORTEST_PATH,
};
use prism_node::protocol::{RpcRequest, RpcResponse, VerificationContract};

#[derive(Parser)]
#[command(
    name = "prism-node",
    version,
    about = "PRISM + PoI KR5 Real Decentralized P2P Node (Kademlia DHT + Hybrid PQ + Live Holon Migration)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Start an initial bootstrap seed node (can be disconnected after DHT convergence).
    Bootstrap {
        #[arg(long, default_value = "0.0.0.0:7001")]
        listen: String,
        #[arg(long)]
        advertise: Option<String>,
        #[arg(long, default_value = "op_bootstrap")]
        operator_id: String,
        #[arg(long, default_value = "net_a")]
        network_group: String,
        #[arg(long, default_value = "honest")]
        mode: String,
        #[arg(long, default_value_t = 0)]
        delay_ms: u64,
        #[arg(long, default_value_t = 64)]
        max_concurrency: usize,
        #[arg(long, default_value = "H1_b0")]
        holons: String,
        #[arg(long)]
        identity_file: Option<PathBuf>,
        /// Local executable that reads a graph and emits an answer and certificate as JSON.
        #[arg(long)]
        specialist_command: Option<PathBuf>,
        /// Local V-JEPA continuation specialist executable.
        #[arg(long)]
        video_specialist_command: Option<PathBuf>,
    },
    /// Join an existing PRISM + PoI P2P network with a single command.
    Join {
        /// One or more bootstrap peer addresses (comma-separated or repeated)
        #[arg(long, value_delimiter = ',', required = true)]
        bootstrap: Vec<String>,
        #[arg(long, default_value = "0.0.0.0:0")]
        listen: String,
        #[arg(long)]
        advertise: Option<String>,
        #[arg(long)]
        relay: Option<String>,
        #[arg(long, default_value = "op_community")]
        operator_id: String,
        #[arg(long, default_value = "net_community")]
        network_group: String,
        #[arg(long, default_value = "honest")]
        mode: String,
        #[arg(long, default_value_t = 0)]
        delay_ms: u64,
        #[arg(long, default_value_t = 64)]
        max_concurrency: usize,
        #[arg(long, default_value = "H1_b1")]
        holons: String,
        #[arg(long)]
        identity_file: Option<PathBuf>,
        /// Local executable that reads a graph and emits an answer and certificate as JSON.
        #[arg(long)]
        specialist_command: Option<PathBuf>,
        /// Local V-JEPA continuation specialist executable.
        #[arg(long)]
        video_specialist_command: Option<PathBuf>,
    },
    /// Run the KR5 benchmark (10,000 queries default) against a live P2P network and emit raw JSONL + SHA-384 logs.
    Bench {
        #[arg(long, value_delimiter = ',', required = true)]
        bootstrap: Vec<String>,
        #[arg(long, default_value_t = 10000)]
        queries: usize,
        #[arg(long, default_value_t = 50)]
        block_size: usize,
        #[arg(long, default_value = "random,latency,poi")]
        policies: String,
        #[arg(long, default_value_t = 120.0)]
        deadline_ms: f64,
        #[arg(long, default_value_t = 2)]
        max_requests: usize,
        #[arg(long, default_value_t = 2026)]
        seed: u64,
        #[arg(long, default_value = "kr5_live")]
        stage_label: String,
        #[arg(long, default_value = "./kr5_output")]
        out_dir: PathBuf,
        #[arg(long)]
        migrate_holon: Option<String>,
    },
    /// Deterministically verify SHA-384 checksums and recompute KR5 tables & 95% CIs from raw JSONL logs.
    Analyze {
        #[arg(long)]
        in_dir: PathBuf,
    },
    /// Local multi-node validation over real TCP sockets (1 host, NOT a substitute for 7 physical computers on 3 networks).
    LocalCluster {
        #[arg(long, default_value_t = 7)]
        nodes: usize,
        #[arg(long, default_value_t = 600)]
        queries: usize,
        #[arg(long, default_value_t = 30)]
        block_size: usize,
        #[arg(long, default_value_t = 80.0)]
        deadline_ms: f64,
        #[arg(long, default_value_t = 2026)]
        seed: u64,
        #[arg(long, default_value = "./kr5_local_validation")]
        out_dir: PathBuf,
    },
}

fn parse_csv_nonempty(s: &str) -> Vec<String> {
    s.split(',')
        .map(|x| x.trim().to_string())
        .filter(|x| !x.is_empty())
        .collect()
}

fn load_identity(path: Option<PathBuf>) -> Result<Arc<NodeIdentity>, String> {
    match path {
        Some(p) => NodeIdentity::load_or_create(&p)
            .map(Arc::new)
            .map_err(|e| e.to_string()),
        None => NodeIdentity::generate()
            .map(Arc::new)
            .map_err(|e| e.to_string()),
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Bootstrap {
            listen,
            advertise,
            operator_id,
            network_group,
            mode,
            delay_ms,
            max_concurrency,
            holons,
            identity_file,
            specialist_command,
            video_specialist_command,
        } => {
            let identity = load_identity(identity_file)?;
            let cfg = NodeConfig {
                listen_addr: listen,
                advertise_addr: advertise,
                operator_id,
                network_group,
                relay_addr: None,
                mode: NodeMode::from_str_name(&mode),
                delay_ms,
                max_concurrency,
                initial_holons: parse_csv_nonempty(&holons),
                specialist_command,
                video_specialist_command,
                ..NodeConfig::default()
            };
            let node = PrismNode::start(identity, cfg).await?;
            node.spawn_dht_maintenance(15);
            let manifest = node.manifest().await;
            println!("PRISM KR5 bootstrap node online:");
            println!("{}", serde_json::to_string_pretty(&manifest)?);
            println!("Other peers join with one command:");
            println!("  prism-node join --bootstrap {}", node.advertise_addr);
            tokio::signal::ctrl_c().await?;
            node.shutdown();
        }

        Commands::Join {
            bootstrap,
            listen,
            advertise,
            relay,
            operator_id,
            network_group,
            mode,
            delay_ms,
            max_concurrency,
            holons,
            identity_file,
            specialist_command,
            video_specialist_command,
        } => {
            let identity = load_identity(identity_file)?;
            let cfg = NodeConfig {
                listen_addr: listen,
                advertise_addr: advertise,
                operator_id,
                network_group,
                relay_addr: relay,
                mode: NodeMode::from_str_name(&mode),
                delay_ms,
                max_concurrency,
                initial_holons: parse_csv_nonempty(&holons),
                specialist_command,
                video_specialist_command,
                ..NodeConfig::default()
            };
            let node = PrismNode::start(identity, cfg).await?;
            let discovered = node.bootstrap_join(&bootstrap).await?;
            node.spawn_dht_maintenance(15);
            let manifest = node.manifest().await;
            println!("PRISM KR5 peer joined P2P network ({discovered} DHT peers discovered):");
            println!("{}", serde_json::to_string_pretty(&manifest)?);
            tokio::signal::ctrl_c().await?;
            node.shutdown();
        }

        Commands::Bench {
            bootstrap,
            queries,
            block_size,
            policies,
            deadline_ms,
            max_requests,
            seed,
            stage_label,
            out_dir,
            migrate_holon,
        } => {
            fs::create_dir_all(&out_dir)?;
            let identity = Arc::new(NodeIdentity::generate()?);
            let cfg = NodeConfig {
                listen_addr: "127.0.0.1:0".into(),
                operator_id: "op_bench_client".into(),
                network_group: "net_bench".into(),
                capabilities: Vec::new(),
                ..NodeConfig::default()
            };
            let client = PrismNode::start(identity, cfg).await?;
            let discovered = client.bootstrap_join(&bootstrap).await?;
            println!("Benchmark client joined DHT ({discovered} peers discovered)");

            let manifests = collect_cluster_manifests(&client).await;
            let distinct_nets: HashSet<String> =
                manifests.iter().map(|m| m.network_group.clone()).collect();

            let parsed_policies: Vec<SelectionPolicy> = policies
                .split(',')
                .filter_map(SelectionPolicy::from_str_name)
                .collect();
            let bcfg = BenchConfig {
                queries_per_policy: queries,
                block_size,
                policies: parsed_policies,
                deadline_ms,
                max_requests,
                verifier_budget_ms: 25.0,
                seed,
                stage_label: stage_label.clone(),
            };

            fs::write(
                out_dir.join("benchmark_config.json"),
                serde_json::to_vec_pretty(&serde_json::json!({
                    "workload": "shortest_path_v1",
                    "seed": seed,
                    "queries_per_policy": queries,
                    "block_size": block_size,
                    "policies": policies,
                    "deadline_ms": deadline_ms,
                    "max_requests": max_requests,
                    "verifier_budget_ms": bcfg.verifier_budget_ms,
                }))?,
            )?;
            let qfile = File::create(out_dir.join("queries.jsonl"))?;
            let mut qwriter = BufWriter::new(qfile);
            let (rows, wall_secs) = run_poi_benchmark(&client, &bcfg, &mut qwriter).await?;

            let live_mig = if let Some(hid) = migrate_holon {
                let mig = run_live_migration_experiment(&client, &hid, 2, 40, 45.0, None).await;
                let mut mf = File::create(out_dir.join("migrations.jsonl"))?;
                for ev in &mig.migrations {
                    writeln!(mf, "{}", serde_json::to_string(ev)?)?;
                }
                Some(mig)
            } else {
                None
            };

            let (policy_stats, paired_comparisons) = compute_statistics(&rows, &wall_secs);
            let summary = Kr5RunSummary {
                stage_label,
                active_nodes: manifests.len().saturating_sub(1),
                distinct_network_groups: distinct_nets.len(),
                queries_per_policy: queries,
                block_size,
                deadline_ms,
                max_requests_per_query: max_requests,
                policy_stats,
                paired_comparisons,
                live_migration: live_mig,
                decentralization: None,
            };

            fs::write(
                out_dir.join("manifests.json"),
                serde_json::to_string_pretty(&manifests)?,
            )?;
            fs::write(
                out_dir.join("summary.json"),
                serde_json::to_string_pretty(&summary)?,
            )?;
            write_sha384_checksums(
                &out_dir,
                &["queries.jsonl", "migrations.jsonl", "manifests.json", "summary.json", "benchmark_config.json"],
            )?;

            println!("{}", serde_json::to_string_pretty(&summary)?);
            client.shutdown();
        }

        Commands::Analyze { in_dir } => {
            let (stats, comparisons, verified_files) = analyze_run_dir(&in_dir)?;
            println!("Verified SHA-384 integrity of {verified_files} artifact files in {}", in_dir.display());
            println!("{}", serde_json::to_string_pretty(&serde_json::json!({
                "verified_files": verified_files,
                "policy_stats": stats,
                "paired_comparisons": comparisons,
            }))?);
        }

        Commands::LocalCluster {
            nodes,
            queries,
            block_size,
            deadline_ms,
            seed,
            out_dir,
        } => {
            let summary = run_local_cluster_validation(nodes, queries, block_size, deadline_ms, seed, &out_dir).await?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
        }
    }

    Ok(())
}

async fn run_local_cluster_validation(
    n_nodes: usize,
    queries_per_policy: usize,
    block_size: usize,
    deadline_ms: f64,
    seed: u64,
    out_dir: &PathBuf,
) -> Result<Kr5RunSummary, String> {
    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let n_nodes = n_nodes.max(7);
    let holon_ids = default_holon_ids();

    // Node 0: Initial bootstrap node (honest, will be killed in decentralization phase)
    let boot_id = Arc::new(NodeIdentity::generate().map_err(|e| e.to_string())?);
    let boot = PrismNode::start(
        boot_id,
        NodeConfig {
            listen_addr: "127.0.0.1:0".into(),
            operator_id: "op_bootstrap".into(),
            network_group: "net_sim_a".into(),
            mode: NodeMode::Honest,
            delay_ms: 0,
            max_concurrency: 64,
            initial_holons: vec![holon_ids[0].clone()],
            ..NodeConfig::default()
        },
    )
    .await?;
    let boot_addr = boot.advertise_addr.clone();

    let mut peers: Vec<Arc<PrismNode>> = vec![boot.clone()];
    let net_groups = ["net_sim_a", "net_sim_b", "net_sim_c"];

    // Nodes 1..n_nodes: heterogeneous mix over real TCP sockets:
    // - Nodes 1, 2, 3: honest fast specialists across 3 network groups
    // - Node 4: SLOW peer (+140 ms delay, hosts holon H1_b2 -> triggers autonomous live migration!)
    // - Nodes 5, 6: FAST HOSTILE peers (0 ms delay, return forged proofs -> traps `latency` policy!)
    // - Extra nodes (if >7): honest
    for idx in 1..n_nodes {
        let id = Arc::new(NodeIdentity::generate().map_err(|e| e.to_string())?);
        let (mode, delay_ms, op_id, initial_holons) = match idx {
            4 => (
                NodeMode::Slow,
                140,
                "op_slow_peer".to_string(),
                vec!["H1_b2".to_string()],
            ),
            5 | 6 => (
                NodeMode::Hostile,
                0,
                "op_sybil_hostile".to_string(),
                Vec::new(),
            ),
            1 => (
                NodeMode::Honest,
                4,
                "op_honest_1".to_string(),
                vec!["H1_b1".to_string()],
            ),
            2 => (
                NodeMode::Honest,
                6,
                "op_honest_2".to_string(),
                vec!["H1_b3".to_string()],
            ),
            _ => (
                NodeMode::Honest,
                8,
                format!("op_honest_{idx}"),
                Vec::new(),
            ),
        };
        let node = PrismNode::start(
            id,
            NodeConfig {
                listen_addr: "127.0.0.1:0".into(),
                operator_id: op_id,
                network_group: net_groups[idx % net_groups.len()].to_string(),
                mode,
                delay_ms,
                max_concurrency: 64,
                initial_holons,
                ..NodeConfig::default()
            },
        )
        .await?;
        node.bootstrap_join(&[boot_addr.clone()]).await?;
        peers.push(node);
    }

    // Second discovery pass so early peers also discover late joiners cleanly
    for p in &peers {
        p.announce_all_to_dht().await;
    }

    // Client node joins via bootstrap
    let client_id = Arc::new(NodeIdentity::generate().map_err(|e| e.to_string())?);
    let client = PrismNode::start(
        client_id,
        NodeConfig {
            listen_addr: "127.0.0.1:0".into(),
            operator_id: "op_bench_client".into(),
            network_group: "net_sim_a".into(),
            capabilities: Vec::new(),
            ..NodeConfig::default()
        },
    )
    .await?;
    client.bootstrap_join(&[boot_addr.clone()]).await?;

    let manifests = collect_cluster_manifests(&client).await;

    // 1. Decentralization test: run pre-kill queries, then SHUT DOWN bootstrap node, then verify continuity
    let pre_verified = run_quick_verified_probe(&client, 20, deadline_ms, seed).await;
    boot.shutdown();
    tokio::time::sleep(Duration::from_millis(80)).await;
    // Evict dead bootstrap via real DHT lookup (no restart of remaining nodes!)
    let surviving_providers = client.dht_find_providers("task:shortest_path:medium", 32).await;
    let post_verified = run_quick_verified_probe(&client, 40, deadline_ms, seed + 5000).await;
    let post_cont = 100.0 * post_verified as f64 / 40.0;
    let decentralization = DecentralizationSummary {
        killed_bootstrap_addr: boot_addr.clone(),
        pre_kill_queries: 20,
        pre_kill_verified: pre_verified,
        post_kill_queries: 40,
        post_kill_verified: post_verified,
        post_kill_continuity_pct: post_cont,
        surviving_dht_peers: surviving_providers.len(),
        meets_frozen_95pct_threshold: post_cont >= FROZEN_DECENTRALIZATION_CONTINUITY_PCT,
    };

    // 2. Autonomous live holon migration during active inference off slow peer (node 4 -> honest node 3)
    let healthy_target = peers[3].advertise_addr.clone();
    let live_migration = run_live_migration_experiment(
        &client,
        "H1_b2",
        2,
        40,
        50.0,
        Some(healthy_target),
    )
    .await;

    // 3. Full matched PoI vs random vs latency benchmark over remaining live DHT peers (bootstrap stays DEAD!)
    let bcfg = BenchConfig {
        queries_per_policy,
        block_size,
        policies: vec![
            SelectionPolicy::Random,
            SelectionPolicy::Latency,
            SelectionPolicy::Poi,
        ],
        deadline_ms,
        max_requests: 2,
        verifier_budget_ms: 25.0,
        seed,
        stage_label: format!("local_real_sockets_{n_nodes}nodes_post_bootstrap_kill"),
    };
    let qfile = File::create(out_dir.join("queries.jsonl")).map_err(|e| e.to_string())?;
    let mut qwriter = BufWriter::new(qfile);
    let (rows, wall_secs) = run_poi_benchmark(&client, &bcfg, &mut qwriter).await?;

    let mut mfile = File::create(out_dir.join("migrations.jsonl")).map_err(|e| e.to_string())?;
    for ev in &live_migration.migrations {
        writeln!(mfile, "{}", serde_json::to_string(ev).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    }

    let (policy_stats, paired_comparisons) = compute_statistics(&rows, &wall_secs);
    let summary = Kr5RunSummary {
        stage_label: bcfg.stage_label,
        active_nodes: n_nodes,
        distinct_network_groups: 3,
        queries_per_policy,
        block_size,
        deadline_ms,
        max_requests_per_query: 2,
        policy_stats,
        paired_comparisons,
        live_migration: Some(live_migration),
        decentralization: Some(decentralization),
    };

    fs::write(
        out_dir.join("manifests.json"),
        serde_json::to_string_pretty(&manifests).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        out_dir.join("summary.json"),
        serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    write_sha384_checksums(
        out_dir,
        &["queries.jsonl", "migrations.jsonl", "manifests.json", "summary.json"],
    )?;

    for p in peers {
        p.shutdown();
    }
    client.shutdown();

    Ok(summary)
}

async fn run_quick_verified_probe(
    client: &Arc<PrismNode>,
    n: usize,
    deadline_ms: f64,
    seed: u64,
) -> usize {
    let mut gate = LocalVerifierGate::new(client.protocol_signature.clone());
    let providers = client.dht_find_providers("task:shortest_path:medium", 32).await;
    let mut verified = 0usize;
    for i in 0..n {
        let g = generate_graph_problem(seed + i as u64, "medium");
        let contract = VerificationContract::create(
            "shortest_path",
            "medium",
            serde_json::to_value(&g).unwrap_or_default(),
            VERIFIER_SHORTEST_PATH,
            65536,
            1.0,
            deadline_ms,
            30.0,
        );
        // Try discovered peers until an honest verified answer is accepted
        for p in &providers {
            if p.addr == client.advertise_addr {
                continue;
            }
            if let Ok(m) = client
                .call_rpc(
                    &p.addr,
                    RpcRequest::SolveTask {
                        contract: contract.clone(),
                    },
                    Duration::from_secs_f64(deadline_ms / 1000.0),
                )
                .await
            {
                if let RpcResponse::TaskResult { response } = m.response {
                    let out = gate.verify_response(&contract, &response, 25.0);
                    if out.verdict == VerificationVerdict::Accepted {
                        verified += 1;
                        break;
                    }
                }
            }
        }
    }
    verified
}
