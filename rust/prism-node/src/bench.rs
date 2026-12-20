//! KR5 real-network benchmark runner, raw JSONL logger, and deterministic offline analyzer.
//!
//! Emits auditable raw logs (`queries.jsonl`, `migrations.jsonl`, `manifests.json`,
//! `summary.json`, `checksums.sha384`) and computes paired 95% block-clustered CIs against
//! the frozen KR5 `+5.0 pp` minimum worthwhile improvement threshold.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::crypto::sha384_hex;
use crate::holon::sample_latent_state;
use crate::node::{MigrationEvent, PrismNode, RpcCallMetrics};
use crate::poi::{
    generate_graph_problem, LocalVerifierGate, SelectionPolicy, SpecialistSelector,
    VerificationVerdict, VERIFIER_LATENT_ENERGY, VERIFIER_SHORTEST_PATH,
};
use crate::protocol::{
    now_unix_ms, NodeManifest, PeerEndpoint, RpcRequest, RpcResponse, VerificationContract,
};

pub const FROZEN_MIN_WORTHWHILE_IMPROVEMENT_PP: f64 = 5.0;
pub const FROZEN_DECENTRALIZATION_CONTINUITY_PCT: f64 = 95.0;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QueryLogRow {
    pub query_id: usize,
    pub block_id: usize,
    pub policy: String,
    pub domain: String,
    pub difficulty: String,
    pub selected_peers: Vec<String>,
    pub selected_operators: Vec<String>,
    pub attempts: usize,
    pub dispatch_ts_ms: u64,
    pub verify_ts_ms: u64,
    pub end_to_end_ms: f64,
    pub bytes_tx: u64,
    pub bytes_rx: u64,
    pub verifier_ms: f64,
    pub verdict: String,
    pub verified_on_time: bool,
    pub failure_reason: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LiveMigrationSummary {
    pub holon_id: String,
    pub total_queries: usize,
    pub pre_migration_queries: usize,
    pub post_migration_queries: usize,
    pub pre_timeouts: usize,
    pub post_timeouts: usize,
    pub pre_rejected: usize,
    pub post_rejected: usize,
    pub last_error: Option<String>,
    pub pre_p95_ms: f64,
    pub post_p95_ms: f64,
    pub pre_mean_energy_after: f64,
    pub post_mean_energy_after: f64,
    pub migrations: Vec<MigrationEvent>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DecentralizationSummary {
    pub killed_bootstrap_addr: String,
    pub pre_kill_queries: usize,
    pub pre_kill_verified: usize,
    pub post_kill_queries: usize,
    pub post_kill_verified: usize,
    pub post_kill_continuity_pct: f64,
    pub surviving_dht_peers: usize,
    pub meets_frozen_95pct_threshold: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PolicyStats {
    pub policy: String,
    pub submitted: usize,
    pub verified_on_time: usize,
    pub success_rate_pct: f64,
    pub timeout_failures: usize,
    pub invalid_proof_failures: usize,
    pub other_failures: usize,
    pub p95_verified_ms: f64,
    pub mean_verified_ms: f64,
    pub attempts_per_verified: f64,
    pub bytes_per_verified: f64,
    pub verifier_ms_per_verified: f64,
    pub top_operator_id: String,
    pub top_operator_share_pct: f64,
    pub wall_secs: f64,
    pub verified_qps: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PairedComparison {
    pub treatment: String,
    pub control: String,
    pub n_pairs: usize,
    pub n_blocks: usize,
    pub discordant_treat_wins: usize,
    pub discordant_ctrl_wins: usize,
    pub diff_pp: f64,
    pub ci95_low_pp: f64,
    pub ci95_high_pp: f64,
    pub threshold_pp: f64,
    pub verdict: String, // "improvement" | "inconclusive" | "regression"
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Kr5RunSummary {
    pub stage_label: String,
    pub active_nodes: usize,
    pub distinct_network_groups: usize,
    pub queries_per_policy: usize,
    pub block_size: usize,
    pub deadline_ms: f64,
    pub max_requests_per_query: usize,
    pub policy_stats: Vec<PolicyStats>,
    pub paired_comparisons: Vec<PairedComparison>,
    pub live_migration: Option<LiveMigrationSummary>,
    pub decentralization: Option<DecentralizationSummary>,
}

#[derive(Clone, Debug)]
pub struct BenchConfig {
    pub queries_per_policy: usize,
    pub block_size: usize,
    pub policies: Vec<SelectionPolicy>,
    pub deadline_ms: f64,
    pub max_requests: usize,
    pub verifier_budget_ms: f64,
    pub seed: u64,
    pub stage_label: String,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            queries_per_policy: 1000,
            block_size: 50,
            policies: vec![
                SelectionPolicy::Random,
                SelectionPolicy::Latency,
                SelectionPolicy::Poi,
            ],
            deadline_ms: 120.0,
            max_requests: 2,
            verifier_budget_ms: 25.0,
            seed: 2026,
            stage_label: "kr5_run".into(),
        }
    }
}

pub fn percentile(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let idx = ((p / 100.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Collects hardware & network manifests from all currently reachable DHT peers.
pub async fn collect_cluster_manifests(client: &Arc<PrismNode>) -> Vec<NodeManifest> {
    let mut manifests = vec![client.manifest().await];
    let peers = client.dht.read().await.all_peers();
    for p in peers {
        if let Ok(RpcCallMetrics {
            response: RpcResponse::Manifest { manifest },
            ..
        }) = client
            .call_rpc(&p.addr, RpcRequest::GetManifest, Duration::from_millis(800))
            .await
        {
            manifests.push(manifest);
        }
    }
    manifests.sort_by(|a, b| a.advertise_addr.cmp(&b.advertise_addr));
    manifests
}

/// Executes the matched multi-policy PoI benchmark over real DHT-discovered peers and PQ sockets.
pub async fn run_poi_benchmark(
    client: &Arc<PrismNode>,
    cfg: &BenchConfig,
    query_writer: &mut BufWriter<File>,
) -> Result<(Vec<QueryLogRow>, HashMap<String, f64>), String> {
    let difficulties = ["easy", "medium", "hard"];
    let mut rows = Vec::with_capacity(cfg.queries_per_policy * cfg.policies.len());
    let mut policy_wall_secs: HashMap<String, f64> = HashMap::new();

    // Refresh provider pools via real Kademlia DHT before starting
    let mut pools: HashMap<&str, Vec<PeerEndpoint>> = HashMap::new();
    for &diff in &difficulties {
        let key = format!("task:shortest_path:{diff}");
        let mut peers = client.dht_find_providers(&key, 32).await;
        peers.retain(|p| p.addr != client.advertise_addr);
        peers.sort_by(|a, b| a.node_id_hex.cmp(&b.node_id_hex));
        pools.insert(diff, peers);
    }

    for &policy in &cfg.policies {
        let mut selector = SpecialistSelector::new(policy, cfg.seed ^ (policy as u64 + 101));
        let mut gate = LocalVerifierGate::new(client.protocol_signature.clone());
        let policy_t0 = Instant::now();

        for q_idx in 0..cfg.queries_per_policy {
            let block_id = q_idx / cfg.block_size.max(1);
            let diff = difficulties[q_idx % difficulties.len()];
            let candidates = pools.get(diff).cloned().unwrap_or_default();

            let graph = generate_graph_problem(cfg.seed.wrapping_add(q_idx as u64 * 31 + 7), diff);
            let contract = VerificationContract::create(
                "shortest_path",
                diff,
                serde_json::to_value(&graph).unwrap_or_default(),
                VERIFIER_SHORTEST_PATH,
                65536,
                1.0,
                cfg.deadline_ms,
                30.0,
            );

            let dispatch_ts_ms = now_unix_ms();
            let q_t0 = Instant::now();

            let ordered = selector.select_ordered("shortest_path", diff, &candidates, cfg.max_requests);
            let mut selected_peers = Vec::new();
            let mut selected_operators = Vec::new();
            let mut bytes_tx = 0u64;
            let mut bytes_rx = 0u64;
            let mut verifier_ms = 0.0f64;
            let mut attempts = 0usize;
            let mut verified_on_time = false;
            let mut final_verdict = "no_candidates".to_string();
            let mut failure_reason: Option<String> = Some("no_candidates".into());

            for peer in ordered {
                let elapsed_ms = q_t0.elapsed().as_secs_f64() * 1000.0;
                if elapsed_ms >= cfg.deadline_ms {
                    final_verdict = "timeout".into();
                    failure_reason = Some("deadline_exhausted_before_attempt".into());
                    break;
                }
                attempts += 1;
                selected_peers.push(peer.key_id.clone());
                selected_operators.push(peer.operator_id.clone());

                let remaining_ms = (cfg.deadline_ms - elapsed_ms).max(1.0);
                let attempt_t0 = Instant::now();
                let rpc_res = client
                    .call_rpc(
                        &peer.addr,
                        RpcRequest::SolveTask {
                            contract: contract.clone(),
                        },
                        Duration::from_secs_f64(remaining_ms / 1000.0),
                    )
                    .await;

                let attempt_ms = attempt_t0.elapsed().as_secs_f64() * 1000.0;
                match rpc_res {
                    Ok(metrics) => {
                        bytes_tx += metrics.bytes_tx;
                        bytes_rx += metrics.bytes_rx;
                        match metrics.response {
                            RpcResponse::TaskResult { response } => {
                                let outcome =
                                    gate.verify_response(&contract, &response, cfg.verifier_budget_ms);
                                verifier_ms += outcome.verifier_ms;
                                let total_ms = q_t0.elapsed().as_secs_f64() * 1000.0;
                                let ok_on_time = outcome.verdict == VerificationVerdict::Accepted
                                    && total_ms <= cfg.deadline_ms;
                                selector.record_outcome(
                                    "shortest_path",
                                    diff,
                                    &peer.key_id,
                                    ok_on_time,
                                    attempt_ms,
                                    cfg.deadline_ms,
                                    response.declared_cost,
                                    contract.max_cost,
                                );
                                if ok_on_time {
                                    verified_on_time = true;
                                    final_verdict = "accepted".into();
                                    failure_reason = None;
                                    break;
                                } else if outcome.verdict == VerificationVerdict::Accepted {
                                    final_verdict = "late_after_verify".into();
                                    failure_reason = Some("deadline_exceeded_after_verification".into());
                                } else {
                                    final_verdict = format!("{:?}", outcome.verdict).to_ascii_lowercase();
                                    failure_reason = Some(outcome.detail);
                                }
                            }
                            RpcResponse::Error { code, message } => {
                                selector.record_outcome(
                                    "shortest_path",
                                    diff,
                                    &peer.key_id,
                                    false,
                                    attempt_ms.max(cfg.deadline_ms),
                                    cfg.deadline_ms,
                                    1.0,
                                    contract.max_cost,
                                );
                                final_verdict = format!("rpc_error:{code}");
                                failure_reason = Some(message);
                            }
                            _ => {
                                selector.record_outcome(
                                    "shortest_path",
                                    diff,
                                    &peer.key_id,
                                    false,
                                    attempt_ms.max(cfg.deadline_ms),
                                    cfg.deadline_ms,
                                    1.0,
                                    contract.max_cost,
                                );
                                final_verdict = "unexpected_response".into();
                                failure_reason = Some("unexpected_rpc_variant".into());
                            }
                        }
                    }
                    Err(err_msg) => {
                        selector.record_outcome(
                            "shortest_path",
                            diff,
                            &peer.key_id,
                            false,
                            cfg.deadline_ms,
                            cfg.deadline_ms,
                            1.0,
                            contract.max_cost,
                        );
                        final_verdict = "timeout".into();
                        failure_reason = Some(err_msg);
                    }
                }
            }

            let end_to_end_ms = q_t0.elapsed().as_secs_f64() * 1000.0;
            let verify_ts_ms = now_unix_ms();
            let row = QueryLogRow {
                query_id: q_idx,
                block_id,
                policy: policy.as_str().to_string(),
                domain: "shortest_path".into(),
                difficulty: diff.into(),
                selected_peers,
                selected_operators,
                attempts,
                dispatch_ts_ms,
                verify_ts_ms,
                end_to_end_ms,
                bytes_tx,
                bytes_rx,
                verifier_ms,
                verdict: final_verdict,
                verified_on_time,
                failure_reason,
            };
            let line = serde_json::to_string(&row).map_err(|e| e.to_string())?;
            writeln!(query_writer, "{line}").map_err(|e| e.to_string())?;
            rows.push(row);
        }

        policy_wall_secs.insert(policy.as_str().to_string(), policy_t0.elapsed().as_secs_f64());
    }

    query_writer.flush().map_err(|e| e.to_string())?;
    Ok((rows, policy_wall_secs))
}

/// Runs continuous PRISM holon inference during active traffic and autonomously triggers
/// signed live holon migration off a slow peer without stopping inference.
pub async fn run_live_migration_experiment(
    client: &Arc<PrismNode>,
    holon_id: &str,
    band_idx: usize,
    total_queries: usize,
    stage_timeout_ms: f64,
    healthy_target_hint: Option<String>,
) -> LiveMigrationSummary {
    let mut gate = LocalVerifierGate::new(client.protocol_signature.clone());
    let mut providers = client.dht_find_providers(&format!("holon:{holon_id}"), 16).await;
    providers.retain(|p| p.addr != client.advertise_addr);

    let mut active_addr = providers
        .first()
        .map(|p| p.addr.clone())
        .unwrap_or_default();

    let mut migrations: Vec<MigrationEvent> = Vec::new();
    let mut pre_latencies = Vec::new();
    let mut post_latencies = Vec::new();
    let mut pre_energies = Vec::new();
    let mut post_energies = Vec::new();
    let mut pre_timeouts = 0usize;
    let mut post_timeouts = 0usize;
    let mut pre_rejected = 0usize;
    let mut post_rejected = 0usize;
    let mut last_error: Option<String> = None;
    let mut consecutive_slow = 0usize;
    let mut migrated = false;

    for i in 0..total_queries {
        let state = sample_latent_state(9000 + i as u64, &[band_idx]);
        let contract = VerificationContract::create(
            "prism_holon",
            holon_id,
            serde_json::json!({ "holon_id": holon_id, "query": i }),
            VERIFIER_LATENT_ENERGY,
            65536,
            1.0,
            stage_timeout_ms,
            30.0,
        );
        let fallback_energy: f64 = state[(band_idx * 8)..((band_idx + 1) * 8)]
            .iter()
            .map(|x| x * x)
            .sum();

        let t0 = Instant::now();
        let rpc_res = client
            .call_rpc(
                &active_addr,
                RpcRequest::InferHolon {
                    holon_id: holon_id.to_string(),
                    state,
                    contract: contract.clone(),
                },
                Duration::from_secs_f64(stage_timeout_ms / 1000.0),
            )
            .await;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut timed_out = false;
        let mut rejected = false;
        let mut energy_after = fallback_energy;
        match rpc_res {
            Ok(RpcCallMetrics {
                response:
                    RpcResponse::HolonInferResult {
                        response,
                        energy_after: e_after,
                        ..
                    },
                ..
            }) => {
                let outcome = gate.verify_response(&contract, &response, 25.0);
                if outcome.verdict == VerificationVerdict::Accepted {
                    energy_after = e_after;
                } else {
                    rejected = true;
                    last_error = Some(format!("{:?}: {}", outcome.verdict, outcome.detail));
                }
            }
            Ok(other) => {
                rejected = true;
                last_error = Some(format!("unexpected rpc: {:?}", other.response));
            }
            Err(e) => {
                timed_out = true;
                last_error = Some(e);
            }
        }

        if !migrated {
            pre_latencies.push(elapsed_ms);
            pre_energies.push(energy_after);
            if timed_out {
                pre_timeouts += 1;
                consecutive_slow += 1;
            } else if rejected {
                pre_rejected += 1;
                consecutive_slow += 1;
            } else if elapsed_ms > stage_timeout_ms * 0.85 {
                consecutive_slow += 1;
            } else {
                consecutive_slow = 0;
            }

            // Autonomous trigger DURING active inference when slow peer degrades live traffic
            if consecutive_slow >= 2 {
                let target_addr = if let Some(ref hint) = healthy_target_hint {
                    hint.clone()
                } else {
                    client
                        .dht
                        .read()
                        .await
                        .all_peers()
                        .into_iter()
                        .find(|p| p.addr != active_addr && p.addr != client.advertise_addr)
                        .map(|p| p.addr)
                        .unwrap_or_default()
                };

                if !target_addr.is_empty() && target_addr != active_addr {
                    let ev = client
                        .migrate_holon_live_over_p2p(
                            holon_id,
                            &active_addr,
                            &target_addr,
                            &format!(
                                "autonomous_live_trigger:consecutive_slow={consecutive_slow},last_ms={elapsed_ms:.2}"
                            ),
                        )
                        .await;
                    let ok = ev.ok;
                    migrations.push(ev);
                    if ok {
                        active_addr = target_addr;
                        migrated = true;
                        consecutive_slow = 0;
                    }
                }
            }
        } else {
            post_latencies.push(elapsed_ms);
            post_energies.push(energy_after);
            if timed_out {
                post_timeouts += 1;
            }
            if rejected {
                post_rejected += 1;
            }
        }
    }

    let mean = |v: &[f64]| -> f64 {
        if v.is_empty() {
            0.0
        } else {
            v.iter().sum::<f64>() / v.len() as f64
        }
    };

    LiveMigrationSummary {
        holon_id: holon_id.to_string(),
        total_queries,
        pre_migration_queries: pre_latencies.len(),
        post_migration_queries: post_latencies.len(),
        pre_timeouts,
        post_timeouts,
        pre_rejected,
        post_rejected,
        last_error,
        pre_p95_ms: percentile(&pre_latencies, 95.0),
        post_p95_ms: percentile(&post_latencies, 95.0),
        pre_mean_energy_after: mean(&pre_energies),
        post_mean_energy_after: mean(&post_energies),
        migrations,
    }
}

/// Computes all per-policy stats and paired 95% block-clustered CIs deterministically from raw rows.
pub fn compute_statistics(
    rows: &[QueryLogRow],
    policy_wall_secs: &HashMap<String, f64>,
) -> (Vec<PolicyStats>, Vec<PairedComparison>) {
    let mut by_policy: BTreeMap<String, Vec<&QueryLogRow>> = BTreeMap::new();
    for r in rows {
        by_policy.entry(r.policy.clone()).or_default().push(r);
    }

    let mut policy_stats = Vec::new();
    for (pol, group) in &by_policy {
        let submitted = group.len();
        let verified_rows: Vec<&&QueryLogRow> = group.iter().filter(|r| r.verified_on_time).collect();
        let verified_on_time = verified_rows.len();
        let success_rate_pct = if submitted > 0 {
            100.0 * verified_on_time as f64 / submitted as f64
        } else {
            0.0
        };

        let mut timeout_failures = 0usize;
        let mut invalid_proof_failures = 0usize;
        let mut other_failures = 0usize;
        let mut op_counts: HashMap<String, usize> = HashMap::new();
        let mut total_attempts = 0usize;
        let mut total_bytes = 0u64;
        let mut total_verifier_ms = 0.0f64;

        for r in group {
            total_attempts += r.attempts;
            total_bytes += r.bytes_tx + r.bytes_rx;
            total_verifier_ms += r.verifier_ms;
            for op in &r.selected_operators {
                *op_counts.entry(op.clone()).or_default() += 1;
            }
            if !r.verified_on_time {
                if r.verdict.contains("timeout") || r.verdict.contains("late") {
                    timeout_failures += 1;
                } else if r.verdict.contains("rejected") {
                    invalid_proof_failures += 1;
                } else {
                    other_failures += 1;
                }
            }
        }

        let verified_latencies: Vec<f64> = verified_rows.iter().map(|r| r.end_to_end_ms).collect();
        let p95_verified_ms = percentile(&verified_latencies, 95.0);
        let mean_verified_ms = if verified_latencies.is_empty() {
            0.0
        } else {
            verified_latencies.iter().sum::<f64>() / verified_latencies.len() as f64
        };

        let denom = verified_on_time.max(1) as f64;
        let total_op_calls: usize = op_counts.values().sum();
        let (top_operator_id, top_op_cnt) = op_counts
            .into_iter()
            .max_by_key(|(_, c)| *c)
            .unwrap_or_else(|| ("none".into(), 0));
        let top_operator_share_pct = if total_op_calls > 0 {
            100.0 * top_op_cnt as f64 / total_op_calls as f64
        } else {
            0.0
        };

        let wall_secs = policy_wall_secs
            .get(pol)
            .copied()
            .filter(|&w| w > 0.0)
            .unwrap_or_else(|| {
                let min_ts = group.iter().map(|r| r.dispatch_ts_ms).min().unwrap_or(0);
                let max_ts = group.iter().map(|r| r.verify_ts_ms).max().unwrap_or(min_ts);
                ((max_ts.saturating_sub(min_ts)) as f64 / 1000.0).max(0.001)
            });

        policy_stats.push(PolicyStats {
            policy: pol.clone(),
            submitted,
            verified_on_time,
            success_rate_pct,
            timeout_failures,
            invalid_proof_failures,
            other_failures,
            p95_verified_ms,
            mean_verified_ms,
            attempts_per_verified: total_attempts as f64 / denom,
            bytes_per_verified: total_bytes as f64 / denom,
            verifier_ms_per_verified: total_verifier_ms / denom,
            top_operator_id,
            top_operator_share_pct,
            wall_secs,
            verified_qps: verified_on_time as f64 / wall_secs,
        });
    }

    let mut paired_comparisons = Vec::new();
    for (treat, ctrl) in [("poi", "random"), ("poi", "latency")] {
        if let (Some(t_rows), Some(c_rows)) = (by_policy.get(treat), by_policy.get(ctrl)) {
            if let Some(cmp) = compute_paired_block_ci(treat, ctrl, t_rows, c_rows) {
                paired_comparisons.push(cmp);
            }
        }
    }

    (policy_stats, paired_comparisons)
}

fn compute_paired_block_ci(
    treatment: &str,
    control: &str,
    t_rows: &[&QueryLogRow],
    c_rows: &[&QueryLogRow],
) -> Option<PairedComparison> {
    let t_map: HashMap<usize, &QueryLogRow> = t_rows.iter().map(|r| (r.query_id, *r)).collect();
    let c_map: HashMap<usize, &QueryLogRow> = c_rows.iter().map(|r| (r.query_id, *r)).collect();

    let mut block_diffs: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    let mut discordant_treat_wins = 0usize;
    let mut discordant_ctrl_wins = 0usize;
    let mut n_pairs = 0usize;

    for (qid, tr) in &t_map {
        if let Some(cr) = c_map.get(qid) {
            n_pairs += 1;
            let tv = if tr.verified_on_time { 100.0 } else { 0.0 };
            let cv = if cr.verified_on_time { 100.0 } else { 0.0 };
            if tr.verified_on_time && !cr.verified_on_time {
                discordant_treat_wins += 1;
            } else if !tr.verified_on_time && cr.verified_on_time {
                discordant_ctrl_wins += 1;
            }
            block_diffs.entry(tr.block_id).or_default().push(tv - cv);
        }
    }
    if n_pairs == 0 || block_diffs.is_empty() {
        return None;
    }

    let block_means: Vec<f64> = block_diffs
        .values()
        .map(|v| v.iter().sum::<f64>() / v.len() as f64)
        .collect();
    let b = block_means.len();
    let mean_diff = block_means.iter().sum::<f64>() / b as f64;

    let se = if b > 1 {
        let var = block_means
            .iter()
            .map(|m| (m - mean_diff).powi(2))
            .sum::<f64>()
            / (b as f64 - 1.0);
        (var / b as f64).sqrt()
    } else {
        0.0
    };
    let half = 1.96 * se;
    let ci_low = mean_diff - half;
    let ci_high = mean_diff + half;

    let verdict = if ci_low > FROZEN_MIN_WORTHWHILE_IMPROVEMENT_PP {
        "improvement"
    } else if ci_high < 0.0 {
        "regression"
    } else {
        "inconclusive"
    };

    Some(PairedComparison {
        treatment: treatment.into(),
        control: control.into(),
        n_pairs,
        n_blocks: b,
        discordant_treat_wins,
        discordant_ctrl_wins,
        diff_pp: mean_diff,
        ci95_low_pp: ci_low,
        ci95_high_pp: ci_high,
        threshold_pp: FROZEN_MIN_WORTHWHILE_IMPROVEMENT_PP,
        verdict: verdict.into(),
    })
}

/// Writes SHA-384 checksum manifest covering all artifact files in `out_dir`.
pub fn write_sha384_checksums(out_dir: &Path, filenames: &[&str]) -> Result<String, String> {
    let mut lines = Vec::new();
    for name in filenames {
        let path = out_dir.join(name);
        if path.exists() {
            let bytes = fs::read(&path).map_err(|e| format!("read {name}: {e}"))?;
            let digest = sha384_hex(&bytes);
            lines.push(format!("{digest}  {name}"));
        }
    }
    let content = lines.join("\n") + "\n";
    fs::write(out_dir.join("checksums.sha384"), &content).map_err(|e| e.to_string())?;
    Ok(content)
}

/// Verifies SHA-384 checksums and recomputes all KR5 summary metrics deterministically from raw JSONL logs.
pub fn analyze_run_dir(in_dir: &Path) -> Result<(Vec<PolicyStats>, Vec<PairedComparison>, usize), String> {
    let checksum_path = in_dir.join("checksums.sha384");
    if !checksum_path.exists() {
        return Err("missing checksums.sha384".into());
    }
    let checksum_raw = fs::read_to_string(&checksum_path).map_err(|e| e.to_string())?;
    let mut verified_files = 0usize;
    for line in checksum_raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((expected, fname)) = trimmed.split_once("  ") else {
            return Err(format!("malformed checksum line: {trimmed}"));
        };
        let bytes = fs::read(in_dir.join(fname))
            .map_err(|e| format!("failed reading {fname} for SHA-384 check: {e}"))?;
        let actual = sha384_hex(&bytes);
        if actual != expected {
            return Err(format!(
                "SHA-384 mismatch for {fname}: expected {expected}, got {actual}"
            ));
        }
        verified_files += 1;
    }

    let file = File::open(in_dir.join("queries.jsonl")).map_err(|e| e.to_string())?;
    let reader = BufReader::new(file);
    let mut rows = Vec::new();
    for line in reader.lines() {
        let l = line.map_err(|e| e.to_string())?;
        if l.trim().is_empty() {
            continue;
        }
        let row: QueryLogRow = serde_json::from_str(&l).map_err(|e| e.to_string())?;
        rows.push(row);
    }

    let (stats, comparisons) = compute_statistics(&rows, &HashMap::new());
    Ok((stats, comparisons, verified_files))
}
