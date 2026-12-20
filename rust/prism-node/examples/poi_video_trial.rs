use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::Parser;
use prism_node::crypto::NodeIdentity;
use prism_node::node::{NodeConfig, PrismNode};
use prism_node::poi::{
    LocalVerifierGate, VerificationVerdict, VERIFIER_VIDEO_CONTINUATION, VIDEO_CAPABILITY,
};
use prism_node::protocol::{PeerEndpoint, RpcRequest, RpcResponse, VerificationContract};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Parser)]
struct Args {
    #[arg(long, value_delimiter = ',', required = true)]
    bootstrap: Vec<String>,
    #[arg(long)]
    cases: PathBuf,
    /// Select an ordered list of discovered operators, one per attempt.
    #[arg(long, value_delimiter = ',')]
    operator: Vec<String>,
    #[arg(long, default_value_t = 5000)]
    deadline_ms: u64,
}

#[derive(Deserialize)]
struct Case {
    id: String,
    expected: usize,
    problem: Value,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    if !(1..=60_000).contains(&args.deadline_ms) {
        return Err("deadline must be between 1 and 60000 ms".into());
    }
    let cases: Vec<Case> = serde_json::from_slice(&std::fs::read(args.cases)?)?;
    if cases.is_empty()
        || cases.iter().any(|case| {
            case.problem["continuations_rgb32"]
                .as_array()
                .map_or(true, |choices| {
                    choices.len() != 3 || case.expected >= choices.len()
                })
        })
    {
        return Err("expected nonempty labeled cases with three continuations each".into());
    }

    let config = NodeConfig {
        capabilities: Vec::new(),
        operator_id: "video_trial_client".into(),
        ..NodeConfig::default()
    };
    let client = PrismNode::start(Arc::new(NodeIdentity::generate()?), config).await?;
    client.bootstrap_join(&args.bootstrap).await?;
    let mut providers = client.dht_find_providers(VIDEO_CAPABILITY, 16).await;
    providers.sort_by(|a, b| a.key_id.cmp(&b.key_id));
    let selected: Vec<&PeerEndpoint> = if args.operator.is_empty() {
        vec![providers.first().ok_or("no video specialists discovered")?]
    } else {
        args.operator
            .iter()
            .map(|operator| {
                let mut matching = providers
                    .iter()
                    .filter(|peer| &peer.operator_id == operator);
                let peer = matching
                    .next()
                    .ok_or("requested operator was not discovered")?;
                if matching.next().is_some() {
                    return Err("requested operator label matched multiple specialists");
                }
                Ok(peer)
            })
            .collect::<Result<_, _>>()?
    };
    let order: Vec<_> = selected.iter().map(|peer| &peer.operator_id).collect();
    let max_requests = u32::try_from(selected.len())?;
    eprintln!(
        "Discovered {} video provider(s); using {order:?}",
        providers.len()
    );

    let mut gate = LocalVerifierGate::new(client.protocol_signature.clone());
    let mut rows = Vec::new();
    let deadline = Duration::from_millis(args.deadline_ms);
    for case in cases {
        let started = Instant::now();
        let mut attempts = Vec::new();
        for (index, peer) in selected.iter().enumerate() {
            let remaining = deadline.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                break;
            }
            let attempt_budget = remaining / (max_requests - index as u32);
            let (outcome, accepted) =
                attempt(&client, peer, &mut gate, &case, deadline, attempt_budget).await;
            attempts.push(outcome);
            if accepted {
                break;
            }
        }
        let elapsed = started.elapsed();
        let last = attempts
            .last()
            .cloned()
            .unwrap_or_else(|| json!({"verdict":"timeout"}));
        let mut row = last;
        row["id"] = json!(case.id);
        row["expected"] = json!(case.expected);
        row["end_to_end_ms"] = json!(elapsed.as_secs_f64() * 1000.0);
        row["verified_on_time"] = json!(row["verdict"] == "Accepted" && elapsed <= deadline);
        row["attempts"] = json!(attempts);
        rows.push(row);
    }
    client.shutdown();
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "provider": order[0],
            "operator_order": order,
            "max_requests": max_requests,
            "provider_count": providers.len(),
        "discovered_providers": providers.iter().map(|peer| {
            json!({"operator": peer.operator_id, "address": peer.addr, "key_id": peer.key_id})
        }).collect::<Vec<_>>(),
            "deadline_ms": args.deadline_ms,
            "submitted": rows.len(),
            "verified_on_time": rows.iter().filter(|row| row["verified_on_time"] == true).count(),
            "tasks": rows,
        }))?
    );
    Ok(())
}

async fn attempt(
    client: &PrismNode,
    peer: &PeerEndpoint,
    gate: &mut LocalVerifierGate,
    case: &Case,
    deadline: Duration,
    budget: Duration,
) -> (Value, bool) {
    let started = Instant::now();
    let contract = VerificationContract::create(
        "video_continuation",
        "rgb32",
        case.problem.clone(),
        VERIFIER_VIDEO_CONTINUATION,
        16_384,
        1.0,
        budget.as_millis() as f64,
        deadline.as_secs_f64() + 1.0,
    );
    let call = client.call_rpc(
        &peer.addr,
        RpcRequest::SolveTask {
            contract: contract.clone(),
        },
        budget,
    );
    let result = tokio::time::timeout(budget.saturating_sub(started.elapsed()), call).await;
    let mut row = match result {
        Ok(Ok(metrics)) => match metrics.response {
            RpcResponse::TaskResult { response } if response.key_id == peer.key_id => {
                let verified =
                    gate.verify_video_continuation(&contract, &response, 25.0, case.expected);
                let verdict = if verified.verdict == VerificationVerdict::Accepted
                    && started.elapsed() > budget
                {
                    "late_after_verify".into()
                } else {
                    format!("{:?}", verified.verdict)
                };
                json!({
                    "choice": serde_json::from_str::<Value>(&response.answer_json_raw)
                        .unwrap_or(Value::Null)["choice"],
                    "model": serde_json::from_str::<Value>(&response.certificate_json_raw)
                        .unwrap_or(Value::Null)["model"],
                    "verifier_ms": verified.verifier_ms,
                    "specialist_ms": response.compute_ms,
                    "verdict": verdict,
                    "detail": verified.detail,
                })
            }
            RpcResponse::TaskResult { .. } => json!({"verdict":"unexpected_specialist_identity"}),
            RpcResponse::Error { code, message } => json!({"verdict":code, "detail":message}),
            _ => json!({"verdict":"unexpected_response"}),
        },
        Ok(Err(error)) => json!({"verdict":"rpc_error", "detail":error}),
        Err(_) => json!({"verdict":"timeout"}),
    };
    row["operator"] = json!(peer.operator_id);
    row["attempt_ms"] = json!(started.elapsed().as_secs_f64() * 1000.0);
    let accepted = row["verdict"] == "Accepted";
    (row, accepted)
}
