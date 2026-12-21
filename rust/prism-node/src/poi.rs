//! Proof of Intelligence (PoI v0.1) local verification, gating, and specialist selection.
//!
//! - Section 2.1: Pre-verification gating (ML-DSA-65 signature, contract/answer/cert SHA-384
//!   digests, size limit, expiration, replay rejection, verifier compute budget)
//! - Section 2.2: ShortestPathVerifier certifying optimality via d(v) - d(u) <= w(u, v) without
//!   knowing the solution beforehand
//! - LatentEnergyVerifier bridging PRISM holon responses to PoI contracts
//! - Section 3.1: SpecialistSelector implementing `random`, `latency`, and `poi`
//!   (100-attempt sliding window per (domain, difficulty), Laplace S formula, Sybil-capped 10%
//!   exploration)

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::time::Instant;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::crypto::{key_id_from_pubkey, sha384_hex, NodeIdentity, SecurityPolicy};
use crate::holon::BAND_WIDTH;
use crate::protocol::{
    now_unix_secs, GraphProblem, PeerEndpoint, ShortestPathAnswer, ShortestPathCertificate,
    SignedResponse, VerificationContract,
};

pub const VERIFIER_VIDEO_CONTINUATION: &str = "poi-video-continuation-v0.1";
pub const VIDEO_CAPABILITY: &str = "task:video_continuation:rgb32";
pub const VERIFIER_SHORTEST_PATH: &str = "poi-shortest-path-v0.1";
pub const VERIFIER_LATENT_ENERGY: &str = "poi-latent-energy-v0.1";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationVerdict {
    Accepted,
    RejectedInvalidSignature,
    RejectedContractMismatch,
    RejectedDigestMismatch,
    RejectedOversize,
    RejectedExpired,
    RejectedReplay,
    RejectedProhibitedProfile,
    RejectedProofInvalid,
    PendingVerificationBudget,
}

#[derive(Clone, Debug)]
pub struct VerificationOutcome {
    pub verdict: VerificationVerdict,
    pub verifier_ms: f64,
    pub detail: String,
}

/// Generates a random directed positively weighted graph guaranteed to have a path source -> target.
pub fn generate_graph_problem(seed: u64, difficulty: &str) -> GraphProblem {
    let mut rng = StdRng::seed_from_u64(seed);
    let (n_vertices, extra_edges) = match difficulty {
        "easy" => (12, 28),
        "hard" => (40, 140),
        _ => (24, 72), // medium
    };
    let mut edges: Vec<(usize, usize, u64)> = Vec::with_capacity(n_vertices + extra_edges);
    let mut seen: HashSet<(usize, usize)> = HashSet::new();

    // Guaranteed spanning spine 0 -> 1 -> ... -> n-1 so target is always reachable
    for u in 0..(n_vertices - 1) {
        let w = rng.gen_range(2..=25);
        edges.push((u, u + 1, w));
        seen.insert((u, u + 1));
    }
    // Additional random edges with positive integer weights
    for _ in 0..extra_edges {
        let u = rng.gen_range(0..n_vertices);
        let v = rng.gen_range(0..n_vertices);
        if u != v && seen.insert((u, v)) {
            let w = rng.gen_range(1..=30);
            edges.push((u, v, w));
        }
    }

    GraphProblem {
        n_vertices,
        source: 0,
        target: n_vertices - 1,
        edges,
    }
}

/// Exact Dijkstra solver producing both optimal path and dual distance labels `d[v]`.
pub fn solve_shortest_path_dijkstra(graph: &GraphProblem) -> Option<(ShortestPathAnswer, ShortestPathCertificate)> {
    let n = graph.n_vertices;
    let mut adj: Vec<Vec<(usize, u64)>> = vec![Vec::new(); n];
    for &(u, v, w) in &graph.edges {
        if u < n && v < n && w > 0 {
            adj[u].push((v, w));
        }
    }

    let mut dist = vec![u64::MAX; n];
    let mut prev = vec![None; n];
    let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
    dist[graph.source] = 0;
    heap.push(Reverse((0, graph.source)));

    while let Some(Reverse((d, u))) = heap.pop() {
        if d > dist[u] {
            continue;
        }
        for &(v, w) in &adj[u] {
            let nd = d.saturating_add(w);
            if nd < dist[v] {
                dist[v] = nd;
                prev[v] = Some(u);
                heap.push(Reverse((nd, v)));
            }
        }
    }

    if dist[graph.target] == u64::MAX {
        return None;
    }

    // Reconstruct optimal path
    let mut path = Vec::new();
    let mut cur = Some(graph.target);
    while let Some(v) = cur {
        path.push(v);
        if v == graph.source {
            break;
        }
        cur = prev[v];
    }
    path.reverse();
    if path.first().copied() != Some(graph.source) {
        return None;
    }

    // Clamp unreachable nodes to a valid finite label so edge checks remain well-defined
    let max_reach = dist
        .iter()
        .copied()
        .filter(|&x| x != u64::MAX)
        .max()
        .unwrap_or(0);
    let labels: Vec<u64> = dist
        .into_iter()
        .map(|d| if d == u64::MAX { max_reach + 1 } else { d })
        .collect();

    Some((
        ShortestPathAnswer {
            path,
            total_cost: labels[graph.target],
        },
        ShortestPathCertificate { labels },
    ))
}

/// Hostile specialist forging a fast but invalid/suboptimal proof (caught by local verifier!).
pub fn forge_hostile_shortest_path(graph: &GraphProblem) -> (ShortestPathAnswer, ShortestPathCertificate) {
    // Suboptimal spine path or inflated cost with bogus labels
    let path: Vec<usize> = (0..graph.n_vertices).collect();
    let fake_cost = (graph.n_vertices as u64).saturating_mul(5);
    let mut labels = vec![0u64; graph.n_vertices];
    labels[graph.target] = fake_cost;
    (
        ShortestPathAnswer {
            path,
            total_cost: fake_cost,
        },
        ShortestPathCertificate { labels },
    )
}

/// Independent O(V + E) optimality verifier (PoI Section 2.2).
/// Never runs Dijkstra — certifies global optimality using only dual labels `d[v] - d[u] <= w(u, v)`.
pub fn verify_shortest_path(
    graph: &GraphProblem,
    answer: &ShortestPathAnswer,
    cert: &ShortestPathCertificate,
) -> Result<(), String> {
    let n = graph.n_vertices;
    if cert.labels.len() != n {
        return Err("label vector length mismatch".into());
    }
    if graph.source >= n || graph.target >= n {
        return Err("invalid source/target vertex".into());
    }
    if cert.labels[graph.source] != 0 {
        return Err("d(source) != 0".into());
    }
    if answer.path.first().copied() != Some(graph.source)
        || answer.path.last().copied() != Some(graph.target)
    {
        return Err("path endpoints do not match source/target".into());
    }
    if cert.labels[graph.target] != answer.total_cost {
        return Err("d(target) != claimed total_cost".into());
    }

    // Build edge lookup and verify dual optimality inequality for EVERY edge
    let mut edge_map: HashMap<(usize, usize), u64> = HashMap::with_capacity(graph.edges.len());
    for &(u, v, w) in &graph.edges {
        if u >= n || v >= n || w == 0 {
            return Err("invalid graph edge weight".into());
        }
        // d(v) - d(u) <= w  <=>  d(v) <= d(u) + w
        if cert.labels[v] > cert.labels[u].saturating_add(w) {
            return Err(format!(
                "dual inequality violated on edge ({u}->{v}, w={w}): d[v]={} > d[u]+w={}",
                cert.labels[v],
                cert.labels[u].saturating_add(w)
            ));
        }
        edge_map
            .entry((u, v))
            .and_modify(|cur| *cur = (*cur).min(w))
            .or_insert(w);
    }

    // Verify path edges and exact cost sum
    let mut sum: u64 = 0;
    for pair in answer.path.windows(2) {
        let (u, v) = (pair[0], pair[1]);
        let Some(&w) = edge_map.get(&(u, v)) else {
            return Err(format!("nonexistent path edge ({u}->{v})"));
        };
        sum = sum.saturating_add(w);
    }
    if sum != answer.total_cost {
        return Err(format!(
            "path cost mismatch: summed {sum} != claimed {}",
            answer.total_cost
        ));
    }
    Ok(())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LatentEnergyCertificate {
    pub holon_id: String,
    pub protocol_signature: String,
    pub energy_before: f64,
    pub energy_after: f64,
    pub disagree: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LatentEnergyAnswer {
    pub patch: Vec<f64>,
    pub band_start: usize,
    pub band_end: usize,
}

pub fn verify_latent_energy(
    expected_protocol_signature: &str,
    answer: &LatentEnergyAnswer,
    cert: &LatentEnergyCertificate,
) -> Result<(), String> {
    if cert.protocol_signature != expected_protocol_signature {
        return Err("protocol_signature mismatch".into());
    }
    if answer.patch.len() != BAND_WIDTH || answer.band_end.saturating_sub(answer.band_start) != BAND_WIDTH {
        return Err("band patch dimension mismatch".into());
    }
    if !answer.patch.iter().all(|v| v.is_finite()) {
        return Err("non-finite values in holon patch".into());
    }
    let norm_sq: f64 = answer.patch.iter().map(|v| v * v).sum();
    if norm_sq >= 64.0 {
        return Err("holon patch norm exceeds safety bound".into());
    }
    if (norm_sq - cert.energy_after).abs() > 1e-5 {
        return Err("claimed energy_after does not match patch norm".into());
    }
    Ok(())
}

/// Stateful local verifier enforcing PoI Section 2.1 pre-verification gating and replay protection.
pub struct LocalVerifierGate {
    policy: SecurityPolicy,
    seen_replay_keys: HashSet<String>,
    expected_protocol_signature: String,
}

impl LocalVerifierGate {
    pub fn new(expected_protocol_signature: String) -> Self {
        Self {
            policy: SecurityPolicy::default(),
            seen_replay_keys: HashSet::new(),
            expected_protocol_signature,
        }
    }

    pub fn verify_response(
        &mut self,
        contract: &VerificationContract,
        response: &SignedResponse,
        verifier_budget_ms: f64,
    ) -> VerificationOutcome {
        self.verify(contract, response, verifier_budget_ms, None)
    }

    /// Verify a labeled video challenge using an answer retained by this client.
    pub fn verify_video_continuation(
        &mut self,
        contract: &VerificationContract,
        response: &SignedResponse,
        verifier_budget_ms: f64,
        expected: usize,
    ) -> VerificationOutcome {
        self.verify(contract, response, verifier_budget_ms, Some(expected))
    }

    fn verify(
        &mut self,
        contract: &VerificationContract,
        response: &SignedResponse,
        verifier_budget_ms: f64,
        expected_video_choice: Option<usize>,
    ) -> VerificationOutcome {
        let t0 = Instant::now();

        if self.policy.negotiate(&contract.security_profile).is_err() {
            return VerificationOutcome {
                verdict: VerificationVerdict::RejectedProhibitedProfile,
                verifier_ms: t0.elapsed().as_secs_f64() * 1000.0,
                detail: "prohibited security profile".into(),
            };
        }
        if now_unix_secs() > contract.expires_at {
            return VerificationOutcome {
                verdict: VerificationVerdict::RejectedExpired,
                verifier_ms: t0.elapsed().as_secs_f64() * 1000.0,
                detail: "contract expired".into(),
            };
        }
        if response.payload_bytes() > contract.max_bytes {
            return VerificationOutcome {
                verdict: VerificationVerdict::RejectedOversize,
                verifier_ms: t0.elapsed().as_secs_f64() * 1000.0,
                detail: "response exceeds max_bytes".into(),
            };
        }
        if response.task_id != contract.task_id || response.contract_digest != contract.digest() {
            return VerificationOutcome {
                verdict: VerificationVerdict::RejectedContractMismatch,
                verifier_ms: t0.elapsed().as_secs_f64() * 1000.0,
                detail: "task_id or contract_digest mismatch".into(),
            };
        }

        let replay_key = format!("{}|{}|{}", response.task_id, response.key_id, response.sig_hex);
        if !self.seen_replay_keys.insert(replay_key) {
            return VerificationOutcome {
                verdict: VerificationVerdict::RejectedReplay,
                verifier_ms: t0.elapsed().as_secs_f64() * 1000.0,
                detail: "replayed response".into(),
            };
        }

        if sha384_hex(response.answer_json_raw.as_bytes()) != response.answer_digest
            || sha384_hex(response.certificate_json_raw.as_bytes()) != response.cert_digest
        {
            return VerificationOutcome {
                verdict: VerificationVerdict::RejectedDigestMismatch,
                verifier_ms: t0.elapsed().as_secs_f64() * 1000.0,
                detail: "answer or certificate SHA-384 digest mismatch".into(),
            };
        }

        let Ok(pub_bytes) = hex::decode(&response.pub_key_hex) else {
            return VerificationOutcome {
                verdict: VerificationVerdict::RejectedInvalidSignature,
                verifier_ms: t0.elapsed().as_secs_f64() * 1000.0,
                detail: "invalid pub_key hex".into(),
            };
        };
        if key_id_from_pubkey(&pub_bytes) != response.key_id {
            return VerificationOutcome {
                verdict: VerificationVerdict::RejectedInvalidSignature,
                verifier_ms: t0.elapsed().as_secs_f64() * 1000.0,
                detail: "key_id does not match ML-DSA-65 public key".into(),
            };
        }
        let Ok(sig_bytes) = hex::decode(&response.sig_hex) else {
            return VerificationOutcome {
                verdict: VerificationVerdict::RejectedInvalidSignature,
                verifier_ms: t0.elapsed().as_secs_f64() * 1000.0,
                detail: "invalid sig hex".into(),
            };
        };
        let payload = SignedResponse::signing_payload(
            &response.task_id,
            &response.contract_digest,
            &response.answer_digest,
            &response.cert_digest,
            &response.key_id,
        );
        if !NodeIdentity::verify_mldsa65(&pub_bytes, &payload, &sig_bytes) {
            return VerificationOutcome {
                verdict: VerificationVerdict::RejectedInvalidSignature,
                verifier_ms: t0.elapsed().as_secs_f64() * 1000.0,
                detail: "ML-DSA-65 signature verification failed".into(),
            };
        }

        if t0.elapsed().as_secs_f64() * 1000.0 > verifier_budget_ms {
            return VerificationOutcome {
                verdict: VerificationVerdict::PendingVerificationBudget,
                verifier_ms: t0.elapsed().as_secs_f64() * 1000.0,
                detail: "verifier compute budget exceeded before V(x,y,p)".into(),
            };
        }

        let v_res = match contract.verifier_id.as_str() {
            VERIFIER_VIDEO_CONTINUATION => {
                let choice = serde_json::from_str::<serde_json::Value>(&response.answer_json_raw)
                    .ok()
                    .and_then(|answer| answer["choice"].as_u64());
                match expected_video_choice {
                    Some(expected) if choice == Some(expected as u64) => Ok(()),
                    Some(_) => Err("incorrect continuation".into()),
                    None => Err("missing local continuation label".into()),
                }
            }
            VERIFIER_SHORTEST_PATH => {
                let graph: Result<GraphProblem, _> = serde_json::from_value(contract.problem_json.clone());
                let ans: Result<ShortestPathAnswer, _> = serde_json::from_str(&response.answer_json_raw);
                let cert: Result<ShortestPathCertificate, _> =
                    serde_json::from_str(&response.certificate_json_raw);
                match (graph, ans, cert) {
                    (Ok(g), Ok(a), Ok(c)) => verify_shortest_path(&g, &a, &c),
                    _ => Err("malformed shortest_path payload".into()),
                }
            }
            VERIFIER_LATENT_ENERGY => {
                let ans: Result<LatentEnergyAnswer, _> = serde_json::from_str(&response.answer_json_raw);
                let cert: Result<LatentEnergyCertificate, _> =
                    serde_json::from_str(&response.certificate_json_raw);
                match (ans, cert) {
                    (Ok(a), Ok(c)) => verify_latent_energy(&self.expected_protocol_signature, &a, &c),
                    _ => Err("malformed latent_energy payload".into()),
                }
            }
            other => Err(format!("unknown verifier_id: {other}")),
        };

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if elapsed_ms > verifier_budget_ms {
            return VerificationOutcome {
                verdict: VerificationVerdict::PendingVerificationBudget,
                verifier_ms: elapsed_ms,
                detail: "verifier compute budget exceeded".into(),
            };
        }

        match v_res {
            Ok(()) => VerificationOutcome {
                verdict: VerificationVerdict::Accepted,
                verifier_ms: elapsed_ms,
                detail: "verified".into(),
            },
            Err(reason) => VerificationOutcome {
                verdict: VerificationVerdict::RejectedProofInvalid,
                verifier_ms: elapsed_ms,
                detail: reason,
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Section 3.1: Specialist selection policies (random, latency, PoI)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SelectionPolicy {
    Random,
    Latency,
    Poi,
}

impl SelectionPolicy {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::Latency => "latency",
            Self::Poi => "poi",
        }
    }

    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "random" => Some(Self::Random),
            "latency" => Some(Self::Latency),
            "poi" => Some(Self::Poi),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
struct AttemptRecord {
    verified_on_time: bool,
    norm_latency: f64,
    norm_cost: f64,
}

pub struct SpecialistSelector {
    policy: SelectionPolicy,
    rng: StdRng,
    window_size: usize,
    exploration_cap: f64,
    tie_band_epsilon: f64,
    total_assignments: u64,
    exploration_assignments: u64,
    /// Per-(domain, difficulty) -> peer key_id -> sliding window of last 100 attempts
    history: HashMap<(String, String), HashMap<String, VecDeque<AttemptRecord>>>,
    /// Observed EWMA latency in ms per peer key_id (for latency policy)
    ewma_latency_ms: HashMap<String, f64>,
    /// Cumulative PoI selection assignments per operator_id for near-tie load balancing
    operator_assignments: HashMap<String, u64>,
}

impl SpecialistSelector {
    pub fn new(policy: SelectionPolicy, seed: u64) -> Self {
        Self {
            policy,
            rng: StdRng::seed_from_u64(seed),
            window_size: 100,
            exploration_cap: 0.10, // PoI Section 3.1 aggregate cap independent of key count
            tie_band_epsilon: 0.15, // Balance load across distinct operators within 0.15 of top score (prevents Beta(1,1) lock-in of 5/5+ honest peers)
            total_assignments: 0,
            exploration_assignments: 0,
            history: HashMap::new(),
            ewma_latency_ms: HashMap::new(),
            operator_assignments: HashMap::new(),
        }
    }

    pub fn policy(&self) -> SelectionPolicy {
        self.policy
    }

    /// Computes Section 3.1 score: S = (successes + 1) / (attempts + 2) - 0.10*L - 0.05*C
    pub fn poi_score(&self, domain: &str, difficulty: &str, key_id: &str) -> (f64, usize) {
        let bucket_key = (domain.to_string(), difficulty.to_string());
        if let Some(peer_map) = self.history.get(&bucket_key) {
            if let Some(win) = peer_map.get(key_id) {
                if !win.is_empty() {
                    let attempts = win.len();
                    let successes = win.iter().filter(|a| a.verified_on_time).count();
                    let mean_l = win.iter().map(|a| a.norm_latency).sum::<f64>() / attempts as f64;
                    let mean_c = win.iter().map(|a| a.norm_cost).sum::<f64>() / attempts as f64;
                    let s = (successes as f64 + 1.0) / (attempts as f64 + 2.0)
                        - 0.10 * mean_l.clamp(0.0, 1.0)
                        - 0.05 * mean_c.clamp(0.0, 1.0);
                    return (s, attempts);
                }
            }
        }
        // Hierarchical domain fallback across other difficulties when bucket is cold
        let mut dom_attempts = 0usize;
        let mut dom_successes = 0usize;
        let mut dom_l = 0.0;
        let mut dom_c = 0.0;
        for ((d, _), peer_map) in &self.history {
            if d == domain {
                if let Some(win) = peer_map.get(key_id) {
                    for a in win {
                        dom_attempts += 1;
                        if a.verified_on_time {
                            dom_successes += 1;
                        }
                        dom_l += a.norm_latency;
                        dom_c += a.norm_cost;
                    }
                }
            }
        }
        if dom_attempts > 0 {
            let mean_l = dom_l / dom_attempts as f64;
            let mean_c = dom_c / dom_attempts as f64;
            // Shrink domain prior gently toward Beta(1,1) = 0.5
            let s = (dom_successes as f64 + 1.0) / (dom_attempts as f64 + 2.0)
                - 0.10 * mean_l.clamp(0.0, 1.0)
                - 0.05 * mean_c.clamp(0.0, 1.0);
            return (0.5 * 0.25 + 0.75 * s, 0);
        }
        (0.5, 0)
    }

    pub fn select_ordered(
        &mut self,
        domain: &str,
        difficulty: &str,
        candidates: &[PeerEndpoint],
        max_picks: usize,
    ) -> Vec<PeerEndpoint> {
        if candidates.is_empty() || max_picks == 0 {
            return Vec::new();
        }
        let mut pool: Vec<PeerEndpoint> = candidates.to_vec();

        match self.policy {
            SelectionPolicy::Random => {
                // Fisher-Yates shuffle without replacement
                for i in (1..pool.len()).rev() {
                    let j = self.rng.gen_range(0..=i);
                    pool.swap(i, j);
                }
                pool.truncate(max_picks);
                pool
            }
            SelectionPolicy::Latency => {
                // Sort by lowest observed EWMA RTT (unseen peers explored with optimistic 5 ms)
                let mut scored: Vec<(f64, f64, PeerEndpoint)> = pool
                    .into_iter()
                    .map(|p| {
                        let rtt = self.ewma_latency_ms.get(&p.key_id).copied().unwrap_or(5.0);
                        let tie: f64 = self.rng.gen();
                        (rtt, tie, p)
                    })
                    .collect();
                scored.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
                scored.into_iter().take(max_picks).map(|(_, _, p)| p).collect()
            }
            SelectionPolicy::Poi => {
                self.total_assignments += 1;
                let mut scored: Vec<(f64, usize, f64, PeerEndpoint)> = pool
                    .into_iter()
                    .map(|p| {
                        let (s, att) = self.poi_score(domain, difficulty, &p.key_id);
                        let tie: f64 = self.rng.gen();
                        (s, att, tie, p)
                    })
                    .collect();

                // Sybil-capped 10% aggregate exploration for limited-history candidates (< 5 attempts)
                let limited_indices: Vec<usize> = scored
                    .iter()
                    .enumerate()
                    .filter(|(_, (_, att, _, _))| *att < 5)
                    .map(|(idx, _)| idx)
                    .collect();

                let current_exp_rate = if self.total_assignments > 0 {
                    self.exploration_assignments as f64 / self.total_assignments as f64
                } else {
                    0.0
                };

                let mut result = Vec::with_capacity(max_picks);
                if !limited_indices.is_empty()
                    && current_exp_rate < self.exploration_cap
                    && self.rng.gen::<f64>() < self.exploration_cap
                {
                    let pick_pos = limited_indices[self.rng.gen_range(0..limited_indices.len())];
                    let (_, _, _, chosen) = scored.remove(pick_pos);
                    self.exploration_assignments += 1;
                    *self
                        .operator_assignments
                        .entry(chosen.operator_id.clone())
                        .or_insert(0) += 1;
                    result.push(chosen);
                }

                // Rank remaining candidates by PoI score descending, then balance near-ties across operators
                scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.2.total_cmp(&b.2)));
                while result.len() < max_picks && !scored.is_empty() {
                    let top_s = scored[0].0;
                    let pick_pos = scored
                        .iter()
                        .enumerate()
                        .take_while(|(_, (s, _, _, _))| (top_s - *s) <= self.tie_band_epsilon)
                        .min_by(|(_, (_, _, tie_a, peer_a)), (_, (_, _, tie_b, peer_b))| {
                            let load_a = self
                                .operator_assignments
                                .get(&peer_a.operator_id)
                                .copied()
                                .unwrap_or(0);
                            let load_b = self
                                .operator_assignments
                                .get(&peer_b.operator_id)
                                .copied()
                                .unwrap_or(0);
                            load_a.cmp(&load_b).then_with(|| tie_a.total_cmp(tie_b))
                        })
                        .map(|(idx, _)| idx)
                        .unwrap_or(0);
                    let (_, _, _, chosen) = scored.remove(pick_pos);
                    *self
                        .operator_assignments
                        .entry(chosen.operator_id.clone())
                        .or_insert(0) += 1;
                    result.push(chosen);
                }
                result
            }
        }
    }

    pub fn record_outcome(
        &mut self,
        domain: &str,
        difficulty: &str,
        key_id: &str,
        verified_on_time: bool,
        latency_ms: f64,
        deadline_ms: f64,
        cost: f64,
        max_cost: f64,
    ) {
        let entry = self
            .ewma_latency_ms
            .entry(key_id.to_string())
            .or_insert(latency_ms);
        *entry = 0.7 * (*entry) + 0.3 * latency_ms;

        let bucket = self
            .history
            .entry((domain.to_string(), difficulty.to_string()))
            .or_default();
        let win = bucket.entry(key_id.to_string()).or_default();
        if win.len() >= self.window_size {
            win.pop_front();
        }
        win.push_back(AttemptRecord {
            verified_on_time,
            norm_latency: (latency_ms / deadline_ms.max(1.0)).clamp(0.0, 1.0),
            norm_cost: (cost / max_cost.max(1e-6)).clamp(0.0, 1.0),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_choice_requires_the_client_label() {
        let identity = NodeIdentity::generate().unwrap();
        let contract = VerificationContract::create(
            "video_continuation",
            "rgb32",
            serde_json::json!({"continuations_rgb32": ["a", "b", "c"]}),
            VERIFIER_VIDEO_CONTINUATION,
            16384,
            1.0,
            1000.0,
            30.0,
        );
        let response = SignedResponse::create_signed(
            &identity,
            "video_test".into(),
            &contract,
            serde_json::json!({"choice": 1}),
            serde_json::json!({"latent_distances": [0.4, 0.1, 0.2]}),
            1.0,
            1.0,
        )
        .unwrap();
        let mut gate = LocalVerifierGate::new(String::new());
        assert_eq!(
            gate.verify_video_continuation(&contract, &response, 100.0, 1).verdict,
            VerificationVerdict::Accepted,
        );
        assert_eq!(
            gate.verify_video_continuation(&contract, &response, 100.0, 1).verdict,
            VerificationVerdict::RejectedReplay,
        );
        let mut gate = LocalVerifierGate::new(String::new());
        assert_eq!(
            gate.verify_video_continuation(&contract, &response, 100.0, 0).verdict,
            VerificationVerdict::RejectedProofInvalid,
        );
        let mut gate = LocalVerifierGate::new(String::new());
        assert_eq!(
            gate.verify_response(&contract, &response, 100.0).verdict,
            VerificationVerdict::RejectedProofInvalid,
        );
    }

    #[test]
    fn test_shortest_path_verifier_accepts_optimal_and_rejects_forged() {
        let g = generate_graph_problem(2026, "medium");
        let (ans, cert) = solve_shortest_path_dijkstra(&g).unwrap();
        assert!(verify_shortest_path(&g, &ans, &cert).is_ok());

        // Hostile forged proof rejected
        let (bad_ans, bad_cert) = forge_hostile_shortest_path(&g);
        assert!(verify_shortest_path(&g, &bad_ans, &bad_cert).is_err());

        // Tampered label rejected
        let mut tampered_cert = cert.clone();
        tampered_cert.labels[g.target] = tampered_cert.labels[g.target].saturating_add(1);
        assert!(verify_shortest_path(&g, &ans, &tampered_cert).is_err());
    }

    #[test]
    fn test_poi_laplace_scoring_90_of_100_beats_3_of_3() {
        let mut sel = SpecialistSelector::new(SelectionPolicy::Poi, 7);
        for _ in 0..90 {
            sel.record_outcome("shortest_path", "medium", "k_90", true, 10.0, 200.0, 0.1, 1.0);
        }
        for _ in 0..10 {
            sel.record_outcome("shortest_path", "medium", "k_90", false, 10.0, 200.0, 0.1, 1.0);
        }
        for _ in 0..3 {
            sel.record_outcome("shortest_path", "medium", "k_3", true, 10.0, 200.0, 0.1, 1.0);
        }
        let (s90, _) = sel.poi_score("shortest_path", "medium", "k_90");
        let (s3, _) = sel.poi_score("shortest_path", "medium", "k_3");
        assert!(s90 > s3, "90/100 ({s90}) should score higher than 3/3 ({s3})");
    }

    #[test]
    fn test_poi_tie_band_balances_honest_operators_and_excludes_hostile() {
        let mut sel = SpecialistSelector::new(SelectionPolicy::Poi, 42);
        let mk = |key_id: &str, operator_id: &str| PeerEndpoint {
            node_id_hex: key_id.to_string(),
            key_id: key_id.to_string(),
            pub_key_hex: String::new(),
            addr: "127.0.0.1:0".to_string(),
            operator_id: operator_id.to_string(),
            network_group: "net_a".to_string(),
            relay_addr: None,
        };
        let candidates = vec![
            mk("h1", "op_honest_1"),
            mk("h2", "op_honest_2"),
            mk("bad", "op_hostile"),
        ];
        // Both honest peers are high-quality (within tie_band_epsilon), h1 slightly faster.
        for _ in 0..30 {
            sel.record_outcome("shortest_path", "medium", "h1", true, 5.0, 100.0, 0.1, 1.0);
            sel.record_outcome("shortest_path", "medium", "h2", true, 12.0, 100.0, 0.1, 1.0);
            sel.record_outcome("shortest_path", "medium", "bad", false, 4.0, 100.0, 0.1, 1.0);
        }
        let mut counts: HashMap<String, usize> = HashMap::new();
        for _ in 0..100 {
            let picks = sel.select_ordered("shortest_path", "medium", &candidates, 1);
            *counts.entry(picks[0].operator_id.clone()).or_insert(0) += 1;
        }
        assert_eq!(counts.get("op_hostile").copied().unwrap_or(0), 0);
        let c1 = counts.get("op_honest_1").copied().unwrap_or(0);
        let c2 = counts.get("op_honest_2").copied().unwrap_or(0);
        assert!(c1 >= 40 && c2 >= 40, "expected balanced load across honest ops, got h1={c1}, h2={c2}");
    }
}
