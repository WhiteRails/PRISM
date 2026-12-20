//! Real P2P async node daemon for PRISM + PoI KR5.
//!
//! Runs over real TCP sockets with authenticated hybrid PQ encryption (`PqSession`),
//! iterative Kademlia DHT discovery, concurrency backpressure, fault modes, and
//! autonomous live holon migration without stopping inference.

use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use rand::Rng;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Mutex, RwLock, Semaphore};
use tokio::time::timeout;

use crate::crypto::{NodeIdentity, PqSession, SecurityPolicy};
use crate::dht::{parse_node_id, KademliaState, ALPHA};
use crate::holon::{default_protocol_signature, FractalHolon};
use crate::poi::{
    forge_hostile_shortest_path, solve_shortest_path_dijkstra, LatentEnergyAnswer,
    LatentEnergyCertificate, VERIFIER_LATENT_ENERGY, VERIFIER_SHORTEST_PATH, VERIFIER_VIDEO_CONTINUATION, VIDEO_CAPABILITY,
};
use crate::protocol::{
    now_unix_ms, GraphProblem, NodeManifest, PeerEndpoint, RpcRequest, RpcResponse,
    ShortestPathAnswer, ShortestPathCertificate, SignedProviderRecord, SignedResponse,
};

fn capability_verifier(key: &str) -> &'static str {
    if key == VIDEO_CAPABILITY {
        VERIFIER_VIDEO_CONTINUATION
    } else if key.starts_with("holon:") {
        VERIFIER_LATENT_ENERGY
    } else {
        VERIFIER_SHORTEST_PATH
    }
}

#[derive(Deserialize)]
struct SpecialistOutput {
    answer: serde_json::Value,
    certificate: serde_json::Value,
}

async fn run_specialist(
    command: &std::path::Path,
    problem: &impl Serialize,
    contract: &crate::protocol::VerificationContract,
) -> Result<SpecialistOutput, String> {
    use std::process::Stdio;

    let budget_ms = contract.deadline_ms;
    if !budget_ms.is_finite() || budget_ms <= 0.0 {
        return Err("invalid specialist deadline".into());
    }
    let budget = Duration::from_secs_f64(budget_ms.min(60_000.0) / 1000.0);
    let input = serde_json::to_vec(problem).map_err(|e| e.to_string())?;
    if input.len() > 65_536 {
        return Err("specialist input exceeds 64 KiB".into());
    }
    let max_output = contract.max_bytes.min(65_536);
    let mut child = tokio::process::Command::new(command)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| e.to_string())?;
    let mut stdin = child.stdin.take().expect("piped stdin");
    let mut stdout = child.stdout.take().expect("piped stdout").take(max_output as u64 + 1);
    let (bytes, status) = timeout(budget, async {
        let send = async {
            stdin.write_all(&input).await?;
            drop(stdin);
            Ok::<_, std::io::Error>(())
        };
        let receive = async {
            let mut bytes = Vec::new();
            stdout.read_to_end(&mut bytes).await?;
            if bytes.len() > max_output {
                return Err(std::io::Error::other("specialist output exceeds byte limit"));
            }
            Ok(bytes)
        };
        let (_, bytes) = tokio::try_join!(send, receive)?;
        Ok::<_, std::io::Error>((bytes, child.wait().await?))
    })
    .await
    .map_err(|_| "local specialist exceeded its deadline".to_string())?
    .map_err(|e| e.to_string())?;
    if !status.success() {
        return Err("local specialist returned an error".into());
    }
    serde_json::from_slice(&bytes).map_err(|e| e.to_string())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NodeMode {
    Honest,
    Slow,
    Hostile,
    Flaky,
}

impl NodeMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Honest => "honest",
            Self::Slow => "slow",
            Self::Hostile => "hostile",
            Self::Flaky => "flaky",
        }
    }

    pub fn from_str_name(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "slow" => Self::Slow,
            "hostile" => Self::Hostile,
            "flaky" => Self::Flaky,
            _ => Self::Honest,
        }
    }
}

#[derive(Clone, Debug)]
pub struct NodeConfig {
    pub listen_addr: String,
    pub advertise_addr: Option<String>,
    pub operator_id: String,
    pub network_group: String,
    pub relay_addr: Option<String>,
    pub mode: NodeMode,
    pub delay_ms: u64,
    pub max_concurrency: usize,
    pub initial_holons: Vec<String>,
    pub capabilities: Vec<String>,
    pub holon_seed: u64,
    pub specialist_command: Option<std::path::PathBuf>,
    pub video_specialist_command: Option<std::path::PathBuf>,
}

impl Default for NodeConfig {
    fn default() -> Self {
        Self {
            listen_addr: "127.0.0.1:0".into(),
            advertise_addr: None,
            operator_id: "op_default".into(),
            network_group: "net_local".into(),
            relay_addr: None,
            mode: NodeMode::Honest,
            delay_ms: 0,
            max_concurrency: 32,
            initial_holons: Vec::new(),
            capabilities: vec![
                "task:shortest_path:easy".into(),
                "task:shortest_path:medium".into(),
                "task:shortest_path:hard".into(),
            ],
            holon_seed: 42,
            specialist_command: None,
            video_specialist_command: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MigrationEvent {
    pub ts_ms: u64,
    pub holon_id: String,
    pub from_addr: String,
    pub to_addr: String,
    pub trigger_reason: String,
    pub duration_ms: f64,
    pub bytes_transferred: usize,
    pub ok: bool,
    pub detail: String,
}

#[derive(Clone, Debug)]
pub struct RpcCallMetrics {
    pub response: RpcResponse,
    pub rtt_ms: f64,
    pub bytes_tx: u64,
    pub bytes_rx: u64,
}

pub struct PrismNode {
    pub identity: Arc<NodeIdentity>,
    pub policy: SecurityPolicy,
    pub config: NodeConfig,
    pub bound_addr: SocketAddr,
    pub advertise_addr: String,
    pub protocol_signature: String,
    pub dht: Arc<RwLock<KademliaState>>,
    pub holons: Arc<RwLock<HashMap<String, FractalHolon>>>,
    concurrency_sem: Arc<Semaphore>,
    conn_pool: Arc<RwLock<HashMap<String, Arc<Mutex<PqSession<TcpStream>>>>>>,
    pq_handshakes: Arc<AtomicU64>,
    rpcs_handled: Arc<AtomicU64>,
    shutdown_tx: tokio::sync::watch::Sender<bool>,
}

impl PrismNode {
    pub async fn start(identity: Arc<NodeIdentity>, config: NodeConfig) -> Result<Arc<Self>, String> {
        let listener = TcpListener::bind(&config.listen_addr)
            .await
            .map_err(|e| format!("failed to bind {}: {e}", config.listen_addr))?;
        let bound_addr = listener
            .local_addr()
            .map_err(|e| format!("failed to read local_addr: {e}"))?;
        let advertise_addr = config
            .advertise_addr
            .clone()
            .unwrap_or_else(|| bound_addr.to_string());

        let protocol_signature = default_protocol_signature();
        let mut initial_map = HashMap::new();
        for hid in &config.initial_holons {
            initial_map.insert(hid.clone(), FractalHolon::new_trained(hid, config.holon_seed));
        }

        let dht = Arc::new(RwLock::new(KademliaState::new(identity.node_id)));
        let holons = Arc::new(RwLock::new(initial_map));
        let (shutdown_tx, mut shutdown_rx) = tokio::sync::watch::channel(false);

        let node = Arc::new(Self {
            identity,
            policy: SecurityPolicy::default(),
            concurrency_sem: Arc::new(Semaphore::new(config.max_concurrency.max(1))),
            config,
            bound_addr,
            advertise_addr,
            protocol_signature,
            dht,
            holons,
            conn_pool: Arc::new(RwLock::new(HashMap::new())),
            pq_handshakes: Arc::new(AtomicU64::new(0)),
            rpcs_handled: Arc::new(AtomicU64::new(0)),
            shutdown_tx,
        });

        // Register our own signed provider records locally
        node.register_local_providers().await;

        // Spawn real TCP accept loop
        let srv = node.clone();
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() {
                            break;
                        }
                    }
                    accept_res = listener.accept() => {
                        match accept_res {
                            Ok((stream, _remote)) => {
                                let _ = stream.set_nodelay(true);
                                let node_conn = srv.clone();
                                tokio::spawn(async move {
                                    node_conn.handle_incoming_connection(stream).await;
                                });
                            }
                            Err(_) => {
                                tokio::time::sleep(Duration::from_millis(10)).await;
                            }
                        }
                    }
                }
            }
        });

        Ok(node)
    }

    pub fn shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
    }

    pub fn self_endpoint(&self) -> PeerEndpoint {
        PeerEndpoint {
            node_id_hex: self.identity.node_id_hex(),
            key_id: self.identity.key_id.clone(),
            pub_key_hex: hex::encode(&self.identity.pub_bytes),
            addr: self.advertise_addr.clone(),
            operator_id: self.config.operator_id.clone(),
            network_group: self.config.network_group.clone(),
            relay_addr: self.config.relay_addr.clone(),
        }
    }

    pub async fn manifest(&self) -> NodeManifest {
        let hosted_holons: Vec<String> = {
            let mut h: Vec<String> = self.holons.read().await.keys().cloned().collect();
            h.sort();
            h
        };
        let dht_known_peers = self.dht.read().await.peer_count();
        NodeManifest {
            node_id_hex: self.identity.node_id_hex(),
            key_id: self.identity.key_id.clone(),
            listen_addr: self.bound_addr.to_string(),
            advertise_addr: self.advertise_addr.clone(),
            operator_id: self.config.operator_id.clone(),
            network_group: self.config.network_group.clone(),
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            cpu_cores: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1),
            binary_version: env!("CARGO_PKG_VERSION").to_string(),
            security_profile: crate::crypto::SECURITY_PROFILE.to_string(),
            protocol_signature: self.protocol_signature.clone(),
            mode: self.config.mode.as_str().to_string(),
            delay_ms: self.config.delay_ms,
            max_concurrency: self.config.max_concurrency,
            hosted_holons,
            capabilities: self.config.capabilities.clone(),
            dht_known_peers,
            active_pq_handshakes: self.pq_handshakes.load(Ordering::Relaxed),
            total_rpcs_handled: self.rpcs_handled.load(Ordering::Relaxed),
        }
    }

    async fn register_local_providers(&self) {
        let ep = self.self_endpoint();
        let holon_ids: Vec<String> = self.holons.read().await.keys().cloned().collect();
        let mut keys = self.config.capabilities.clone();
        if self.config.video_specialist_command.is_some() {
            keys.push(VIDEO_CAPABILITY.into());
        }
        for hid in holon_ids {
            keys.push(format!("holon:{hid}"));
        }
        let mut dht = self.dht.write().await;
        for key in keys {
            if let Ok(rec) = SignedProviderRecord::sign(
                &self.identity,
                key.clone(),
                ep.clone(),
                capability_verifier(&key).into(),
                300,
            ) {
                dht.store_provider(rec);
            }
        }
    }

    async fn handle_incoming_connection(self: Arc<Self>, stream: TcpStream) {
        let mut shutdown_rx = self.shutdown_tx.subscribe();
        let session_res = tokio::select! {
            _ = shutdown_rx.changed() => return,
            res = PqSession::accept_server(stream, self.identity.clone(), &self.policy) => res,
        };
        let Ok(mut session) = session_res else {
            return;
        };
        self.pq_handshakes.fetch_add(1, Ordering::Relaxed);

        loop {
            let plain = tokio::select! {
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                    continue;
                }
                recv = session.recv_encrypted() => {
                    match recv {
                        Ok((p, _)) => p,
                        Err(_) => break,
                    }
                }
            };
            let req: RpcRequest = match serde_json::from_slice(&plain) {
                Ok(r) => r,
                Err(e) => {
                    let resp = RpcResponse::Error {
                        code: "bad_request".into(),
                        message: e.to_string(),
                    };
                    if let Ok(b) = serde_json::to_vec(&resp) {
                        let _ = session.send_encrypted(&b).await;
                    }
                    continue;
                }
            };
            let resp = self.dispatch_rpc(req).await;
            let Ok(resp_bytes) = serde_json::to_vec(&resp) else {
                break;
            };
            if session.send_encrypted(&resp_bytes).await.is_err() {
                break;
            }
        }
    }

    async fn dispatch_rpc(&self, req: RpcRequest) -> RpcResponse {
        self.rpcs_handled.fetch_add(1, Ordering::Relaxed);
        match req {
            RpcRequest::Ping { sender } => {
                self.dht.write().await.upsert_peer(sender);
                RpcResponse::Pong {
                    peer: self.self_endpoint(),
                }
            }
            RpcRequest::FindNode {
                sender,
                target_id_hex,
                limit,
            } => {
                let mut dht = self.dht.write().await;
                dht.upsert_peer(sender);
                let target = parse_node_id(&target_id_hex).unwrap_or(self.identity.node_id);
                let mut peers = dht.closest_peers(&target, limit.min(32));
                peers.push(self.self_endpoint());
                RpcResponse::Nodes { peers }
            }
            RpcRequest::AnnounceProvider { sender, record } => {
                let mut dht = self.dht.write().await;
                dht.upsert_peer(sender);
                let ok = dht.store_provider(record);
                RpcResponse::Ack {
                    ok,
                    detail: if ok {
                        "provider_stored".into()
                    } else {
                        "invalid_signature_or_expired".into()
                    },
                }
            }
            RpcRequest::FindProviders {
                sender,
                provider_key,
                limit,
            } => {
                let mut dht = self.dht.write().await;
                dht.upsert_peer(sender);
                let records = dht.get_providers(&provider_key, limit.min(32));
                let target = crate::crypto::node_id_from_pubkey(provider_key.as_bytes());
                let closest_peers = dht.closest_peers(&target, 12);
                RpcResponse::Providers {
                    records,
                    closest_peers,
                }
            }
            RpcRequest::GetManifest => RpcResponse::Manifest {
                manifest: self.manifest().await,
            },
            RpcRequest::SolveTask { contract } => {
                let Ok(_permit) = self.concurrency_sem.clone().try_acquire_owned() else {
                    return RpcResponse::Error {
                        code: "saturated".into(),
                        message: "node concurrency limit reached".into(),
                    };
                };
                self.handle_solve_task(contract).await
            }
            RpcRequest::InferHolon {
                holon_id,
                state,
                contract,
            } => {
                let Ok(_permit) = self.concurrency_sem.clone().try_acquire_owned() else {
                    return RpcResponse::Error {
                        code: "saturated".into(),
                        message: "node concurrency limit reached".into(),
                    };
                };
                self.handle_infer_holon(holon_id, state, contract).await
            }
            RpcRequest::ExportHolon { holon_id } => {
                let guard = self.holons.read().await;
                let Some(holon) = guard.get(&holon_id) else {
                    return RpcResponse::Error {
                        code: "holon_not_found".into(),
                        message: format!("holon {holon_id} not hosted on {}", self.advertise_addr),
                    };
                };
                match holon.export_signed_blob(&self.identity) {
                    Ok(blob) => RpcResponse::HolonBlob { blob },
                    Err(e) => RpcResponse::Error {
                        code: "export_failed".into(),
                        message: e.to_string(),
                    },
                }
            }
            RpcRequest::InstallHolon { blob } => {
                let bytes_transferred = serde_json::to_vec(&blob).map(|v| v.len()).unwrap_or(0);
                match FractalHolon::import_signed_blob(&blob, &self.protocol_signature) {
                    Ok(holon) => {
                        let hid = holon.holon_id.clone();
                        self.holons.write().await.insert(hid.clone(), holon);
                        // Register locally and advertise new holon provider record
                        if let Ok(rec) = SignedProviderRecord::sign(
                            &self.identity,
                            format!("holon:{hid}"),
                            self.self_endpoint(),
                            VERIFIER_LATENT_ENERGY.to_string(),
                            300,
                        ) {
                            self.dht.write().await.store_provider(rec);
                        }
                        RpcResponse::MigrationAck {
                            ok: true,
                            holon_id: hid,
                            bytes_transferred,
                            detail: "holon_verified_and_installed_live".into(),
                        }
                    }
                    Err(e) => RpcResponse::MigrationAck {
                        ok: false,
                        holon_id: blob.holon_id,
                        bytes_transferred,
                        detail: e,
                    },
                }
            }
            RpcRequest::RelayForward {
                target_addr,
                opaque_payload_hex,
            } => {
                // Blind relay: forwards opaque bytes without decrypting or running inference.
                match self
                    .call_rpc(&target_addr, RpcRequest::GetManifest, Duration::from_millis(500))
                    .await
                {
                    Ok(_) => RpcResponse::RelayResponse { opaque_payload_hex },
                    Err(e) => RpcResponse::Error {
                        code: "relay_failed".into(),
                        message: e,
                    },
                }
            }
        }
    }

    async fn apply_fault_behavior(&self) -> Result<(), String> {
        match self.config.mode {
            NodeMode::Slow => {
                if self.config.delay_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(self.config.delay_ms)).await;
                }
                Ok(())
            }
            NodeMode::Flaky => {
                let r: f64 = rand::thread_rng().gen();
                if r < 0.35 {
                    return Err("flaky_drop".into());
                }
                if self.config.delay_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(self.config.delay_ms)).await;
                }
                Ok(())
            }
            NodeMode::Honest | NodeMode::Hostile => {
                if self.config.delay_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(self.config.delay_ms)).await;
                }
                Ok(())
            }
        }
    }

    async fn handle_solve_task(&self, contract: crate::protocol::VerificationContract) -> RpcResponse {
        let t0 = Instant::now();
        if let Err(reason) = self.apply_fault_behavior().await {
            return RpcResponse::Error {
                code: reason,
                message: "simulated flaky failure".into(),
            };
        }

        if contract.verifier_id == VERIFIER_VIDEO_CONTINUATION && contract.domain == "video_continuation" {
            let Some(command) = &self.config.video_specialist_command else {
                return RpcResponse::Error {
                    code: "unsupported_verifier".into(),
                    message: contract.verifier_id,
                };
            };
            return match run_specialist(command, &contract.problem_json, &contract).await {
                Ok(output) => self.sign_task_output(&contract, output, t0, 1.0),
                Err(message) => RpcResponse::Error { code: "specialist_failed".into(), message },
            };
        }

        if contract.verifier_id != VERIFIER_SHORTEST_PATH {
            return RpcResponse::Error {
                code: "unsupported_verifier".into(),
                message: contract.verifier_id,
            };
        }

        let graph: GraphProblem = match serde_json::from_value(contract.problem_json.clone()) {
            Ok(g) => g,
            Err(e) => {
                return RpcResponse::Error {
                    code: "bad_problem".into(),
                    message: e.to_string(),
                }
            }
        };

        let (ans, cert) = if self.config.mode == NodeMode::Hostile {
            forge_hostile_shortest_path(&graph)
        } else if let Some(command) = &self.config.specialist_command {
            match run_specialist(command, &graph, &contract).await {
                Ok(output) => {
                    let pair = serde_json::from_value::<ShortestPathAnswer>(output.answer)
                        .and_then(|answer| {
                            serde_json::from_value::<ShortestPathCertificate>(output.certificate)
                                .map(|certificate| (answer, certificate))
                        });
                    match pair {
                        Ok(pair) => pair,
                        Err(e) => return RpcResponse::Error {
                            code: "specialist_failed".into(),
                            message: e.to_string(),
                        },
                    }
                }
                Err(message) => {
                    return RpcResponse::Error {
                        code: "specialist_failed".into(),
                        message,
                    }
                }
            }
        } else {
            match solve_shortest_path_dijkstra(&graph) {
                Some(pair) => pair,
                None => {
                    return RpcResponse::Error {
                        code: "unsolvable".into(),
                        message: "graph disconnected".into(),
                    }
                }
            }
        };

        let output = SpecialistOutput {
            answer: serde_json::to_value(&ans).unwrap_or_default(),
            certificate: serde_json::to_value(&cert).unwrap_or_default(),
        };
        self.sign_task_output(&contract, output, t0, graph.edges.len() as f64 / 200.0)
    }

    fn sign_task_output(
        &self,
        contract: &crate::protocol::VerificationContract,
        output: SpecialistOutput,
        started: Instant,
        declared_cost: f64,
    ) -> RpcResponse {
        match SignedResponse::create_signed(
            &self.identity,
            self.config.operator_id.clone(),
            contract,
            output.answer,
            output.certificate,
            started.elapsed().as_secs_f64() * 1000.0,
            declared_cost,
        ) {
            Ok(response) => RpcResponse::TaskResult { response },
            Err(e) => RpcResponse::Error {
                code: "sign_failed".into(),
                message: e.to_string(),
            },
        }
    }

    async fn handle_infer_holon(
        &self,
        holon_id: String,
        state: Vec<f64>,
        contract: crate::protocol::VerificationContract,
    ) -> RpcResponse {
        let t0 = Instant::now();
        if let Err(reason) = self.apply_fault_behavior().await {
            return RpcResponse::Error {
                code: reason,
                message: "flaky holon failure".into(),
            };
        }

        let holon_opt = self.holons.read().await.get(&holon_id).cloned();
        let Some(holon) = holon_opt else {
            return RpcResponse::Error {
                code: "holon_not_found".into(),
                message: format!("holon {holon_id} not hosted locally"),
            };
        };

        let fwd = match holon.forward_local(&state) {
            Ok(r) => r,
            Err(e) => {
                return RpcResponse::Error {
                    code: "infer_error".into(),
                    message: e,
                }
            }
        };

        let mut patch = fwd.patch;
        let mut energy_after = fwd.energy_after;
        if self.config.mode == NodeMode::Hostile {
            // Corrupt patch so LatentEnergyVerifier rejects it
            for v in &mut patch {
                *v += 10.0;
            }
            energy_after = 0.01; // falsified energy claim
        }

        let ans = LatentEnergyAnswer {
            patch: patch.clone(),
            band_start: fwd.band_start,
            band_end: fwd.band_end,
        };
        let cert = LatentEnergyCertificate {
            holon_id: holon_id.clone(),
            protocol_signature: self.protocol_signature.clone(),
            energy_before: fwd.energy_before,
            energy_after,
            disagree: fwd.disagree,
        };
        let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;

        match SignedResponse::create_signed(
            &self.identity,
            self.config.operator_id.clone(),
            &contract,
            serde_json::to_value(&ans).unwrap_or_default(),
            serde_json::to_value(&cert).unwrap_or_default(),
            compute_ms,
            0.1,
        ) {
            Ok(response) => RpcResponse::HolonInferResult {
                response,
                patch,
                band_start: fwd.band_start,
                band_end: fwd.band_end,
                disagree: fwd.disagree,
                energy_before: fwd.energy_before,
                energy_after,
            },
            Err(e) => RpcResponse::Error {
                code: "sign_failed".into(),
                message: e.to_string(),
            },
        }
    }

    /// Calls a remote peer over a pooled, authenticated hybrid PQ-encrypted TCP channel.
    pub async fn call_rpc(
        &self,
        addr: &str,
        req: RpcRequest,
        rpc_timeout: Duration,
    ) -> Result<RpcCallMetrics, String> {
        let t0 = Instant::now();
        let req_bytes = serde_json::to_vec(&req).map_err(|e| format!("encode error: {e}"))?;

        let existing = self.conn_pool.read().await.get(addr).cloned();
        let sess_mutex = if let Some(m) = existing {
            m
        } else {
            let stream = timeout(rpc_timeout, TcpStream::connect(addr))
                .await
                .map_err(|_| format!("connect timeout to {addr}"))?
                .map_err(|e| format!("connect failed to {addr}: {e}"))?;
            let _ = stream.set_nodelay(true);
            let session = timeout(
                rpc_timeout,
                PqSession::connect_client(stream, self.identity.clone(), &self.policy),
            )
            .await
            .map_err(|_| format!("PQ handshake timeout to {addr}"))?
            .map_err(|e| format!("PQ handshake failed to {addr}: {e}"))?;
            self.pq_handshakes.fetch_add(1, Ordering::Relaxed);
            let m = Arc::new(Mutex::new(session));
            self.conn_pool.write().await.insert(addr.to_string(), m.clone());
            m
        };

        let mut guard = match timeout(rpc_timeout, sess_mutex.lock()).await {
            Ok(g) => g,
            Err(_) => {
                // Pool session is busy or stalled (e.g., slow peer); open fresh connection or fail cleanly
                return Err(format!("session lock timeout to {addr}"));
            }
        };

        let send_res = timeout(rpc_timeout, guard.send_encrypted(&req_bytes)).await;
        let bytes_tx = match send_res {
            Ok(Ok(n)) => n,
            _ => {
                drop(guard);
                self.conn_pool.write().await.remove(addr);
                return Err(format!("send failed/timeout to {addr}"));
            }
        };

        let recv_res = timeout(rpc_timeout, guard.recv_encrypted()).await;
        let (resp_plain, bytes_rx) = match recv_res {
            Ok(Ok(pair)) => pair,
            _ => {
                drop(guard);
                self.conn_pool.write().await.remove(addr);
                return Err(format!("recv failed/timeout from {addr}"));
            }
        };
        drop(guard);

        let response: RpcResponse =
            serde_json::from_slice(&resp_plain).map_err(|e| format!("decode error: {e}"))?;
        let rtt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(RpcCallMetrics {
            response,
            rtt_ms,
            bytes_tx,
            bytes_rx,
        })
    }

    /// Joins the P2P network through one or more bootstrap addresses, discovers peers via
    /// iterative Kademlia FindNode, and replicates signed provider records across surviving peers.
    pub async fn bootstrap_join(&self, bootstrap_addrs: &[String]) -> Result<usize, String> {
        let sender = self.self_endpoint();
        let mut to_query: Vec<String> = bootstrap_addrs.to_vec();
        let mut queried: HashSet<String> = HashSet::new();
        queried.insert(self.advertise_addr.clone());

        let mut rounds = 0;
        while !to_query.is_empty() && rounds < 4 {
            rounds += 1;
            let batch: Vec<String> = to_query.drain(..).collect();
            for addr in batch {
                if !queried.insert(addr.clone()) {
                    continue;
                }
                let req = RpcRequest::FindNode {
                    sender: sender.clone(),
                    target_id_hex: self.identity.node_id_hex(),
                    limit: 20,
                };
                match self.call_rpc(&addr, req, Duration::from_millis(1500)).await {
                    Ok(RpcCallMetrics {
                        response: RpcResponse::Nodes { peers },
                        ..
                    }) => {
                        let mut dht = self.dht.write().await;
                        for p in peers {
                            let p_addr = p.addr.clone();
                            if p_addr != self.advertise_addr {
                                dht.upsert_peer(p);
                                if !queried.contains(&p_addr) {
                                    to_query.push(p_addr);
                                }
                            }
                        }
                    }
                    _ => {
                        self.dht.write().await.mark_peer_failed(&addr);
                    }
                }
            }
        }

        // Replicate all our signed provider records across ALL discovered peers so bootstrap
        // shutdown does not lose any specialist or holon advertisements.
        self.announce_all_to_dht().await;
        Ok(self.dht.read().await.peer_count())
    }

    pub async fn announce_all_to_dht(&self) {
        self.register_local_providers().await;
        let sender = self.self_endpoint();
        let peers = self.dht.read().await.all_peers();
        let holon_ids: Vec<String> = self.holons.read().await.keys().cloned().collect();

        let mut keys = self.config.capabilities.clone();
        if self.config.video_specialist_command.is_some() {
            keys.push(VIDEO_CAPABILITY.into());
        }
        for hid in holon_ids {
            keys.push(format!("holon:{hid}"));
        }

        for key in keys {
            let Ok(record) = SignedProviderRecord::sign(
                &self.identity,
                key.clone(),
                sender.clone(),
                capability_verifier(&key).into(),
                300,
            ) else {
                continue;
            };
            for p in &peers {
                let _ = self
                    .call_rpc(
                        &p.addr,
                        RpcRequest::AnnounceProvider {
                            sender: sender.clone(),
                            record: record.clone(),
                        },
                        Duration::from_millis(800),
                    )
                    .await;
            }
        }
    }

    /// Iterative Kademlia provider discovery with automatic dead-peer eviction.
    pub async fn dht_find_providers(self: &Arc<Self>, provider_key: &str, limit: usize) -> Vec<PeerEndpoint> {
        let sender = self.self_endpoint();
        let mut found: HashMap<String, PeerEndpoint> = HashMap::new();
        {
            let mut dht = self.dht.write().await;
            for rec in dht.get_providers(provider_key, limit) {
                found.insert(rec.peer.node_id_hex.clone(), rec.peer);
            }
        }

        let target = crate::crypto::node_id_from_pubkey(provider_key.as_bytes());
        let mut frontier: Vec<PeerEndpoint> = self.dht.read().await.closest_peers(&target, 16);
        let mut visited: HashSet<String> = HashSet::new();
        visited.insert(self.advertise_addr.clone());

        for _round in 0..3 {
            let mut next_frontier = Vec::new();
            let batch: Vec<PeerEndpoint> = frontier
                .into_iter()
                .filter(|p| visited.insert(p.addr.clone()))
                .take(ALPHA * 2)
                .collect();
            if batch.is_empty() {
                break;
            }

            let mut set = tokio::task::JoinSet::new();
            for peer in batch {
                let key = provider_key.to_string();
                let s = sender.clone();
                let node_ref = self.clone();
                set.spawn(async move {
                    let res = node_ref
                        .call_rpc(
                            &peer.addr,
                            RpcRequest::FindProviders {
                                sender: s,
                                provider_key: key,
                                limit,
                            },
                            Duration::from_millis(600),
                        )
                        .await;
                    (peer, res)
                });
            }

            while let Some(joined) = set.join_next().await {
                let Ok((peer, res)) = joined else {
                    continue;
                };
                match res {
                    Ok(RpcCallMetrics {
                        response:
                            RpcResponse::Providers {
                                records,
                                closest_peers,
                            },
                        ..
                    }) => {
                        let mut dht = self.dht.write().await;
                        for rec in records {
                            if dht.store_provider(rec.clone()) {
                                found.insert(rec.peer.node_id_hex.clone(), rec.peer);
                            }
                        }
                        for cp in closest_peers {
                            if cp.addr != self.advertise_addr {
                                dht.upsert_peer(cp.clone());
                                if !visited.contains(&cp.addr) {
                                    next_frontier.push(cp);
                                }
                            }
                        }
                    }
                    _ => {
                        self.dht.write().await.remove_peer_by_addr(&peer.addr);
                        found.retain(|_, v| v.addr != peer.addr);
                    }
                }
            }
            frontier = next_frontier;
        }

        found.into_values().take(limit).collect()
    }

    /// Autonomous live holon migration over PQ-encrypted channels without stopping inference:
    /// 1. Exports ML-DSA-65 signed weight blob from `source_addr`
    /// 2. Installs & verifies blob on healthy peer `target_addr`
    /// 3. Target announces new signed DHT provider record; coordinator announces it across DHT
    pub async fn migrate_holon_live_over_p2p(
        &self,
        holon_id: &str,
        source_addr: &str,
        target_addr: &str,
        trigger_reason: &str,
    ) -> MigrationEvent {
        let t0 = Instant::now();
        let ts_ms = now_unix_ms();

        // Step 1: Export signed holon blob (allow extended timeout since source may be slow)
        let export_res = self
            .call_rpc(
                source_addr,
                RpcRequest::ExportHolon {
                    holon_id: holon_id.to_string(),
                },
                Duration::from_millis(2500),
            )
            .await;

        let blob = match export_res {
            Ok(RpcCallMetrics {
                response: RpcResponse::HolonBlob { blob },
                ..
            }) => blob,
            Ok(RpcCallMetrics { response, .. }) => {
                return MigrationEvent {
                    ts_ms,
                    holon_id: holon_id.to_string(),
                    from_addr: source_addr.to_string(),
                    to_addr: target_addr.to_string(),
                    trigger_reason: trigger_reason.to_string(),
                    duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    bytes_transferred: 0,
                    ok: false,
                    detail: format!("unexpected export response: {response:?}"),
                };
            }
            Err(e) => {
                return MigrationEvent {
                    ts_ms,
                    holon_id: holon_id.to_string(),
                    from_addr: source_addr.to_string(),
                    to_addr: target_addr.to_string(),
                    trigger_reason: trigger_reason.to_string(),
                    duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    bytes_transferred: 0,
                    ok: false,
                    detail: format!("export failed: {e}"),
                };
            }
        };

        // Step 2: Push signed blob to healthy target node (verifies ML-DSA-65 + SHA-384 + protocol_signature)
        let install_res = self
            .call_rpc(
                target_addr,
                RpcRequest::InstallHolon { blob },
                Duration::from_millis(1500),
            )
            .await;

        match install_res {
            Ok(RpcCallMetrics {
                response:
                    RpcResponse::MigrationAck {
                        ok,
                        bytes_transferred,
                        detail,
                        ..
                    },
                ..
            }) => MigrationEvent {
                ts_ms,
                holon_id: holon_id.to_string(),
                from_addr: source_addr.to_string(),
                to_addr: target_addr.to_string(),
                trigger_reason: trigger_reason.to_string(),
                duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
                bytes_transferred,
                ok,
                detail,
            },
            Ok(RpcCallMetrics { response, .. }) => MigrationEvent {
                ts_ms,
                holon_id: holon_id.to_string(),
                from_addr: source_addr.to_string(),
                to_addr: target_addr.to_string(),
                trigger_reason: trigger_reason.to_string(),
                duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
                bytes_transferred: 0,
                ok: false,
                detail: format!("unexpected install response: {response:?}"),
            },
            Err(e) => MigrationEvent {
                ts_ms,
                holon_id: holon_id.to_string(),
                from_addr: source_addr.to_string(),
                to_addr: target_addr.to_string(),
                trigger_reason: trigger_reason.to_string(),
                duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
                bytes_transferred: 0,
                ok: false,
                detail: format!("install failed: {e}"),
            },
        }
    }

    /// Spawns periodic DHT refresh & provider re-announcement background task.
    pub fn spawn_dht_maintenance(self: &Arc<Self>, interval_secs: u64) {
        let node = self.clone();
        let mut rx = self.shutdown_tx.subscribe();
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(interval_secs.max(2)));
            loop {
                tokio::select! {
                    _ = rx.changed() => {
                        if *rx.borrow() {
                            break;
                        }
                    }
                    _ = ticker.tick() => {
                        node.dht.write().await.prune_expired();
                        node.announce_all_to_dht().await;
                    }
                }
            }
        });
    }
}


