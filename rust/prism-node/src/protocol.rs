//! Wire protocol definitions for PRISM + PoI KR5 P2P network.

use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::crypto::{key_id_from_pubkey, sha384_hex, NodeIdentity, SECURITY_PROFILE};

pub fn now_unix_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PeerEndpoint {
    pub node_id_hex: String,
    pub key_id: String,
    pub pub_key_hex: String,
    pub addr: String,
    pub operator_id: String,
    pub network_group: String,
    #[serde(default)]
    pub relay_addr: Option<String>,
}

/// Short-lived signed DHT provider advertisement (PoI Section 3).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SignedProviderRecord {
    pub provider_key: String, // e.g. "task:shortest_path:medium" or "holon:H1_b0"
    pub peer: PeerEndpoint,
    pub verifier_version: String,
    pub issued_at: u64,
    pub ttl_secs: u64,
    pub sig_hex: String,
}

impl SignedProviderRecord {
    pub fn signing_payload(
        provider_key: &str,
        peer: &PeerEndpoint,
        verifier_version: &str,
        issued_at: u64,
        ttl_secs: u64,
    ) -> Vec<u8> {
        let canon = format!(
            "prism-dht-provider|{}|{}|{}|{}|{}|{}|{}|{}",
            provider_key,
            peer.node_id_hex,
            peer.addr,
            peer.operator_id,
            peer.network_group,
            verifier_version,
            issued_at,
            ttl_secs
        );
        sha384_hex(canon.as_bytes()).into_bytes()
    }

    pub fn sign(
        identity: &NodeIdentity,
        provider_key: String,
        peer: PeerEndpoint,
        verifier_version: String,
        ttl_secs: u64,
    ) -> Result<Self, crate::crypto::CryptoError> {
        let issued_at = now_unix_secs() as u64;
        let payload = Self::signing_payload(&provider_key, &peer, &verifier_version, issued_at, ttl_secs);
        let sig = identity.sign(&payload)?;
        Ok(Self {
            provider_key,
            peer,
            verifier_version,
            issued_at,
            ttl_secs,
            sig_hex: hex::encode(sig),
        })
    }

    pub fn verify(&self, now_secs: u64) -> bool {
        if now_secs > self.issued_at.saturating_add(self.ttl_secs) {
            return false;
        }
        let Ok(pub_bytes) = hex::decode(&self.peer.pub_key_hex) else {
            return false;
        };
        if key_id_from_pubkey(&pub_bytes) != self.peer.key_id {
            return false;
        }
        let expected_nid = hex::encode(crate::crypto::node_id_from_pubkey(&pub_bytes));
        if expected_nid != self.peer.node_id_hex {
            return false;
        }
        let Ok(sig_bytes) = hex::decode(&self.sig_hex) else {
            return false;
        };
        let payload = Self::signing_payload(
            &self.provider_key,
            &self.peer,
            &self.verifier_version,
            self.issued_at,
            self.ttl_secs,
        );
        NodeIdentity::verify_mldsa65(&pub_bytes, &payload, &sig_bytes)
    }
}

/// Weighted directed graph task for Section 2.2 ShortestPathVerifier.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GraphProblem {
    pub n_vertices: usize,
    pub source: usize,
    pub target: usize,
    pub edges: Vec<(usize, usize, u64)>, // (u, v, positive integer weight)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShortestPathAnswer {
    pub path: Vec<usize>,
    pub total_cost: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShortestPathCertificate {
    pub labels: Vec<u64>,
}

/// Pre-discovery verification contract (PoI Section 2).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VerificationContract {
    pub task_id: String,
    pub domain: String,
    pub difficulty: String,
    pub problem_json: serde_json::Value,
    pub verifier_id: String,
    pub max_bytes: usize,
    pub max_cost: f64,
    pub deadline_ms: f64,
    pub expires_at: f64,
    pub security_profile: String,
}

impl VerificationContract {
    pub fn create(
        domain: impl Into<String>,
        difficulty: impl Into<String>,
        problem_json: serde_json::Value,
        verifier_id: impl Into<String>,
        max_bytes: usize,
        max_cost: f64,
        deadline_ms: f64,
        ttl_s: f64,
    ) -> Self {
        Self {
            task_id: Uuid::new_v4().to_string(),
            domain: domain.into(),
            difficulty: difficulty.into(),
            problem_json,
            verifier_id: verifier_id.into(),
            max_bytes,
            max_cost,
            deadline_ms,
            expires_at: now_unix_secs() + ttl_s,
            security_profile: SECURITY_PROFILE.to_string(),
        }
    }

    pub fn digest(&self) -> String {
        let bytes = serde_json::to_vec(self).unwrap_or_default();
        sha384_hex(&bytes)
    }
}

/// Signed specialist response binding task_id, contract_digest, answer_digest, and cert_digest.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SignedResponse {
    pub task_id: String,
    pub contract_digest: String,
    pub key_id: String,
    pub pub_key_hex: String,
    pub operator_id: String,
    pub answer_json_raw: String,
    pub certificate_json_raw: String,
    pub answer_digest: String,
    pub cert_digest: String,
    pub compute_ms: f64,
    pub declared_cost: f64,
    pub sig_hex: String,
}

impl SignedResponse {
    pub fn signing_payload(
        task_id: &str,
        contract_digest: &str,
        answer_digest: &str,
        cert_digest: &str,
        key_id: &str,
    ) -> Vec<u8> {
        let canon = format!(
            "poi-response|{}|{}|{}|{}|{}",
            task_id, contract_digest, answer_digest, cert_digest, key_id
        );
        sha384_hex(canon.as_bytes()).into_bytes()
    }

    pub fn create_signed(
        identity: &NodeIdentity,
        operator_id: String,
        contract: &VerificationContract,
        answer_json: serde_json::Value,
        certificate_json: serde_json::Value,
        compute_ms: f64,
        declared_cost: f64,
    ) -> Result<Self, crate::crypto::CryptoError> {
        let answer_json_raw = serde_json::to_string(&answer_json).unwrap_or_default();
        let certificate_json_raw = serde_json::to_string(&certificate_json).unwrap_or_default();
        let answer_digest = sha384_hex(answer_json_raw.as_bytes());
        let cert_digest = sha384_hex(certificate_json_raw.as_bytes());
        let contract_digest = contract.digest();
        let payload = Self::signing_payload(
            &contract.task_id,
            &contract_digest,
            &answer_digest,
            &cert_digest,
            &identity.key_id,
        );
        let sig = identity.sign(&payload)?;
        Ok(Self {
            task_id: contract.task_id.clone(),
            contract_digest,
            key_id: identity.key_id.clone(),
            pub_key_hex: hex::encode(&identity.pub_bytes),
            operator_id,
            answer_json_raw,
            certificate_json_raw,
            answer_digest,
            cert_digest,
            compute_ms,
            declared_cost,
            sig_hex: hex::encode(sig),
        })
    }

    pub fn payload_bytes(&self) -> usize {
        serde_json::to_vec(self).map(|v| v.len()).unwrap_or(usize::MAX)
    }
}

/// Signed serialized PRISM holon weights for live migration (KR3/KR5).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SignedHolonBlob {
    pub holon_id: String,
    pub level: u8,
    pub dim: usize,
    pub band_start: usize,
    pub band_end: usize,
    pub protocol_signature: String,
    pub weights_json_raw: String,
    pub weights_digest: String,
    pub source_node_id_hex: String,
    pub source_pub_key_hex: String,
    pub issued_at_ms: u64,
    pub sig_hex: String,
}

impl SignedHolonBlob {
    pub fn signing_payload(
        holon_id: &str,
        protocol_signature: &str,
        weights_digest: &str,
        source_node_id_hex: &str,
        issued_at_ms: u64,
    ) -> Vec<u8> {
        let canon = format!(
            "prism-holon-migration|{}|{}|{}|{}|{}",
            holon_id, protocol_signature, weights_digest, source_node_id_hex, issued_at_ms
        );
        sha384_hex(canon.as_bytes()).into_bytes()
    }

    pub fn verify(&self, expected_protocol_signature: &str) -> bool {
        if self.protocol_signature != expected_protocol_signature {
            return false;
        }
        if sha384_hex(self.weights_json_raw.as_bytes()) != self.weights_digest {
            return false;
        }
        let Ok(pub_bytes) = hex::decode(&self.source_pub_key_hex) else {
            return false;
        };
        if hex::encode(crate::crypto::node_id_from_pubkey(&pub_bytes)) != self.source_node_id_hex {
            return false;
        }
        let Ok(sig_bytes) = hex::decode(&self.sig_hex) else {
            return false;
        };
        let payload = Self::signing_payload(
            &self.holon_id,
            &self.protocol_signature,
            &self.weights_digest,
            &self.source_node_id_hex,
            self.issued_at_ms,
        );
        NodeIdentity::verify_mldsa65(&pub_bytes, &payload, &sig_bytes)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NodeManifest {
    pub node_id_hex: String,
    pub key_id: String,
    pub listen_addr: String,
    pub advertise_addr: String,
    pub operator_id: String,
    pub network_group: String,
    pub os: String,
    pub arch: String,
    pub cpu_cores: usize,
    pub binary_version: String,
    pub security_profile: String,
    pub protocol_signature: String,
    pub mode: String,
    pub delay_ms: u64,
    pub max_concurrency: usize,
    pub hosted_holons: Vec<String>,
    pub capabilities: Vec<String>,
    pub dht_known_peers: usize,
    pub active_pq_handshakes: u64,
    pub total_rpcs_handled: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum RpcRequest {
    Ping {
        sender: PeerEndpoint,
    },
    FindNode {
        sender: PeerEndpoint,
        target_id_hex: String,
        limit: usize,
    },
    AnnounceProvider {
        sender: PeerEndpoint,
        record: SignedProviderRecord,
    },
    FindProviders {
        sender: PeerEndpoint,
        provider_key: String,
        limit: usize,
    },
    SolveTask {
        contract: VerificationContract,
    },
    InferHolon {
        holon_id: String,
        state: Vec<f64>,
        contract: VerificationContract,
    },
    ExportHolon {
        holon_id: String,
    },
    InstallHolon {
        blob: SignedHolonBlob,
    },
    GetManifest,
    /// Blind encrypted relay forwarding (relay never decrypts inner payload or runs inference).
    RelayForward {
        target_addr: String,
        opaque_payload_hex: String,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum RpcResponse {
    Pong {
        peer: PeerEndpoint,
    },
    Nodes {
        peers: Vec<PeerEndpoint>,
    },
    Ack {
        ok: bool,
        detail: String,
    },
    Providers {
        records: Vec<SignedProviderRecord>,
        closest_peers: Vec<PeerEndpoint>,
    },
    TaskResult {
        response: SignedResponse,
    },
    HolonInferResult {
        response: SignedResponse,
        patch: Vec<f64>,
        band_start: usize,
        band_end: usize,
        disagree: f64,
        energy_before: f64,
        energy_after: f64,
    },
    HolonBlob {
        blob: SignedHolonBlob,
    },
    MigrationAck {
        ok: bool,
        holon_id: String,
        bytes_transferred: usize,
        detail: String,
    },
    Manifest {
        manifest: NodeManifest,
    },
    RelayResponse {
        opaque_payload_hex: String,
    },
    Error {
        code: String,
        message: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verification_contract_survives_wire_roundtrip() {
        let mut contract = VerificationContract::create(
            "video_continuation",
            "rgb32",
            serde_json::json!({"input": 0.12}),
            "poi-video-continuation-v0.1",
            16_384,
            1.0,
            5000.0,
            6.0,
        );
        let timestamp = 1_798_000_000_f64.to_bits();
        for offset in 0..1024 {
            contract.expires_at = f64::from_bits(timestamp + offset);
            let request = RpcRequest::SolveTask { contract: contract.clone() };
            let bytes = serde_json::to_vec(&request).unwrap();
            let RpcRequest::SolveTask { contract: received } =
                serde_json::from_slice::<RpcRequest>(&bytes).unwrap()
            else {
                panic!("expected SolveTask after deserializing");
            };
            assert_eq!(received.digest(), contract.digest());
        }
    }
}
