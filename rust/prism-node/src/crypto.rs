//! Hybrid post-quantum cryptography and authenticated encrypted channels for PRISM KR5.
//!
//! Security profile (PoI v0.1 Section 4.1):
//! - Key agreement: Hybrid X25519 + NIST FIPS 203 ML-KEM-768 -> HKDF-SHA384
//! - Traffic encryption: AES-256-GCM with directional keys and monotonic 64-bit sequence nonces
//! - Object & handshake signatures: NIST FIPS 204 ML-DSA-65
//! - Content digest: SHA-384
//! - Downgrade protection: Explicit rejection of prohibited/unknown profiles

use std::collections::HashSet;
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use aws_lc_rs::aead::{Aad, LessSafeKey, Nonce, UnboundKey, AES_256_GCM};
use aws_lc_rs::agreement::{agree_ephemeral, EphemeralPrivateKey, UnparsedPublicKey as AgreePubKey, X25519};
use aws_lc_rs::digest::{digest, SHA384};
use aws_lc_rs::hkdf::{Salt, HKDF_SHA384};
use aws_lc_rs::kem::{Ciphertext, DecapsulationKey, EncapsulationKey, ML_KEM_768};
use aws_lc_rs::rand::{SecureRandom, SystemRandom};
use aws_lc_rs::signature::{KeyPair, PqdsaKeyPair, UnparsedPublicKey, ML_DSA_65, ML_DSA_65_SIGNING};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

pub const PROTOCOL_VERSION: u32 = 1;
pub const SECURITY_PROFILE: &str = "PRISM-PQ-X25519MLKEM768+AES256GCM+ML-DSA-65+SHA384";
pub const MAX_FRAME_BYTES: usize = 8 * 1024 * 1024; // 8 MiB hard cap per encrypted frame

const PROHIBITED_PROFILES: &[&str] = &["NONE", "TLS1.2-RSA1024", "SHA1", "MD5"];

#[derive(Debug)]
pub enum CryptoError {
    RejectedProfile(String),
    InvalidSignature,
    IdentityMismatch,
    HandshakeFailed(String),
    EncryptionFailed,
    DecryptionFailed,
    FrameTooLarge(usize),
    Io(std::io::Error),
    Codec(String),
}

impl fmt::Display for CryptoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RejectedProfile(p) => write!(f, "rejected downgraded/prohibited profile: {p}"),
            Self::InvalidSignature => write!(f, "invalid ML-DSA-65 signature"),
            Self::IdentityMismatch => write!(f, "peer node_id does not match ML-DSA-65 public key"),
            Self::HandshakeFailed(m) => write!(f, "PQ hybrid handshake failed: {m}"),
            Self::EncryptionFailed => write!(f, "AES-256-GCM encryption failed"),
            Self::DecryptionFailed => write!(f, "AES-256-GCM decryption/authentication failed"),
            Self::FrameTooLarge(n) => write!(f, "frame size {n} exceeds limit {MAX_FRAME_BYTES}"),
            Self::Io(e) => write!(f, "io error: {e}"),
            Self::Codec(e) => write!(f, "codec error: {e}"),
        }
    }
}

impl std::error::Error for CryptoError {}

impl From<std::io::Error> for CryptoError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

pub fn sha384_bytes(data: &[u8]) -> [u8; 48] {
    let d = digest(&SHA384, data);
    let mut out = [0u8; 48];
    out.copy_from_slice(d.as_ref());
    out
}

pub fn sha384_hex(data: &[u8]) -> String {
    hex::encode(sha384_bytes(data))
}

pub fn node_id_from_pubkey(pub_bytes: &[u8]) -> [u8; 32] {
    let h = sha384_bytes(pub_bytes);
    let mut id = [0u8; 32];
    id.copy_from_slice(&h[..32]);
    id
}

pub fn key_id_from_pubkey(pub_bytes: &[u8]) -> String {
    sha384_hex(pub_bytes)[..24].to_string()
}

pub fn false_acceptance_bound(q_certificates: usize, verifier_eps: f64) -> f64 {
    (q_certificates as f64 * verifier_eps.max(0.0)).min(1.0)
}

#[derive(Clone, Debug)]
pub struct SecurityPolicy {
    allowed: HashSet<String>,
}

impl Default for SecurityPolicy {
    fn default() -> Self {
        let mut allowed = HashSet::new();
        allowed.insert(SECURITY_PROFILE.to_string());
        Self { allowed }
    }
}

impl SecurityPolicy {
    pub fn negotiate(&self, offered: &str) -> Result<String, CryptoError> {
        if PROHIBITED_PROFILES.contains(&offered) || !self.allowed.contains(offered) {
            return Err(CryptoError::RejectedProfile(offered.to_string()));
        }
        Ok(offered.to_string())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KeyRotationRecord {
    pub old_key_id: String,
    pub new_key_id: String,
    pub new_pub_hex: String,
    pub counter: u64,
    pub sig_by_old_hex: String,
    pub sig_by_new_hex: String,
}

#[derive(Serialize, Deserialize)]
struct PersistedIdentity {
    seed_hex: String,
    key_id: String,
    profile: String,
    rotation_counter: u64,
}

/// Pseudonymous node identity backed by NIST FIPS 204 ML-DSA-65.
pub struct NodeIdentity {
    key_pair: PqdsaKeyPair,
    seed: [u8; 32],
    pub pub_bytes: Vec<u8>,
    pub node_id: [u8; 32],
    pub key_id: String,
    pub profile: String,
    pub rotation_counter: u64,
}

impl NodeIdentity {
    pub fn generate() -> Result<Self, CryptoError> {
        let rng = SystemRandom::new();
        let mut seed = [0u8; 32];
        rng.fill(&mut seed)
            .map_err(|_| CryptoError::HandshakeFailed("CSPRNG failure".into()))?;
        Self::from_seed(seed, 0)
    }

    pub fn from_seed(seed: [u8; 32], rotation_counter: u64) -> Result<Self, CryptoError> {
        let key_pair = PqdsaKeyPair::from_seed(&ML_DSA_65_SIGNING, &seed)
            .map_err(|_| CryptoError::HandshakeFailed("ML-DSA-65 key derivation failed".into()))?;
        let pub_bytes = key_pair.public_key().as_ref().to_vec();
        let node_id = node_id_from_pubkey(&pub_bytes);
        let key_id = key_id_from_pubkey(&pub_bytes);
        Ok(Self {
            key_pair,
            seed,
            pub_bytes,
            node_id,
            key_id,
            profile: SECURITY_PROFILE.to_string(),
            rotation_counter,
        })
    }

    pub fn load_or_create(path: &Path) -> Result<Self, CryptoError> {
        if path.exists() {
            let raw = fs::read_to_string(path)?;
            let persisted: PersistedIdentity =
                serde_json::from_str(&raw).map_err(|e| CryptoError::Codec(e.to_string()))?;
            let bytes =
                hex::decode(&persisted.seed_hex).map_err(|e| CryptoError::Codec(e.to_string()))?;
            if bytes.len() != 32 {
                return Err(CryptoError::Codec("invalid seed length".into()));
            }
            let mut seed = [0u8; 32];
            seed.copy_from_slice(&bytes);
            return Self::from_seed(seed, persisted.rotation_counter);
        }
        let id = Self::generate()?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let persisted = PersistedIdentity {
            seed_hex: hex::encode(id.seed),
            key_id: id.key_id.clone(),
            profile: id.profile.clone(),
            rotation_counter: id.rotation_counter,
        };
        let serialized =
            serde_json::to_string_pretty(&persisted).map_err(|e| CryptoError::Codec(e.to_string()))?;
        fs::write(path, serialized)?;
        Ok(id)
    }

    pub fn node_id_hex(&self) -> String {
        hex::encode(self.node_id)
    }

    pub fn sign(&self, message: &[u8]) -> Result<Vec<u8>, CryptoError> {
        let mut sig = vec![0u8; ML_DSA_65_SIGNING.signature_len()];
        self.key_pair
            .sign(message, &mut sig)
            .map_err(|_| CryptoError::HandshakeFailed("ML-DSA-65 sign failed".into()))?;
        Ok(sig)
    }

    pub fn verify_mldsa65(pub_bytes: &[u8], message: &[u8], signature: &[u8]) -> bool {
        let pk = UnparsedPublicKey::new(&ML_DSA_65, pub_bytes);
        pk.verify(message, signature).is_ok()
    }

    fn rotation_payload(old_id: &str, new_id: &str, new_pub_hex: &str, counter: u64) -> Vec<u8> {
        let canon = format!("poi-key-rotation|{old_id}|{new_id}|{new_pub_hex}|{counter}");
        sha384_hex(canon.as_bytes()).into_bytes()
    }

    pub fn create_rotation(&mut self, new_identity: &mut NodeIdentity) -> Result<KeyRotationRecord, CryptoError> {
        let next_counter = self.rotation_counter + 1;
        let new_pub_hex = hex::encode(&new_identity.pub_bytes);
        let payload = Self::rotation_payload(&self.key_id, &new_identity.key_id, &new_pub_hex, next_counter);
        let sig_old = self.sign(&payload)?;
        let sig_new = new_identity.sign(&payload)?;
        self.rotation_counter = next_counter;
        new_identity.rotation_counter = next_counter;
        Ok(KeyRotationRecord {
            old_key_id: self.key_id.clone(),
            new_key_id: new_identity.key_id.clone(),
            new_pub_hex,
            counter: next_counter,
            sig_by_old_hex: hex::encode(sig_old),
            sig_by_new_hex: hex::encode(sig_new),
        })
    }

    pub fn verify_rotation(record: &KeyRotationRecord, old_pub_bytes: &[u8], last_seen_counter: u64) -> bool {
        if record.counter <= last_seen_counter {
            return false;
        }
        let Ok(new_pub_bytes) = hex::decode(&record.new_pub_hex) else {
            return false;
        };
        let Ok(sig_old) = hex::decode(&record.sig_by_old_hex) else {
            return false;
        };
        let Ok(sig_new) = hex::decode(&record.sig_by_new_hex) else {
            return false;
        };
        if key_id_from_pubkey(old_pub_bytes) != record.old_key_id
            || key_id_from_pubkey(&new_pub_bytes) != record.new_key_id
        {
            return false;
        }
        let payload = Self::rotation_payload(
            &record.old_key_id,
            &record.new_key_id,
            &record.new_pub_hex,
            record.counter,
        );
        Self::verify_mldsa65(old_pub_bytes, &payload, &sig_old)
            && Self::verify_mldsa65(&new_pub_bytes, &payload, &sig_new)
    }
}

#[derive(Serialize, Deserialize)]
struct ClientHello {
    protocol_version: u32,
    profile: String,
    node_id_hex: String,
    pub_key_hex: String,
    x25519_pub_hex: String,
    mlkem768_ek_hex: String,
    nonce_hex: String,
}

#[derive(Serialize, Deserialize)]
struct ServerHelloCore {
    protocol_version: u32,
    profile: String,
    node_id_hex: String,
    pub_key_hex: String,
    x25519_pub_hex: String,
    mlkem768_ct_hex: String,
    nonce_hex: String,
}

#[derive(Serialize, Deserialize)]
struct ServerHello {
    core: ServerHelloCore,
    sig_hex: String,
}

#[derive(Serialize, Deserialize)]
struct ClientFinish {
    sig_hex: String,
}

struct HkdfOutputLen(usize);

impl aws_lc_rs::hkdf::KeyType for HkdfOutputLen {
    fn len(&self) -> usize {
        self.0
    }
}

struct DirectionalCipher {
    key: LessSafeKey,
    iv_prefix: [u8; 4],
    seq: u64,
}

impl DirectionalCipher {
    fn new(key_bytes: &[u8], iv_prefix: [u8; 4]) -> Result<Self, CryptoError> {
        let unbound = UnboundKey::new(&AES_256_GCM, key_bytes)
            .map_err(|_| CryptoError::HandshakeFailed("invalid AES-256-GCM key".into()))?;
        Ok(Self {
            key: LessSafeKey::new(unbound),
            iv_prefix,
            seq: 0,
        })
    }

    fn next_nonce(&mut self) -> Result<(Nonce, u64), CryptoError> {
        let seq = self.seq;
        self.seq = self
            .seq
            .checked_add(1)
            .ok_or(CryptoError::EncryptionFailed)?;
        let mut nonce_bytes = [0u8; 12];
        nonce_bytes[..4].copy_from_slice(&self.iv_prefix);
        nonce_bytes[4..].copy_from_slice(&seq.to_be_bytes());
        Ok((Nonce::assume_unique_for_key(nonce_bytes), seq))
    }

    fn encrypt(&mut self, plaintext: &[u8]) -> Result<Vec<u8>, CryptoError> {
        let (nonce, seq) = self.next_nonce()?;
        let mut buf = plaintext.to_vec();
        self.key
            .seal_in_place_append_tag(nonce, Aad::from(seq.to_be_bytes()), &mut buf)
            .map_err(|_| CryptoError::EncryptionFailed)?;
        Ok(buf)
    }

    fn decrypt(&mut self, ciphertext: &[u8]) -> Result<Vec<u8>, CryptoError> {
        let (nonce, seq) = self.next_nonce()?;
        let mut buf = ciphertext.to_vec();
        let plain = self
            .key
            .open_in_place(nonce, Aad::from(seq.to_be_bytes()), &mut buf)
            .map_err(|_| CryptoError::DecryptionFailed)?;
        Ok(plain.to_vec())
    }
}

#[derive(Clone, Debug)]
pub struct PeerAuthInfo {
    pub node_id: [u8; 32],
    pub key_id: String,
    pub pub_bytes: Vec<u8>,
    pub negotiated_profile: String,
}

/// Authenticated hybrid post-quantum encrypted stream (X25519 + ML-KEM-768 + ML-DSA-65 + AES-256-GCM).
pub struct PqSession<S> {
    stream: S,
    tx_cipher: DirectionalCipher,
    rx_cipher: DirectionalCipher,
    pub peer: PeerAuthInfo,
    pub bytes_tx: u64,
    pub bytes_rx: u64,
}

async fn write_raw_frame<S: AsyncWrite + Unpin>(stream: &mut S, payload: &[u8]) -> Result<u64, CryptoError> {
    if payload.len() > MAX_FRAME_BYTES {
        return Err(CryptoError::FrameTooLarge(payload.len()));
    }
    let len_bytes = (payload.len() as u32).to_be_bytes();
    stream.write_all(&len_bytes).await?;
    stream.write_all(payload).await?;
    stream.flush().await?;
    Ok(4 + payload.len() as u64)
}

async fn read_raw_frame<S: AsyncRead + Unpin>(stream: &mut S) -> Result<(Vec<u8>, u64), CryptoError> {
    let mut len_bytes = [0u8; 4];
    stream.read_exact(&mut len_bytes).await?;
    let len = u32::from_be_bytes(len_bytes) as usize;
    if len > MAX_FRAME_BYTES {
        return Err(CryptoError::FrameTooLarge(len));
    }
    let mut buf = vec![0u8; len];
    stream.read_exact(&mut buf).await?;
    Ok((buf, 4 + len as u64))
}

fn derive_session_ciphers(
    x25519_ss: &[u8],
    mlkem_ss: &[u8],
    transcript_hash: &[u8; 48],
    is_client: bool,
) -> Result<(DirectionalCipher, DirectionalCipher), CryptoError> {
    let mut ikm = Vec::with_capacity(x25519_ss.len() + mlkem_ss.len());
    ikm.extend_from_slice(x25519_ss);
    ikm.extend_from_slice(mlkem_ss);

    let salt = Salt::new(HKDF_SHA384, transcript_hash);
    let prk = salt.extract(&ikm);
    let info: [&[u8]; 1] = [b"prism-kr5-pq-channel-v1"];
    let okm = prk
        .expand(&info, HkdfOutputLen(72))
        .map_err(|_| CryptoError::HandshakeFailed("HKDF expand failed".into()))?;
    let mut material = [0u8; 72];
    okm.fill(&mut material)
        .map_err(|_| CryptoError::HandshakeFailed("HKDF fill failed".into()))?;

    let c2s_key = &material[0..32];
    let s2c_key = &material[32..64];
    let mut c2s_iv = [0u8; 4];
    c2s_iv.copy_from_slice(&material[64..68]);
    let mut s2c_iv = [0u8; 4];
    s2c_iv.copy_from_slice(&material[68..72]);

    if is_client {
        Ok((
            DirectionalCipher::new(c2s_key, c2s_iv)?,
            DirectionalCipher::new(s2c_key, s2c_iv)?,
        ))
    } else {
        Ok((
            DirectionalCipher::new(s2c_key, s2c_iv)?,
            DirectionalCipher::new(c2s_key, c2s_iv)?,
        ))
    }
}

impl<S: AsyncRead + AsyncWrite + Unpin> PqSession<S> {
    pub async fn connect_client(
        mut stream: S,
        identity: Arc<NodeIdentity>,
        policy: &SecurityPolicy,
    ) -> Result<Self, CryptoError> {
        let rng = SystemRandom::new();
        let x_priv = EphemeralPrivateKey::generate(&X25519, &rng)
            .map_err(|_| CryptoError::HandshakeFailed("X25519 keygen failed".into()))?;
        let x_pub = x_priv
            .compute_public_key()
            .map_err(|_| CryptoError::HandshakeFailed("X25519 pubkey failed".into()))?;

        let kem_dk = DecapsulationKey::generate(&ML_KEM_768)
            .map_err(|_| CryptoError::HandshakeFailed("ML-KEM-768 keygen failed".into()))?;
        let kem_ek = kem_dk
            .encapsulation_key()
            .map_err(|_| CryptoError::HandshakeFailed("ML-KEM-768 ek failed".into()))?;
        let kem_ek_bytes = kem_ek
            .key_bytes()
            .map_err(|_| CryptoError::HandshakeFailed("ML-KEM-768 ek bytes failed".into()))?;

        let mut client_nonce = [0u8; 32];
        rng.fill(&mut client_nonce)
            .map_err(|_| CryptoError::HandshakeFailed("CSPRNG nonce failed".into()))?;

        let ch = ClientHello {
            protocol_version: PROTOCOL_VERSION,
            profile: SECURITY_PROFILE.to_string(),
            node_id_hex: identity.node_id_hex(),
            pub_key_hex: hex::encode(&identity.pub_bytes),
            x25519_pub_hex: hex::encode(x_pub.as_ref()),
            mlkem768_ek_hex: hex::encode(kem_ek_bytes.as_ref()),
            nonce_hex: hex::encode(client_nonce),
        };
        let ch_bytes = serde_json::to_vec(&ch).map_err(|e| CryptoError::Codec(e.to_string()))?;
        let mut bytes_tx = write_raw_frame(&mut stream, &ch_bytes).await?;

        let (sh_bytes, mut bytes_rx) = read_raw_frame(&mut stream).await?;
        let sh: ServerHello =
            serde_json::from_slice(&sh_bytes).map_err(|e| CryptoError::Codec(e.to_string()))?;
        if sh.core.protocol_version != PROTOCOL_VERSION {
            return Err(CryptoError::HandshakeFailed("protocol version mismatch".into()));
        }
        let negotiated = policy.negotiate(&sh.core.profile)?;

        let server_pub =
            hex::decode(&sh.core.pub_key_hex).map_err(|e| CryptoError::Codec(e.to_string()))?;
        let expected_server_id = node_id_from_pubkey(&server_pub);
        if hex::encode(expected_server_id) != sh.core.node_id_hex {
            return Err(CryptoError::IdentityMismatch);
        }

        let sh_core_bytes =
            serde_json::to_vec(&sh.core).map_err(|e| CryptoError::Codec(e.to_string()))?;
        let mut transcript = Vec::with_capacity(ch_bytes.len() + sh_core_bytes.len() + 32);
        transcript.extend_from_slice(b"PRISM-KR5-HS-V1|");
        transcript.extend_from_slice(&ch_bytes);
        transcript.extend_from_slice(&sh_core_bytes);
        let transcript_hash = sha384_bytes(&transcript);

        let mut server_sign_msg = Vec::with_capacity(64);
        server_sign_msg.extend_from_slice(b"server-auth|");
        server_sign_msg.extend_from_slice(&transcript_hash);
        let server_sig =
            hex::decode(&sh.sig_hex).map_err(|e| CryptoError::Codec(e.to_string()))?;
        if !NodeIdentity::verify_mldsa65(&server_pub, &server_sign_msg, &server_sig) {
            return Err(CryptoError::InvalidSignature);
        }

        let server_x_pub =
            hex::decode(&sh.core.x25519_pub_hex).map_err(|e| CryptoError::Codec(e.to_string()))?;
        let x25519_ss: Vec<u8> = agree_ephemeral(
            x_priv,
            AgreePubKey::new(&X25519, &server_x_pub),
            CryptoError::HandshakeFailed("X25519 agree failed".into()),
            |ss| Ok(ss.to_vec()),
        )?;

        let kem_ct_bytes =
            hex::decode(&sh.core.mlkem768_ct_hex).map_err(|e| CryptoError::Codec(e.to_string()))?;
        let mlkem_ss = kem_dk
            .decapsulate(Ciphertext::from(kem_ct_bytes.as_slice()))
            .map_err(|_| CryptoError::HandshakeFailed("ML-KEM-768 decapsulate failed".into()))?;

        let mut client_sign_msg = Vec::with_capacity(64);
        client_sign_msg.extend_from_slice(b"client-auth|");
        client_sign_msg.extend_from_slice(&transcript_hash);
        let client_sig = identity.sign(&client_sign_msg)?;
        let cf = ClientFinish {
            sig_hex: hex::encode(client_sig),
        };
        let cf_bytes = serde_json::to_vec(&cf).map_err(|e| CryptoError::Codec(e.to_string()))?;
        bytes_tx += write_raw_frame(&mut stream, &cf_bytes).await?;

        let (tx_cipher, rx_cipher) =
            derive_session_ciphers(&x25519_ss, mlkem_ss.as_ref(), &transcript_hash, true)?;

        let peer = PeerAuthInfo {
            node_id: expected_server_id,
            key_id: key_id_from_pubkey(&server_pub),
            pub_bytes: server_pub,
            negotiated_profile: negotiated,
        };
        let _ = &mut bytes_rx;
        Ok(Self {
            stream,
            tx_cipher,
            rx_cipher,
            peer,
            bytes_tx,
            bytes_rx,
        })
    }

    pub async fn accept_server(
        mut stream: S,
        identity: Arc<NodeIdentity>,
        policy: &SecurityPolicy,
    ) -> Result<Self, CryptoError> {
        let (ch_bytes, mut bytes_rx) = read_raw_frame(&mut stream).await?;
        let ch: ClientHello =
            serde_json::from_slice(&ch_bytes).map_err(|e| CryptoError::Codec(e.to_string()))?;
        if ch.protocol_version != PROTOCOL_VERSION {
            return Err(CryptoError::HandshakeFailed("protocol version mismatch".into()));
        }
        let negotiated = policy.negotiate(&ch.profile)?;

        let client_pub =
            hex::decode(&ch.pub_key_hex).map_err(|e| CryptoError::Codec(e.to_string()))?;
        let expected_client_id = node_id_from_pubkey(&client_pub);
        if hex::encode(expected_client_id) != ch.node_id_hex {
            return Err(CryptoError::IdentityMismatch);
        }

        let rng = SystemRandom::new();
        let x_priv = EphemeralPrivateKey::generate(&X25519, &rng)
            .map_err(|_| CryptoError::HandshakeFailed("X25519 keygen failed".into()))?;
        let x_pub = x_priv
            .compute_public_key()
            .map_err(|_| CryptoError::HandshakeFailed("X25519 pubkey failed".into()))?;

        let client_x_pub =
            hex::decode(&ch.x25519_pub_hex).map_err(|e| CryptoError::Codec(e.to_string()))?;
        let x25519_ss: Vec<u8> = agree_ephemeral(
            x_priv,
            AgreePubKey::new(&X25519, &client_x_pub),
            CryptoError::HandshakeFailed("X25519 agree failed".into()),
            |ss| Ok(ss.to_vec()),
        )?;

        let client_ek_bytes =
            hex::decode(&ch.mlkem768_ek_hex).map_err(|e| CryptoError::Codec(e.to_string()))?;
        let client_ek = EncapsulationKey::new(&ML_KEM_768, &client_ek_bytes)
            .map_err(|_| CryptoError::HandshakeFailed("invalid ML-KEM-768 ek".into()))?;
        let (kem_ct, mlkem_ss) = client_ek
            .encapsulate()
            .map_err(|_| CryptoError::HandshakeFailed("ML-KEM-768 encapsulate failed".into()))?;

        let mut server_nonce = [0u8; 32];
        rng.fill(&mut server_nonce)
            .map_err(|_| CryptoError::HandshakeFailed("CSPRNG nonce failed".into()))?;

        let sh_core = ServerHelloCore {
            protocol_version: PROTOCOL_VERSION,
            profile: negotiated.clone(),
            node_id_hex: identity.node_id_hex(),
            pub_key_hex: hex::encode(&identity.pub_bytes),
            x25519_pub_hex: hex::encode(x_pub.as_ref()),
            mlkem768_ct_hex: hex::encode(kem_ct.as_ref()),
            nonce_hex: hex::encode(server_nonce),
        };
        let sh_core_bytes =
            serde_json::to_vec(&sh_core).map_err(|e| CryptoError::Codec(e.to_string()))?;

        let mut transcript = Vec::with_capacity(ch_bytes.len() + sh_core_bytes.len() + 32);
        transcript.extend_from_slice(b"PRISM-KR5-HS-V1|");
        transcript.extend_from_slice(&ch_bytes);
        transcript.extend_from_slice(&sh_core_bytes);
        let transcript_hash = sha384_bytes(&transcript);

        let mut server_sign_msg = Vec::with_capacity(64);
        server_sign_msg.extend_from_slice(b"server-auth|");
        server_sign_msg.extend_from_slice(&transcript_hash);
        let server_sig = identity.sign(&server_sign_msg)?;

        let sh = ServerHello {
            core: sh_core,
            sig_hex: hex::encode(server_sig),
        };
        let sh_bytes = serde_json::to_vec(&sh).map_err(|e| CryptoError::Codec(e.to_string()))?;
        let bytes_tx = write_raw_frame(&mut stream, &sh_bytes).await?;

        let (cf_bytes, cf_rx) = read_raw_frame(&mut stream).await?;
        bytes_rx += cf_rx;
        let cf: ClientFinish =
            serde_json::from_slice(&cf_bytes).map_err(|e| CryptoError::Codec(e.to_string()))?;
        let client_sig =
            hex::decode(&cf.sig_hex).map_err(|e| CryptoError::Codec(e.to_string()))?;
        let mut client_sign_msg = Vec::with_capacity(64);
        client_sign_msg.extend_from_slice(b"client-auth|");
        client_sign_msg.extend_from_slice(&transcript_hash);
        if !NodeIdentity::verify_mldsa65(&client_pub, &client_sign_msg, &client_sig) {
            return Err(CryptoError::InvalidSignature);
        }

        let (tx_cipher, rx_cipher) =
            derive_session_ciphers(&x25519_ss, mlkem_ss.as_ref(), &transcript_hash, false)?;

        let peer = PeerAuthInfo {
            node_id: expected_client_id,
            key_id: key_id_from_pubkey(&client_pub),
            pub_bytes: client_pub,
            negotiated_profile: negotiated,
        };
        Ok(Self {
            stream,
            tx_cipher,
            rx_cipher,
            peer,
            bytes_tx,
            bytes_rx,
        })
    }

    pub async fn send_encrypted(&mut self, plaintext: &[u8]) -> Result<u64, CryptoError> {
        let ct = self.tx_cipher.encrypt(plaintext)?;
        let n = write_raw_frame(&mut self.stream, &ct).await?;
        self.bytes_tx += n;
        Ok(n)
    }

    pub async fn recv_encrypted(&mut self) -> Result<(Vec<u8>, u64), CryptoError> {
        let (ct, n) = read_raw_frame(&mut self.stream).await?;
        self.bytes_rx += n;
        let plain = self.rx_cipher.decrypt(&ct)?;
        Ok((plain, n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::duplex;

    #[test]
    fn test_security_policy_rejects_downgrades() {
        let policy = SecurityPolicy::default();
        assert!(policy.negotiate(SECURITY_PROFILE).is_ok());
        for bad in ["NONE", "TLS1.2-RSA1024", "SHA1", "MD5", "TLS1.3-RSA"] {
            assert!(policy.negotiate(bad).is_err());
        }
    }

    #[test]
    fn test_mldsa65_sign_verify_and_dual_signed_rotation() {
        let mut old_id = NodeIdentity::generate().unwrap();
        let mut new_id = NodeIdentity::generate().unwrap();
        let msg = b"prism-kr5-mldsa65-contract";
        let sig = old_id.sign(msg).unwrap();
        assert!(NodeIdentity::verify_mldsa65(&old_id.pub_bytes, msg, &sig));
        assert!(!NodeIdentity::verify_mldsa65(&old_id.pub_bytes, b"tampered", &sig));

        let rec = old_id.create_rotation(&mut new_id).unwrap();
        assert!(NodeIdentity::verify_rotation(&rec, &old_id.pub_bytes, 0));
        assert!(!NodeIdentity::verify_rotation(&rec, &old_id.pub_bytes, 1));
    }

    #[tokio::test]
    async fn test_hybrid_pq_session_handshake_and_aead_roundtrip() {
        let client_id = Arc::new(NodeIdentity::generate().unwrap());
        let server_id = Arc::new(NodeIdentity::generate().unwrap());
        let policy = SecurityPolicy::default();
        let (c_io, s_io) = duplex(128 * 1024);

        let cid_clone = client_id.clone();
        let sid_clone = server_id.clone();
        let p1 = policy.clone();
        let p2 = policy.clone();

        let (c_res, s_res) = tokio::join!(
            PqSession::connect_client(c_io, cid_clone, &p1),
            PqSession::accept_server(s_io, sid_clone, &p2),
        );
        let mut client = c_res.unwrap();
        let mut server = s_res.unwrap();

        assert_eq!(client.peer.node_id, server_id.node_id);
        assert_eq!(server.peer.node_id, client_id.node_id);
        assert_eq!(client.peer.negotiated_profile, SECURITY_PROFILE);

        client.send_encrypted(b"hello-pq-world").await.unwrap();
        let (recv, _) = server.recv_encrypted().await.unwrap();
        assert_eq!(recv, b"hello-pq-world");

        server.send_encrypted(b"verified-reply").await.unwrap();
        let (recv2, _) = client.recv_encrypted().await.unwrap();
        assert_eq!(recv2, b"verified-reply");
    }
}
