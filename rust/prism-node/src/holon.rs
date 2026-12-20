//! Native Rust PRISM FractalHolon engine with signed live weight serialization/migration.
//!
//! Each holon operates on a spectral band slice [band_start..band_end) of a latent vector
//! of dimension `HOLON_DIM = 32` (4 bands of 8 dims: H1_b0, H1_b1, H1_b2, H1_b3).
//! Live migration exports weights signed with the source node's ML-DSA-65 key and verified
//! against the network's SHA-384 `protocol_signature` before hot installation.

use rand::{Rng, SeedableRng};
use rand::rngs::StdRng;
use serde::{Deserialize, Serialize};

use crate::crypto::{sha384_hex, CryptoError, NodeIdentity};
use crate::protocol::{now_unix_ms, SignedHolonBlob};

pub const HOLON_DIM: usize = 32;
pub const NUM_BANDS: usize = 4;
pub const BAND_WIDTH: usize = HOLON_DIM / NUM_BANDS;

pub fn default_protocol_signature() -> String {
    sha384_hex(b"PRISM-KR5-FRACTAL-JEPA-D32-B4-V1")[..32].to_string()
}

pub fn band_slice_for_holon(holon_id: &str) -> (usize, usize) {
    match holon_id {
        "H1_b0" => (0, BAND_WIDTH),
        "H1_b1" => (BAND_WIDTH, 2 * BAND_WIDTH),
        "H1_b2" => (2 * BAND_WIDTH, 3 * BAND_WIDTH),
        "H1_b3" => (3 * BAND_WIDTH, 4 * BAND_WIDTH),
        _ => (0, HOLON_DIM),
    }
}

pub fn default_holon_ids() -> Vec<String> {
    vec![
        "H1_b0".to_string(),
        "H1_b1".to_string(),
        "H1_b2".to_string(),
        "H1_b3".to_string(),
    ]
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HolonWeights {
    /// Linear predictor matrix flattened (band_len x band_len) for residual denoising.
    pub w_main: Vec<f64>,
    /// Secondary critic weights for epistemic disagreement estimate.
    pub w_critic: Vec<f64>,
    /// Learned bias per band dimension.
    pub bias: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct FractalHolon {
    pub holon_id: String,
    pub level: u8,
    pub dim: usize,
    pub band_start: usize,
    pub band_end: usize,
    pub protocol_signature: String,
    pub weights: HolonWeights,
}

#[derive(Clone, Debug)]
pub struct HolonForwardResult {
    pub patch: Vec<f64>,
    pub band_start: usize,
    pub band_end: usize,
    pub disagree: f64,
    pub energy_before: f64,
    pub energy_after: f64,
}

impl FractalHolon {
    /// Deterministically initializes a trained spectral holon for its band slice.
    pub fn new_trained(holon_id: &str, seed: u64) -> Self {
        let (band_start, band_end) = band_slice_for_holon(holon_id);
        let bw = band_end - band_start;
        let mut rng = StdRng::seed_from_u64(seed ^ (band_start as u64 + 17));
        let mut w_main = vec![0.0; bw * bw];
        let mut w_critic = vec![0.0; bw * bw];
        let mut bias = vec![0.0; bw];

        // Contractive spectral filter + slight cross-coupling: reduces residual energy toward target manifold.
        for i in 0..bw {
            for j in 0..bw {
                if i == j {
                    w_main[i * bw + j] = 0.22 + rng.gen_range(-0.02..0.02);
                    w_critic[i * bw + j] = 0.24 + rng.gen_range(-0.02..0.02);
                } else {
                    w_main[i * bw + j] = rng.gen_range(-0.015..0.015);
                    w_critic[i * bw + j] = rng.gen_range(-0.015..0.015);
                }
            }
            bias[i] = rng.gen_range(-0.005..0.005);
        }

        Self {
            holon_id: holon_id.to_string(),
            level: if holon_id == "H0_root" { 0 } else { 1 },
            dim: HOLON_DIM,
            band_start,
            band_end,
            protocol_signature: default_protocol_signature(),
            weights: HolonWeights {
                w_main,
                w_critic,
                bias,
            },
        }
    }

    /// Runs local spectral refinement on `state[band_start..band_end]`.
    /// Energy is L2 squared norm on the band slice (lower is better, matching PRISM benchmarks).
    pub fn forward_local(&self, state: &[f64]) -> Result<HolonForwardResult, String> {
        if state.len() != self.dim {
            return Err(format!("expected state dim {}, got {}", self.dim, state.len()));
        }
        let slice = &state[self.band_start..self.band_end];
        let bw = slice.len();
        let energy_before: f64 = slice.iter().map(|x| x * x).sum();

        let mut out_main = vec![0.0; bw];
        let mut out_critic = vec![0.0; bw];
        for i in 0..bw {
            let mut acc_m = self.weights.bias[i];
            let mut acc_c = self.weights.bias[i];
            for j in 0..bw {
                acc_m += self.weights.w_main[i * bw + j] * slice[j];
                acc_c += self.weights.w_critic[i * bw + j] * slice[j];
            }
            // Smooth bounded activation matching anchored port stability
            out_main[i] = acc_m.tanh() * 1.5;
            out_critic[i] = acc_c.tanh() * 1.5;
        }

        let energy_after: f64 = out_main.iter().map(|x| x * x).sum();
        let disagree: f64 = out_main
            .iter()
            .zip(out_critic.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            / (bw as f64);

        Ok(HolonForwardResult {
            patch: out_main,
            band_start: self.band_start,
            band_end: self.band_end,
            disagree,
            energy_before,
            energy_after,
        })
    }

    /// Exports signed holon weights for live migration over PQ-encrypted P2P channels.
    pub fn export_signed_blob(&self, identity: &NodeIdentity) -> Result<SignedHolonBlob, CryptoError> {
        let weights_json_raw =
            serde_json::to_string(&self.weights).map_err(|e| CryptoError::Codec(e.to_string()))?;
        let weights_digest = sha384_hex(weights_json_raw.as_bytes());
        let source_node_id_hex = identity.node_id_hex();
        let issued_at_ms = now_unix_ms();
        let payload = SignedHolonBlob::signing_payload(
            &self.holon_id,
            &self.protocol_signature,
            &weights_digest,
            &source_node_id_hex,
            issued_at_ms,
        );
        let sig = identity.sign(&payload)?;
        Ok(SignedHolonBlob {
            holon_id: self.holon_id.clone(),
            level: self.level,
            dim: self.dim,
            band_start: self.band_start,
            band_end: self.band_end,
            protocol_signature: self.protocol_signature.clone(),
            weights_json_raw,
            weights_digest,
            source_node_id_hex,
            source_pub_key_hex: hex::encode(&identity.pub_bytes),
            issued_at_ms,
            sig_hex: hex::encode(sig),
        })
    }

    /// Verifies ML-DSA-65 signature, SHA-384 digest, and protocol_signature before importing.
    pub fn import_signed_blob(
        blob: &SignedHolonBlob,
        expected_protocol_signature: &str,
    ) -> Result<Self, String> {
        if !blob.verify(expected_protocol_signature) {
            return Err("invalid holon migration blob signature, digest, or protocol_signature".into());
        }
        let weights: HolonWeights = serde_json::from_str(&blob.weights_json_raw)
            .map_err(|e| format!("corrupt holon weights JSON: {e}"))?;
        let bw = blob.band_end.saturating_sub(blob.band_start);
        if blob.dim != HOLON_DIM || weights.w_main.len() != bw * bw || weights.bias.len() != bw {
            return Err("holon weight tensor dimensions mismatch".into());
        }
        Ok(Self {
            holon_id: blob.holon_id.clone(),
            level: blob.level,
            dim: blob.dim,
            band_start: blob.band_start,
            band_end: blob.band_end,
            protocol_signature: blob.protocol_signature.clone(),
            weights,
        })
    }
}

/// Generates a synthetic latent state with excited spectral energy on target band(s).
pub fn sample_latent_state(seed: u64, active_bands: &[usize]) -> Vec<f64> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut state = vec![0.0; HOLON_DIM];
    for i in 0..HOLON_DIM {
        state[i] = rng.gen_range(-0.04..0.04);
    }
    for &b in active_bands {
        if b < NUM_BANDS {
            let s = b * BAND_WIDTH;
            for i in s..(s + BAND_WIDTH) {
                state[i] = rng.gen_range(0.45..1.15) * if rng.gen_bool(0.5) { 1.0 } else { -1.0 };
            }
        }
    }
    state
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_holon_forward_reduces_energy_and_signed_migration_verifies() {
        let id = NodeIdentity::generate().unwrap();
        let holon = FractalHolon::new_trained("H1_b1", 42);
        let state = sample_latent_state(100, &[1]);
        let res = holon.forward_local(&state).unwrap();
        assert!(res.energy_after < res.energy_before);
        assert_eq!(res.patch.len(), BAND_WIDTH);

        let mut blob = holon.export_signed_blob(&id).unwrap();
        let imported = FractalHolon::import_signed_blob(&blob, &default_protocol_signature()).unwrap();
        let res2 = imported.forward_local(&state).unwrap();
        assert!((res.energy_after - res2.energy_after).abs() < 1e-12);

        // Tamper protocol signature -> must reject
        blob.protocol_signature = "wrong-sig".into();
        assert!(FractalHolon::import_signed_blob(&blob, &default_protocol_signature()).is_err());
    }
}
