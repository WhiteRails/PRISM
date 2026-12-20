//! Real Kademlia-inspired P2P DHT routing table and signed provider store.
//!
//! - 256-bit NodeIds with XOR distance metric and 256 k-buckets (K = 20)
//! - Signed short-lived provider records verified with ML-DSA-65 before insertion
//! - Automatic dead-peer eviction so killing the initial bootstrap node leaves routing intact

use std::collections::HashMap;

use crate::protocol::{now_unix_secs, PeerEndpoint, SignedProviderRecord};

pub const K_BUCKET_SIZE: usize = 20;
pub const ALPHA: usize = 3;

pub fn parse_node_id(hex_str: &str) -> Option<[u8; 32]> {
    let bytes = hex::decode(hex_str).ok()?;
    if bytes.len() != 32 {
        return None;
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(&bytes);
    Some(out)
}

pub fn xor_distance(a: &[u8; 32], b: &[u8; 32]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = a[i] ^ b[i];
    }
    out
}

pub fn bucket_index(self_id: &[u8; 32], other_id: &[u8; 32]) -> Option<usize> {
    let dist = xor_distance(self_id, other_id);
    for (byte_idx, &b) in dist.iter().enumerate() {
        if b != 0 {
            let lz = b.leading_zeros() as usize;
            let bit_pos = 255 - (byte_idx * 8 + lz);
            return Some(bit_pos);
        }
    }
    None // identical ID
}

#[derive(Clone, Debug)]
struct BucketEntry {
    peer: PeerEndpoint,
    last_seen_secs: u64,
    failures: u32,
}

pub struct KademliaState {
    self_id: [u8; 32],
    buckets: Vec<Vec<BucketEntry>>,
    providers: HashMap<String, Vec<SignedProviderRecord>>,
    dead_addrs: HashMap<String, u64>,
}

impl KademliaState {
    pub fn new(self_id: [u8; 32]) -> Self {
        Self {
            self_id,
            buckets: vec![Vec::new(); 256],
            providers: HashMap::new(),
            dead_addrs: HashMap::new(),
        }
    }

    pub fn is_recently_dead(&self, addr: &str, now_secs: u64) -> bool {
        self.dead_addrs
            .get(addr)
            .map(|&ts| now_secs.saturating_sub(ts) < 30)
            .unwrap_or(false)
    }

    pub fn upsert_peer(&mut self, peer: PeerEndpoint) -> bool {
        let Some(other_id) = parse_node_id(&peer.node_id_hex) else {
            return false;
        };
        let Some(idx) = bucket_index(&self.self_id, &other_id) else {
            return false; // self
        };
        let now = now_unix_secs() as u64;
        if self.is_recently_dead(&peer.addr, now) {
            return false;
        }
        let bucket = &mut self.buckets[idx];
        if let Some(pos) = bucket
            .iter()
            .position(|e| e.peer.node_id_hex == peer.node_id_hex || e.peer.addr == peer.addr)
        {
            let mut entry = bucket.remove(pos);
            entry.peer = peer;
            entry.last_seen_secs = now;
            entry.failures = 0;
            bucket.push(entry);
            return true;
        }
        if bucket.len() < K_BUCKET_SIZE {
            bucket.push(BucketEntry {
                peer,
                last_seen_secs: now,
                failures: 0,
            });
            return true;
        }
        // Evict oldest failing or least-recently-seen entry
        if let Some(fail_pos) = bucket.iter().position(|e| e.failures > 0) {
            bucket.remove(fail_pos);
            bucket.push(BucketEntry {
                peer,
                last_seen_secs: now,
                failures: 0,
            });
            return true;
        }
        // Replace LRU head if stale (> 300s)
        if now.saturating_sub(bucket[0].last_seen_secs) > 300 {
            bucket.remove(0);
            bucket.push(BucketEntry {
                peer,
                last_seen_secs: now,
                failures: 0,
            });
            return true;
        }
        false
    }

    pub fn mark_peer_failed(&mut self, addr: &str) {
        let now = now_unix_secs() as u64;
        self.dead_addrs.insert(addr.to_string(), now);
        for bucket in &mut self.buckets {
            for entry in bucket.iter_mut() {
                if entry.peer.addr == addr {
                    entry.failures = entry.failures.saturating_add(1);
                }
            }
            bucket.retain(|e| !(e.peer.addr == addr && e.failures >= 2));
        }
        // Also prune dead peer from cached providers so lookups converge immediately
        for recs in self.providers.values_mut() {
            recs.retain(|r| r.peer.addr != addr);
        }
    }

    pub fn remove_peer_by_addr(&mut self, addr: &str) {
        let now = now_unix_secs() as u64;
        self.dead_addrs.insert(addr.to_string(), now);
        for bucket in &mut self.buckets {
            bucket.retain(|e| e.peer.addr != addr);
        }
        for recs in self.providers.values_mut() {
            recs.retain(|r| r.peer.addr != addr);
        }
    }

    pub fn all_peers(&self) -> Vec<PeerEndpoint> {
        self.buckets
            .iter()
            .flat_map(|b| b.iter().map(|e| e.peer.clone()))
            .collect()
    }

    pub fn peer_count(&self) -> usize {
        self.buckets.iter().map(|b| b.len()).sum()
    }

    pub fn closest_peers(&self, target_id: &[u8; 32], limit: usize) -> Vec<PeerEndpoint> {
        let mut candidates: Vec<([u8; 32], PeerEndpoint)> = self
            .buckets
            .iter()
            .flat_map(|b| b.iter())
            .filter_map(|e| {
                let id = parse_node_id(&e.peer.node_id_hex)?;
                Some((xor_distance(target_id, &id), e.peer.clone()))
            })
            .collect();
        candidates.sort_by(|a, b| a.0.cmp(&b.0));
        candidates.into_iter().take(limit).map(|(_, p)| p).collect()
    }

    pub fn store_provider(&mut self, record: SignedProviderRecord) -> bool {
        let now = now_unix_secs() as u64;
        if self.is_recently_dead(&record.peer.addr, now) {
            return false;
        }
        if !record.verify(now) {
            return false;
        }
        self.upsert_peer(record.peer.clone());
        let entry = self
            .providers
            .entry(record.provider_key.clone())
            .or_default();
        entry.retain(|r| {
            r.peer.node_id_hex != record.peer.node_id_hex
                && now <= r.issued_at.saturating_add(r.ttl_secs)
        });
        entry.push(record);
        true
    }

    pub fn get_providers(&mut self, provider_key: &str, limit: usize) -> Vec<SignedProviderRecord> {
        let now = now_unix_secs() as u64;
        let Some(entry) = self.providers.get_mut(provider_key) else {
            return Vec::new();
        };
        entry.retain(|r| now <= r.issued_at.saturating_add(r.ttl_secs));
        entry.iter().take(limit).cloned().collect()
    }

    pub fn prune_expired(&mut self) {
        let now = now_unix_secs() as u64;
        for recs in self.providers.values_mut() {
            recs.retain(|r| now <= r.issued_at.saturating_add(r.ttl_secs));
        }
        self.providers.retain(|_, v| !v.is_empty());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::NodeIdentity;

    #[test]
    fn test_kademlia_xor_routing_and_bootstrap_eviction() {
        let self_id = NodeIdentity::generate().unwrap();
        let mut kad = KademliaState::new(self_id.node_id);

        let p1 = NodeIdentity::generate().unwrap();
        let p2 = NodeIdentity::generate().unwrap();
        let ep1 = PeerEndpoint {
            node_id_hex: p1.node_id_hex(),
            key_id: p1.key_id.clone(),
            pub_key_hex: hex::encode(&p1.pub_bytes),
            addr: "127.0.0.1:7001".into(),
            operator_id: "op_boot".into(),
            network_group: "net_a".into(),
            relay_addr: None,
        };
        let ep2 = PeerEndpoint {
            node_id_hex: p2.node_id_hex(),
            key_id: p2.key_id.clone(),
            pub_key_hex: hex::encode(&p2.pub_bytes),
            addr: "127.0.0.1:7002".into(),
            operator_id: "op_2".into(),
            network_group: "net_b".into(),
            relay_addr: None,
        };

        let rec1 = SignedProviderRecord::sign(
            &p1,
            "task:shortest_path:medium".into(),
            ep1.clone(),
            "poi-v0.1".into(),
            60,
        )
        .unwrap();
        let rec2 = SignedProviderRecord::sign(
            &p2,
            "task:shortest_path:medium".into(),
            ep2.clone(),
            "poi-v0.1".into(),
            60,
        )
        .unwrap();

        assert!(kad.store_provider(rec1));
        assert!(kad.store_provider(rec2));
        assert_eq!(kad.peer_count(), 2);
        assert_eq!(kad.get_providers("task:shortest_path:medium", 10).len(), 2);

        // Simulate killing bootstrap node
        kad.remove_peer_by_addr("127.0.0.1:7001");
        assert_eq!(kad.peer_count(), 1);
        let surviving = kad.get_providers("task:shortest_path:medium", 10);
        assert_eq!(surviving.len(), 1);
        assert_eq!(surviving[0].peer.addr, "127.0.0.1:7002");
    }
}
