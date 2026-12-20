# `prism-node` — Rust P2P Node for KR5 (Real Distributed Network)

Standalone Rust implementation of **PRISM + Proof of Intelligence (PoI)** designed for **KR5 — Real Distributed Network** (at least 7 independent physical computers across 3+ separate Internet networks, zero simulated latency, zero central inference server).

## Cryptographic & P2P Architecture
- **Hybrid Post-Quantum Transport (`src/crypto.rs`):** Every TCP peer connection performs an authenticated hybrid handshake combining **X25519** + **NIST FIPS 203 ML-KEM-768** (`aws-lc-rs`) -> **HKDF-SHA384** -> directional **AES-256-GCM** with strictly monotonic 64-bit sequence nonces, mutually authenticated via **NIST FIPS 204 ML-DSA-65** over the **SHA-384** handshake transcript. Prohibited/downgraded profiles (`NONE`, `TLS1.2-RSA1024`, `SHA1`, `MD5`) are rejected.
- **Autonomous P2P Discovery (`src/dht.rs`, `src/node.rs`):** 256-bit XOR Kademlia routing table (`K=20`, `ALPHA=3`) storing **ML-DSA-65 signed short-lived provider records** for specialist task families and PRISM holons, with automatic dead-peer eviction so disconnecting the initial bootstrap node leaves routing intact.
- **Native PRISM Holons & Autonomous Live Migration (`src/holon.rs`, `src/node.rs`):** Spectral holons (`H1_b0..H1_b3`) export/import **ML-DSA-65 signed weight blobs** verified against the network's `SHA-384` `protocol_signature`, triggered dynamically *during active inference* when a peer becomes slow or times out.
- **Independent Local Verification & Selection (`src/poi.rs`):** Pre-verification gating (signature, SHA-384 contract/answer/certificate digests, size, expiry, replay protection, verifier compute cap) + `ShortestPathVerifier` (`d(v) - d(u) <= w(u, v)` optimality check without solving) + `LatentEnergyVerifier` + `random`, `latency`, and `poi` (Section 3.1 sliding window + Sybil-capped 10% exploration) selectors.
- **Auditability (`src/bench.rs`):** Emits raw per-query `queries.jsonl`, `migrations.jsonl`, `manifests.json`, `summary.json`, and `checksums.sha384`, plus a deterministic offline `analyze` command verifying SHA-384 integrity and recomputing 95% block-clustered CIs against the frozen `+5.0 pp` threshold.

## Single-Command Community Onboarding

1. **Start an initial bootstrap seed node** (can be disconnected after DHT convergence):
```bash
cargo run --release --manifest-path rust/prism-node/Cargo.toml -- \
  bootstrap --listen 0.0.0.0:7001 --advertise <PUBLIC_IP>:7001 --network-group net_a --operator-id op_seed
```

2. **Any Hive participant joins their computer with a single command:**
```bash
./scripts/join_kr5.sh --bootstrap <SEED_IP>:7001 --advertise <MY_IP>:7002 --listen 0.0.0.0:7002 --network-group net_b --operator-id op_alice
```

3. **Run the 10,000-query KR5 benchmark** (paired across `random`, `latency`, `poi`):
```bash
cargo run --release --manifest-path rust/prism-node/Cargo.toml -- \
  bench --bootstrap <PEER_IP>:7002 --queries 10000 --policies random,latency,poi --migrate-holon H1_b2 --out-dir ./kr5_run
```

4. **Verify SHA-384 checksums and reproduce tables offline:**
```bash
cargo run --release --manifest-path rust/prism-node/Cargo.toml -- analyze --in-dir ./kr5_run
```

## Local Multi-Node Socket Validation (Single Host — Pre-Deployment Check)
> **Scope caveat:** `local-cluster` validates real TCP sockets, real hybrid PQ crypto, bootstrap shutdown, autonomous live migration, and 10,000-query PoI benchmarking on 1 host; it does **not** substitute for the 7 physical computers across 3 independent Internet networks required to close KR5.

```bash
cargo test --manifest-path rust/prism-node/Cargo.toml
cargo run --release --manifest-path rust/prism-node/Cargo.toml -- local-cluster --nodes 7 --queries 10000 --out-dir ./kr5_local_10k
```

## Local AI specialists and capacity comparison

See [the PoI field trial runbook](../../docs/POI_FIELD_TRIAL.md) for running
model-backed peers, onboarding independent operators, and comparing solo,
replica and diverse specialist cohorts under matched budgets.
