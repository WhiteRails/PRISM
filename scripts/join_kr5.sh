#!/usr/bin/env bash
set -euo pipefail

# PRISM + PoI KR5 — Single-command community node join script.
# Usage:
#   ./scripts/join_kr5.sh --bootstrap <HOST:PORT> [--advertise <PUBLIC_IP:PORT>] [--network-group net_home] [--operator-id my_node]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MANIFEST="${REPO_ROOT}/rust/prism-node/Cargo.toml"

if ! command -v cargo >/dev/null 2>&1; then
  echo "Error: Rust toolchain (cargo) is required. Install via https://rustup.rs" >&2
  exit 1
fi

echo "[PRISM KR5] Building release prism-node binary..."
cargo build --release --manifest-path "${MANIFEST}" --quiet

BIN="${REPO_ROOT}/rust/prism-node/target/release/prism-node"
IDENTITY_DIR="${HOME}/.prism-node"
mkdir -p "${IDENTITY_DIR}"

echo "[PRISM KR5] Joining decentralized P2P network (Kademlia DHT + X25519+ML-KEM-768 + ML-DSA-65)..."
exec "${BIN}" join --identity-file "${IDENTITY_DIR}/identity.json" "$@"
