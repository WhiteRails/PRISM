# PRISM

**Predictive Refracted Intelligence via Semantic Mesh**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB.svg)](pyproject.toml)

> **Distributed, fractal, energy-guided intelligence: oracle-free conditional P2P compute without global backpropagation or monolithic datacenters.**

---

## Project Goal

The goal of **PRISM** is to **break the dense, centralized compute bottleneck of modern AI** by building an open, reproducible architecture capable of scaling inference and continual learning across distributed peer-to-peer nodes worldwide.

Instead of running a massive dense model on every query and synchronizing global gradients across giant GPU clusters, PRISM aims to prove and operationalize a network where:

1. **Compute is proportional to surprise (oracle-free):** simple queries resolve immediately at the root node (*early-exit*) using learned epistemic uncertainty; only inputs with high predicted surprise refract into deeper specialist nodes.
2. **Learning is strictly local:** each module learns directly from local state pairs using dual-head **JEPA** predictors, local **Adam + Experience Replay**, and **VICReg** anti-collapse regularization—zero global backpropagation across the network.
3. **Meaning defines topology:** peers discover each other by semantic proximity (`SimHashLSH` + `SemanticDHT`), and frequently co-activated modules migrate their serialized weights onto local nodes (Hebbian network topology, BitTorrent-style swarming).
4. **The mesh survives drift, cold starts, and Byzantine peers:** an anchored protocol port plus **orthogonal Procrustes cold-start alignment** acts as a "semantic TCP/IP" layer, while **Canary Probes** and energy-based BGP reputation isolate noisy or malicious peers.

---

## Four-Pillar Architecture

```text
  State s_in ──► [ H0_root (Macro + Surprise Critic + Dual Epistemic Heads) ]
                        │
     Ê_total <= τ_stop  ├──► Blind Early-Exit (1 hop, 0 ms network RTT)
                        │
     Ê_total > τ_stop   ▼
             [ Spectral Prism (orthogonal bands) ]
              ├── Band A (low Ê_b)   ──► skipped
              ├── Band B (high Ê_b)  ──► LSH DHT + BGP ──► [ H1_bandB ] ──► [ H2_sub ]
              └── Band C (high Ê_b)  ──► LSH DHT + BGP ──► [ H1_bandC ]
                        │                                           │
                        └────── Async Gather + Timeout Bounds ◄─────┘
```

1. **Oracle-Free Fractal Holons (`prism/holon.py`):** every unit is a self-contained mini-JEPA with dual predictor heads (`LocalAdamMLP` + local replay buffer) and a learned `Surprise Critic` over `[s_in, s_in^2]`. At test time, `infer_blind()` decides early-exit and refraction bands *without ever seeing ground truth*.
2. **Semantic BGP + LSH DHT (`prism/network.py`, `prism/math_utils.py`):** `SimHashLSH` indexes specialist centroids in `SemanticDHT`; each parent router maintains `(centroid, reputation)` updated strictly from post-hoc energy reduction ($\Delta E$) and periodic **Canary Probes**.
3. **Anchored Protocol & Cold-Start Alignment (`prism/holon.py`):** decouples a plastic internal predictor from a slow protocol port regularized against a shared *Anchor Codebook*, and provides `align_procrustes()` so newly joined nodes with arbitrarily rotated latent bases align in one SVD step.
4. **Async P2P Mesh & Live Hebbian Migration (`prism/p2p_runtime.py`):** `AsyncPrismMesh` isolates holon weights per `MachineNode`, executes refracted branches concurrently via `asyncio.gather` with straggler timeouts, and transfers serialized holon weights live across nodes.

For full technical details, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Current Status (v0.2 — Oracle-Free & Async P2P)

Verified end-to-end in pure NumPy + `asyncio` (25 holons across 6 physical machines, 3 fractal levels, 4 spectral bands, 12-bit SimHash LSH):

Observed benchmark results from running `examples/run_simulation.py` (with **strictly blind `infer_blind()` routing** at test time):

| Scenario | Complexity | Energy ($E_{root} \to E_{final}$) | Active Nodes | Early-exit | Avg RTT |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Anchored + Hebbian** (12 migrations) | `simple` | `0.0036 -> 0.0036` | `1.00 / 25` | `100.0%` | `0.00 ms` |
| | `medium` | `1.4475 -> 0.9808` | `2.18 / 25` | `8.0%` | `12.25 ms` |
| | `complex` | `4.1168 -> 1.8828` | `3.22 / 25` | `0.0%` | `19.91 ms` |
| **Anchored WITHOUT Hebbian** (0 migrations) | `medium` | `1.4475 -> 0.9808` | `2.18 / 25` | `8.0%` | `109.57 ms` |
| | `complex` | `4.1168 -> 1.8828` | `3.22 / 25` | `0.0%` | `142.49 ms` |
| **UNANCHORED** (Cayley rotational drift) | `simple` | `0.3996 -> 0.8418` | `7.38 / 25` | `0.0%` | `0.36 ms` |
| | `complex` | `8.9139 -> 9.9910` | `11.00 / 25` | `0.0%` | `0.40 ms` |
| **Byzantine peer** (`H1_band0_p0`, Canary probes) | `complex` | `4.1168 -> 2.0240` | `2.96 / 25` | `0.0%` | `5.45 ms` |

- **Byzantine isolation via Canary Probes:** `H1_band0_p0` BGP reputation dropped to `0.050` vs `1.533` for the honest swarm peer.
- **Cold-start Procrustes alignment (24D rotated peer):** protocol alignment error dropped from `13.9453` to `1.034e-29`.
- **Async P2P straggler recovery (`examples/run_async_p2p.py`):** on a complex query hitting a 150 ms straggler node, live weight migration cut wall-clock latency from `51.28 ms` (`timeouts=2`) down to `2.03 ms` (`timeouts=0`).

---

## Installation & Usage

Requirements: **Python >= 3.10** and `numpy` (`pytest` for tests).

```bash
git clone https://github.com/WhiteRails/PRISM.git
cd PRISM

# Install in editable mode (or via uv)
pip install -e ".[dev]"

# Run the blind-inference comparative simulation & Procrustes demo
python3 examples/run_simulation.py

# Run the async P2P straggler + live weight migration demo
python3 examples/run_async_p2p.py

# Run the test suite (8 tests)
pytest -v
```

---

## Repository Layout

```text
PRISM/
├── prism/
│   ├── __init__.py
│   ├── math_utils.py   # L2 normalization, cosine similarity, and SimHash LSH
│   ├── network.py      # SemanticDHT and PhysicalNetwork (WAN RTT + Hebbian migration)
│   ├── holon.py        # SpectralPrism, LocalAdamMLP, Surprise Critic, Procrustes, VICReg
│   ├── engine.py       # FractalJEPANetwork (infer_blind, observe, canary probes)
│   └── p2p_runtime.py  # AsyncPrismMesh & MachineNode (asyncio timeouts + live migration)
├── examples/
│   ├── run_simulation.py
│   └── run_async_p2p.py
├── tests/
│   └── test_prism.py
├── docs/
│   └── ARCHITECTURE.md
├── LICENSE
└── pyproject.toml
```

---

## Roadmap

- [x] **Phase 1 — Conceptual P2P Simulator:** fractal holons, spectral prism, LSH DHT, local VICReg, anchored anti-drift port, Hebbian migration.
- [x] **Phase 2 — Oracle-Free Refraction, Local Replay & Cold-Start Alignment:** dual-head epistemic uncertainty, learned Surprise Critic, per-holon Adam + Experience Replay, Procrustes alignment, and Canary Probes.
- [x] **Phase 3 (In-Process Async) — Concurrent P2P Mesh & Live Weight Migration:** `asyncio` branch parallelism, straggler timeouts, and live serialized holon replication.
- [ ] **Phase 3b — Multi-Host Wire Transport & Real Modalities:** QUIC / gRPC sockets across physical hosts and PyTorch / MLX holons on real text, vision, or time-series embeddings.
- [ ] **Phase 4 — Slow Consensus & Cryptographic Energy Proofs:** Anchor Codebook versioning governance and zero-trust verification against adaptive adversaries.

---

## Contributing

Contributions, theoretical critiques, and experiments are welcome!

1. Fork the repository and create a feature branch (`git checkout -b feat/my-experiment`).
2. Make sure the full test suite passes (`pytest -v`).
3. Open a Pull Request describing the hypothesis or problem addressed and the observed metrics before/after.

---

## License

This project is licensed under the **[Apache License 2.0](LICENSE)**.

**Why Apache 2.0?** Because PRISM is both an AI architecture and an open P2P protocol designed for broad adoption across academic research, community nodes, and commercial deployments, Apache 2.0 pairs permissive reuse with an **explicit patent grant and patent retaliation clause**, protecting the open ecosystem against patent litigation over protocol innovations.
