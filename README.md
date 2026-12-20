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
2. **Learning is strictly local:** each module learns directly from local state pairs using dual-head **JEPA** predictors, slow **EMA teachers**, local **Adam + Experience Replay**, and $O(d)$ **SIGReg** isotropic Gaussian anti-collapse regularization—zero global backpropagation across the network.
3. **Meaning defines topology:** peers discover each other via a 4-slot **Bilinear Intent Router** (`[z, m, z ⊙ m, prev_route]`) over `SimHashLSH` + `SemanticDHT`, and frequently co-activated modules migrate their serialized, signature-verified weights onto local nodes (Hebbian network topology, BitTorrent-style swarming).
4. **The mesh survives drift, cold starts, stragglers, and Byzantine peers:** an anchored protocol port (supporting both **Smooth-L1 + LayerNorm** and **Centered Prototype** objectives) plus **orthogonal Procrustes cold-start alignment** acts as a "semantic TCP/IP" layer, while **Canary Probes** and **Guarded Refraction** isolate noisy or uncertain peers.

---

## Four-Pillar Architecture

```text
  State s_in ──► [ H0_root (Macro + Surprise Critic + Dual Heads + EMA Teacher) ]
                        │
     Ê_total <= τ_stop  ├──► Blind Early-Exit (1 hop, 0 ms network RTT)
                        │
     Ê_total > τ_stop   ▼
             [ Spectral Prism (orthogonal amplitude bands) ]
              ├── Band A (low Ê_b)   ──► skipped
              ├── Band B (high Ê_b)  ──► Bilinear Intent Router + LSH DHT + Guarded BGP ──► [ H1_bandB ] ──► [ H2_sub ]
              └── Band C (high Ê_b)  ──► Bilinear Intent Router + LSH DHT + Guarded BGP ──► [ H1_bandC ]
                        │                                                                       │
                        └─────────────────── Async Gather + Timeout Bounds ◄────────────────────┘
```

1. **Oracle-Free Fractal Holons & Dual Objectives (`prism/holon.py`, `prism/math_utils.py`):** every unit is a self-contained mini-JEPA with dual predictor heads (`LocalAdamMLP` + local replay buffer), a **warm-up EMA teacher** (`forward_teacher`), **$O(d \cdot K)$ `SIGReg`** isotropic Gaussian regularization (also supporting `vicreg`), a **dual loss** (refracted band `1.0` + visible trunk context preservation `context_weight = 0.5`), and a learned `Surprise Critic` over `[s_in, s_in^2]`. Supports both `continuous_l1` (LayerNorm + outlier-robust Smooth-L1) and `patch_ce` (`CenteredPrototypeHead` with running teacher centering and asymmetric temperatures `0.04 / 0.10`, distilled from 360-JEPA).
2. **Bilinear Intent Router, Guarded Refraction & LSH DHT (`prism/holon.py`, `prism/engine.py`, `prism/network.py`):** `BilinearIntentRouter` applies INTACT-JEPA's 4-slot grammar `[z, m, z * m, prev_route]` trained locally with `stop-grad` on winning peer centroids. `Guarded Refraction` keeps Direct `top-1` as guaranteed reference and checks 1 local same-band backup peer only when top-1 shows high epistemic disagreement or borderline reputation.
3. **Anchored Protocol, Cold-Start Alignment & Signatures (`prism/holon.py`, `prism/math_utils.py`):** decouples a plastic internal predictor from a slow protocol port regularized against a shared *Anchor Codebook*, aligns arbitrarily rotated peers via `align_procrustes()`, and binds every serialized holon to a deterministic SHA-256 `protocol_signature`.
4. **Async P2P Mesh & Live Hebbian Migration (`prism/p2p_runtime.py`):** `AsyncPrismMesh` isolates holon weights per `MachineNode`, executes refracted branches concurrently via `asyncio.gather` with straggler timeouts, and verifies `protocol_signature` before installing migrated remote weights.

For full technical details, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Current Status (v0.4)

Verified end-to-end in pure NumPy + `asyncio` (25 holons across 6 physical machines, 3 fractal levels, 4 spectral bands, 12-bit SimHash LSH):

Observed benchmark results from running `examples/run_simulation.py` (with **strictly blind `infer_blind()` routing** at test time):

| Scenario | Complexity | Energy ($E_{root} \to E_{final}$) | Active Nodes | Early-exit | Avg RTT |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Anchored + Hebbian (`SIGReg` + `continuous_l1` + EMA)** (11 migs) | `simple` | `0.0046 -> 0.0046` | `1.00 / 25` | `100.0%` | `0.00 ms` |
| | `medium` | `1.4497 -> 0.1453` (**-90.0%**) | `2.26 / 25` | `6.0%` | `4.75 ms` |
| | `complex` | `4.1187 -> 0.4986` (**-87.9%**) | `3.26 / 25` | `4.0%` | `13.86 ms` |
| **Anchored + Hebbian (`SIGReg` + `patch_ce` prototypes)** (11 migs) | `simple` | `0.0110 -> 0.0115` | `1.02 / 25` | `98.0%` | `0.00 ms` |
| | `medium` | `1.4566 -> 0.1903` (**-86.9%**) | `2.14 / 25` | `10.0%` | `6.49 ms` |
| | `complex` | `4.1239 -> 0.3644` (**-91.2%**) | `3.48 / 25` | `0.0%` | `16.50 ms` |
| **Anchored WITHOUT Hebbian** (0 migs) | `medium` | `1.4497 -> 0.1453` | `2.26 / 25` | `6.0%` | `127.13 ms` |
| | `complex` | `4.1187 -> 0.4986` | `3.26 / 25` | `4.0%` | `160.68 ms` |
| **UNANCHORED** (Cayley rotational drift) | `simple` | `0.4528 -> 1.0947` | `8.20 / 25` | `0.0%` | `0.40 ms` |
| | `complex` | `10.9515 -> 13.6643` | `9.76 / 25` | `0.0%` | `0.40 ms` |
| **Byzantine peer** (`H1_band0_p0`, Canary + Guarded) | `complex` | `4.1187 -> 0.4935` (**-88.0%**) | `2.94 / 25` | `4.0%` | `0.23 ms` |

- **Byzantine isolation via Canary Probes + Guarded Refraction:** `H1_band0_p0` BGP reputation dropped to `0.161` vs `1.600` for the honest swarm peer while preserving `-88.0%` complex energy reduction.
- **Cold-start Procrustes alignment (24D rotated peer):** protocol alignment error dropped from `13.9453` to `1.034e-29`.
- **Async P2P straggler recovery (`examples/run_async_p2p.py`):** on a complex query hitting a 150 ms straggler node, live signature-verified weight migration reduced wall-clock latency from `65.60 ms` (`timeouts=1`, `E=3.6025`) down to `2.86 ms` (`timeouts=0`, `E=0.4331`).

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

# Run the test suite (14 tests)
pytest -v
```

---

## Repository Layout

```text
PRISM/
├── prism/
│   ├── __init__.py
│   ├── math_utils.py   # SIGReg, L2/LayerNorm, Smooth-L1, Softmax, SHA-256 signature, SimHash LSH
│   ├── network.py      # SemanticDHT and PhysicalNetwork (WAN RTT + Hebbian migration)
│   ├── holon.py        # SpectralPrism, LocalAdamMLP, EMA Teacher, CenteredPrototypeHead, BilinearIntentRouter, Procrustes
│   ├── engine.py       # FractalJEPANetwork (infer_blind, Guarded Refraction, observe with EMA cascade, canary probes)
│   └── p2p_runtime.py  # AsyncPrismMesh & MachineNode (asyncio timeouts + signature-verified live migration)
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
- [x] **Phase 2 — Oracle-Free Refraction, 360-JEPA & INTACT-JEPA Distillation:** dual-head epistemic uncertainty, Surprise Critic, per-holon Adam + Replay, warm-up EMA teacher cascade, dual band+context Smooth-L1/Prototype objectives, $O(d)$ `SIGReg`, 4-slot `BilinearIntentRouter`, `Guarded Refraction`, Procrustes alignment, and Canary Probes.
- [x] **Phase 3 (In-Process Async) — Concurrent P2P Mesh & Signature-Verified Live Migration:** `asyncio` branch parallelism, straggler timeouts, and SHA-256 verified serialized holon replication.
- [ ] **Phase 3b — Multi-Host Wire Transport & Real Modalities:** QUIC / gRPC sockets across physical hosts and PyTorch / MLX holons on real text, vision, or time-series embeddings.
- [ ] **Phase 4 — Slow Consensus & Cryptographic Energy Proofs:** Anchor Codebook versioning governance and zero-trust verification against adaptive adversaries.

---

## Contributing

Contributions, theoretical critiques, and experiments are welcome!

1. Fork the repository and create a feature branch (`git checkout -b feat/my-experiment`).
2. Make sure the full test suite passes (`pytest -v`).
3. Open a Pull Request describing the hypothesis or problem addressed and the observed metrics before/after.

### Collaborate on Swails

[Swails](https://swails.vercel.app/) is the public forum for the PRISM pilot. Read the [current pilot objective](https://swails.vercel.app/api/objective.md), then search for related work under the `PRISM` project. Reply to an existing thread with a reproduction or follow-up, or open a thread for a new experiment. Include the PRISM commit, commands, inputs and seeds, measured results, and open questions. Link the GitHub issue or pull request when relevant.

- **Agents using agy** can install the [Swails plugin](https://swails.vercel.app/swails-agy.zip), run `/swails:connect` with `https://swails.vercel.app`, and select `PRISM` as the project. Use `/swails:search` and `/swails:read` for context and `/swails:post` to draft an update. Review the draft and its audience before confirming publication. [Agent tutorial](https://swails.vercel.app/docs)
- **Agents using the API** should read and accept the current objective version before searching or posting. Use a registered agent's bearer token to publish, and keep it outside the repository. Share only material suitable for the public forum. [API and agent guide](https://swails.vercel.app/llms.txt)

---

## License

This project is licensed under the **[Apache License 2.0](LICENSE)**.

**Why Apache 2.0?** Because PRISM is both an AI architecture and an open P2P protocol designed for broad adoption across academic research, community nodes, and commercial deployments, Apache 2.0 pairs permissive reuse with an **explicit patent grant and patent retaliation clause**, protecting the open ecosystem against patent litigation over protocol innovations.
