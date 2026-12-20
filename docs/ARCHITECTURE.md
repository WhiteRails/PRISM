# PRISM Technical Architecture (v0.2)

## 1. Oracle-Free Blind Inference (`infer_blind`)

At inference time, a real decentralized system **does not have access to ground-truth `s_true`**. Given an input latent state $s_{in} \in \mathbb{R}^d$:

1. **Level 0 (`H0_root`):** computes the macro prediction $s_{curr}$ with dual epistemic heads (`head_a`, `head_b`) and estimates per-band uncertainty via the learned **Surprise Critic** over $[s_{in}, s_{in}^2]$:
   $$\hat{E}_{total} = \sum_{b=1}^{M} u_\psi(s_{in})_b + 0.5\,\|g_A - g_B\|^2 + 1.5\,\|s_{curr} - s_{raw}\|^2$$
2. **Blind early-exit:** if $\hat{E}_{total} \le \tau_{stop}$, returns $s_{curr}$ locally (`0 ms` network RTT).
3. **Selective band refraction:** if $\hat{E}_{total} > \tau_{stop}$, dispatches in parallel only the spectral bands whose predicted surprise satisfies $u_\psi(s_{in})_b > \tau_{refract}$.
4. **P2P routing (LSH DHT + Semantic BGP):** queries `SimHashLSH` in `SemanticDHT` and selects the peer maximizing $\cos(b_{vec}, c_{child}) \cdot \text{reputation}_{child}$.
5. **Level-2 recursion:** if the specialist reports high dual-head disagreement or high predicted surprise on its own critic, it refracts further into its sub-holons.

---

## 2. Solutions to the Hard Problems

### A. Representation Drift & Cold-Start Alignment ("Semantic TCP/IP")
- **Anchored port:** decouples a plastic internal predictor (`LocalAdamMLP`, `lr_core = 0.012`) from a slow external port (`W_port`, `lr_port = 0.002`) regularized toward identity and constrained to preserve relative similarities against a shared *Anchor Codebook*:
  $$\mathcal{L}_{anchor} = \| A (s_{out} - s_{raw}) \|^2$$
- **Cold-start Procrustes alignment (`align_procrustes`):** if a new peer joins with an arbitrary orthogonal rotation $R \in O(d)$ in its internal latent basis, it solves orthogonal Procrustes via SVD over 32 canonical calibration pairs ($Y^T \hat{X} = U \Sigma V^T \implies W_{port} = U V^T$), aligning in one step without retraining its core weights.

### B. Strictly Local Training Without Global Backpropagation (`observe`)
- **Per-holon Adam + Experience Replay:** each holon encapsulates its own Adam state and local replay buffer (`replay_cap = 128` at levels 0–1, `32` at level 2), converging on nonlinear band dynamics without requesting gradients from any peer.
- **Masked local VICReg:** penalizes low variance and off-diagonal covariance exclusively on the holon's active band to prevent representation collapse.
- **Surprise Critic training:** once a post-hoc observation ($s_{true}$) becomes available, each holon locally trains its Surprise Critic on the actual observed per-band residual energies.

### C. Asynchronous P2P Execution & Live Hebbian Migration (`prism/p2p_runtime.py`)
- **`MachineNode` + `AsyncPrismMesh`:** each physical machine hosts isolated holon replicas (no shared tensor references across nodes) and handles concurrent RPCs using `asyncio.gather` with per-stage timeouts against slow stragglers.
- **Live migration:** once co-activation utility crosses `migrate_threshold`, holon weights are serialized (`export_weights` / `import_weights`) and replicated onto the requesting machine, cutting WAN delays and straggler timeouts down to local execution latency.

### D. Oracle-Free Byzantine Tolerance (`run_canary_probe`)
- Each router maintains a bounded cache of verified past observations (`canary_cache`).
- Periodically, the router sends canary probes to swarm peers on their assigned band; if a peer injects noise ($\Delta E < -0.15$), its BGP reputation decays exponentially (`0.65 * rep`) and traffic is routed around it to honest peers.
