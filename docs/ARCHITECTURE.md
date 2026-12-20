# PRISM Technical Architecture (v0.4)

## 1. Oracle-Free Blind Inference (`infer_blind`)

At inference time, a real decentralized system **does not have access to ground-truth `s_true`**. Given an input latent state $s_{in} \in \mathbb{R}^d$:

1. **Level 0 (`H0_root`):** computes the macro prediction $s_{curr}$ with dual epistemic heads (`head_a`, `head_b`) and estimates per-band uncertainty via the learned **Surprise Critic** over $[s_{in}, s_{in}^2]$:
   $$\hat{E}_{total} = \sum_{b=1}^{M} u_\psi(s_{in})_b + 0.5\,\|g_A - g_B\|^2 + 1.5\,\|s_{curr} - s_{raw}\|^2$$
2. **Blind early-exit:** if $\hat{E}_{total} \le \tau_{stop}$, returns $s_{curr}$ locally (`0 ms` network RTT).
3. **Selective band refraction:** if $\hat{E}_{total} > \tau_{stop}$, extracts non-negative spectral band amplitudes $|s_{curr}[s_b:e_b]| + 0.1$ and dispatches in parallel only bands whose predicted surprise satisfies $u_\psi(s_{in})_b > \tau_{refract}$.
4. **Zero-search routing (`BilinearIntentRouter` + LSH DHT + Guarded BGP):**
   - Applies INTACT-JEPA's 4-slot bilinear grammar $[z, m, z \odot m, r_{prev}]$ to compute a refined routing query $q_{route}$ without global graph search, trained locally with `stop-grad` toward the winning peer's centroid ($\text{sg}(c_{winner})$).
   - Queries `SimHashLSH` in `SemanticDHT` and ranks candidates by $\cos(q_{route}, c_{child}) \cdot \text{reputation}_{child}$.
   - **Guarded Refraction (`guarded=True`):** evaluates the Direct `top-1` peer as guaranteed reference and checks 1 local same-band backup peer only when `top-1` exhibits high epistemic disagreement (`> 0.08`), borderline reputation (`< 0.90`), or norm overflow.
5. **Level-2 recursion:** if the specialist reports high dual-head disagreement or high predicted surprise on its own critic, it refracts further into its sub-holons.

---

## 2. Solutions to the Hard Problems

### A. Representation Drift & Cold-Start Alignment ("Semantic TCP/IP")
- **Anchored port & behavioral quotient:** decouples a plastic internal predictor (`LocalAdamMLP`, `lr_core = 0.012`) from a slow external port (`W_port`, `lr_port = 0.002`) regularized toward identity and constrained to preserve relative similarities against a shared *Anchor Codebook*:
  $$\mathcal{L}_{anchor} = \| A (s_{out} - s_{raw}) \|^2$$
  Following INTACT-JEPA's conditional action quotient principle, peers do not require identical internal weights—only functionally consistent protocol ports.
- **Two JEPA objectives (distilled from 360-JEPA):**
  - `continuous_l1`: combines outlier-robust **Smooth-L1** (`beta = 0.5`) on the active band with **LayerNorm** directional alignment.
  - `patch_ce`: adds `CenteredPrototypeHead` projecting LayerNorm'd vectors to prototype distributions with running teacher centering (`center_momentum = 0.95`) and asymmetric sharpening (`teacher_temp = 0.04` vs `student_temp = 0.10`).
- **Dual band + visible context loss (`context_weight = 0.5`):** supervises the refracted band (`1.0`) while penalizing distortion of visible non-band coordinates (`0.5`) so specialists never corrupt macro context.
- **Cold-start Procrustes alignment (`align_procrustes`):** if a new peer joins with an arbitrary orthogonal rotation $R \in O(d)$ in its internal latent basis, it solves orthogonal Procrustes via SVD over 32 canonical calibration pairs ($Y^T \hat{X} = U \Sigma V^T \implies W_{port} = U V^T$), aligning in one step without retraining its core weights.

### B. Strictly Local Training, $O(d)$ SIGReg & EMA Teacher Cascade (`observe`)
- **Per-holon Adam + Experience Replay:** each holon encapsulates its own Adam state (`weight_decay = 2e-3`) and local replay buffer (`replay_cap = 128` at levels 0–1, `32` at level 2), converging on nonlinear band dynamics without requesting gradients from any peer.
- **$O(d \cdot K)$ `SIGReg` (distilled from INTACT-JEPA):** projects the holon's active-band sliding buffer onto random unit directions and matches its empirical characteristic function ($\mathbb{E}[\cos(t u^T x)], \mathbb{E}[\sin(t u^T x)]$) to an isotropic standard normal $\mathcal{N}(0, I)$ with exact analytical gradients. Replaces $O(d^2)$ covariance matrices and naturally balances `SimHashLSH` hyperplanes (`vicreg` remains selectable via `regularizer="vicreg"`).
- **Warm-up EMA Teacher cascade:** every holon maintains gradient-free EMA copies of its predictor heads and port (`ema_decay = 0.99`, warmed up via $\min(\text{ema}, \frac{t+1}{t+6})$). Downstream children (`H1`, `H2`) learn from the parent's slow EMA output (`forward_teacher`), reducing moving-target instability across fractal levels.
- **Surprise Critic training:** once a post-hoc observation ($s_{true}$) becomes available, each holon locally trains its Surprise Critic on the actual observed per-band residual energies.

### C. Asynchronous P2P Execution, Signature Verification & Live Migration (`prism/p2p_runtime.py`)
- **`MachineNode` + `AsyncPrismMesh`:** each physical machine hosts isolated holon replicas (no shared tensor references across nodes) and handles concurrent RPCs using `asyncio.gather` with per-stage timeouts against slow stragglers.
- **Deterministic SHA-256 `protocol_signature`:** every network hashes its `anchor_basis`, dimension, band geometry, and `objective` via `compute_protocol_signature()`. `MachineNode.install_from_blob()` rejects mismatched or forged weight blobs before installing remote replicas.
- **Live migration:** once co-activation utility crosses `migrate_threshold`, holon weights are serialized (`export_weights` / `import_weights`) and replicated onto the requesting machine, cutting WAN delays and straggler timeouts down to local execution latency.

### D. Oracle-Free Byzantine Tolerance (`run_canary_probe` + Guarded Refraction)
- Each router maintains a bounded cache of verified past observations (`canary_cache`).
- Periodically, the router sends canary probes to swarm peers on samples exciting their assigned band; if a peer injects noise ($\Delta E < -0.15$), its BGP reputation decays exponentially (`0.65 * rep`) and traffic is routed around it to honest peers.
- Between canary cycles, `Guarded Refraction` immediately catches freshly uncertain or degraded `top-1` peers by verifying a same-band backup peer.
