# PoI field trial with local AI specialists

PRISM peers discover specialists through the existing DHT and verify signed
answers on the requesting machine. Each specialist runs inference on its own
machine. A bootstrap address is an introduction to a peer. After discovery,
operators can use other reachable peers as introductions.

## Bring up a specialist

Use the same PRISM revision on each machine. Install Rust, Python 3, and
`llama-server`, and obtain a local instruction-tuned GGUF model. Record the
source revision, model digest, inference engine version, hardware, and operator
and network labels. Keep model and verification settings fixed within each
experimental condition.

```bash
llama-server -m /path/to/model.gguf --host 127.0.0.1 --port 8080 -c 8192
cargo build --locked --release --manifest-path rust/prism-node/Cargo.toml
```

Use the following on the first machine. Start with `127.0.0.1` for a Mac-only
smoke test. For the field trial, bind a reachable interface and use the address
and TCP port the other operators can actually dial.

```bash
rust/prism-node/target/release/prism-node bootstrap \
  --listen 127.0.0.1:7001 --operator-id mac --network-group mac_network \
  --identity-file /path/to/private/identity.json --max-concurrency 1 \
  --specialist-command "$PWD/scripts/poi_llama_specialist.py"
```

Each independent operator runs the following with their own identity, model
and network label. Share reachable peer endpoints out of band. If the network
uses NAT, arrange a reachable TCP port or use directly routable IPv6. Keep
`llama-server` on loopback. `PRISM_LLAMA_PORT` on the PRISM process selects
a different local inference port.

```bash
./scripts/join_kr5.sh --bootstrap <reachable-peer:port> \
  --listen 0.0.0.0:7002 --advertise <own-reachable-address:port> \
  --operator-id <operator-label> --network-group <network-label> \
  --max-concurrency 1 --specialist-command "$PWD/scripts/poi_llama_specialist.py"
```

The executable receives a graph JSON on stdin and emits
`{"answer":{"path":[...],"total_cost":...},"certificate":{"labels":[...]}}`.
Use only a locally trusted executable. The included adapter prompts the local
model for both objects. With the command configured, errors and invalid proofs
surface in benchmark results and the node has no exact-solver fallback.

## Compare capability at fixed budgets

Run three conditions from the same requesting machine using reachable peers.
Run conditions in separate cohorts or at separate times with fresh benchmark
clients, and confirm via the manifests and logs that each run exercised the
intended cohort. Unavailable or misconfigured cohort members are reportable
failures. For the primary comparison, repeat runs in randomized order with
matched load. Save operator and model manifests independently of the benchmark.

| Condition | Specialists |
|---|---|
| Solo | One baseline model, evaluated on its own machine via loopback |
| Replica | Baseline plus additional machines running copies of the baseline model |
| Diverse | Baseline plus the same additional machines, using distinct models or specialist setups |

First calibrate models and the deadline with separate seeds. Choose the
minimum worthwhile gain, operator share ceiling, request budget and number of
blocks before examining held-out results. Target diverse models based on
calibration evidence of complementary skills. Use the same held-out seed,
deadline, request limit, verifier and query count in all three conditions.
This prototype covers one domain with three difficulty bands. The existing
`poi` arm learns online, so treat these results as a pilot distinct from the
Hive's frozen-history experiment.

```bash
rust/prism-node/target/release/prism-node bench \
  --bootstrap <cohort-peer:port> --policies random,poi --seed 40201 \
  --queries 300 --block-size 15 --deadline-ms 20000 --max-requests 2 \
  --stage-label <solo|replica|diverse> --out-dir <solo|replica|diverse>
```

The numbers above are an example configuration. Include every submitted task
in the denominator. A result counts only if the local verifier accepted it
before the deadline. Verify each run with `prism-node analyze --in-dir DIR`
before comparing the three directories.

```bash
python3 scripts/compare_poi_capacity.py solo replica diverse > capacity.json
```

The comparator reports paired changes in verified on-time success, newly solved
and lost tasks, block-bootstrap confidence intervals, and the largest operator
share of requests. A gain over both controls is the capacity signal. For a
capability claim, inspect the newly solved cases and check that the added
specialists can solve cases where the baseline model also fails under the same
query and generation budget. Record timeout and cold-start outcomes separately.
Preserve raw logs, settings, model digests and environment manifests for an
independent rerun. Cohort labels alone cannot establish operator independence.

For the resilience run, start from a converged cohort, shut down the initial
bootstrap peer, and use a surviving peer as the introduction for a fresh
client. Also remove a non-bootstrap specialist during an active run and record
the exact outage interval, verified on-time success and operator traffic shares.
Compare to a matched no-outage run. The KR5 physical-network criterion
requires seven independent computers across at least three Internet networks.

## Video continuation with V-JEPA 2.1 ViT-B/16

The video specialist advertises `task:video_continuation:rgb32` through
the same DHT. The requesting peer sends a four-frame prefix and three
two-frame continuations as base64-encoded RGB frames. It keeps the correct
index locally. The specialist predicts masked future tokens from the prefix.
It scores the continuations by cosine distance to the predicted tokens,
using the visible-token prediction head to project the observed candidates
into the same space as the masked-token head. This scoring rule is specific
to this pilot.

The client checks the signed response and matches the index against its
held-out label. The returned distances are diagnostic information. The
verification result establishes correctness on the labeled challenge.

Install PyTorch, torchvision, timm and einops in a dedicated Python
environment. Use the official [Meta repository and ViT-B/16 checkpoint](https://github.com/facebookresearch/vjepa2#models).
The checkpoint download is 1.66 GB. Run the worker on each specialist machine.
The worker is resident and binds loopback. The P2P node accepts a separate
`--video-specialist-command` without changing its graph solver configuration.

```bash
python scripts/poi_vjepa_specialist.py serve \
  --source /path/to/vjepa2 --checkpoint /path/to/vjepa2_1_vitb_dist_vitG_384.pt \
  --device mps
```

Use `cpu` or `cuda` in environments that lack MPS. After the worker prints its
ready message, start the peer. For additional operators, use the same specialist
flag with `join_kr5.sh` and a reachable peer address.

```bash
cargo build --locked --manifest-path rust/prism-node/Cargo.toml --bins --examples
rust/prism-node/target/debug/prism-node bootstrap \
  --listen 127.0.0.1:17961 --operator-id mac_vjepa --max-concurrency 1 \
  --video-specialist-command "$PWD/scripts/poi_vjepa_specialist.py"
```

Run the client in a separate process. Calibrate on a different seed before
running the two held-out views. The client discovers the specialist over TCP,
sends one request per case, and measures from contract creation through
local verification. Discovery and model startup happen before the first
measured request. To compare two discovered specialists on the same clips,
repeat the client command with `--operator <label>` for each peer. Each report
lists the discovered provider identities and the selected operator.

```bash
python3 scripts/poi_vjepa_specialist.py fixtures --count 12 --seed 40601 > cases.json
python3 scripts/poi_vjepa_specialist.py fixtures --count 12 --seed 40601 \
  --alternate-appearance > cases-alternate.json
rust/prism-node/target/debug/examples/poi_video_trial \
  --bootstrap 127.0.0.1:17961 --cases cases.json --deadline-ms 5000 > video-results.json
rust/prism-node/target/debug/examples/poi_video_trial \
  --bootstrap 127.0.0.1:17961 --cases cases-alternate.json --deadline-ms 5000 \
  > video-results-alternate.json
```

The smoke clips use a moving square. Continuation candidates preserve its
motion, reverse it, or hold it still. The paired appearance control changes
foreground and background colors while holding motion, candidate order and
label fixed. Compare per-case agreement and verified on-time accuracy. The
single-provider client is for verifying the integration. The field trial
requires extending the cohort comparison to multiple video specialists and
running a larger held-out set of clips.

### Applying the Platonic Representation paper

*Proving and Improving the Platonic Representation Hypothesis with JEPAs*
(arXiv:2610.39302v1, Sections 2–3 and 7) motivates paired views generated
from the same underlying state. Separate nuisance changes such as color,
background or viewpoint from real changes in trajectory and dynamics.
For multi-model calibration, hold entire scenes out, including all their
views. If comparing embeddings between models, estimate any alignment on
calibration scenes, then evaluate it on held-out scenes. Evaluate PoI itself
with verified on-time outcomes and the existing solo, replica and diverse
cohort comparison. The theory's population and observation assumptions
limit what can be inferred from alignment in this finite pilot.

### Paired video capacity comparison

Use the same client and labeled case file for all three runs.
`fixtures --capacity --count 24 --seed 41701` produces a held-out synthetic
set with constant velocity, acceleration and turns. Use a separate seed for
warm-up. In this workload, the distractors are alternative moving trajectories.
Freeze the cases and settings before any of the three runs.

With the Mac as the first specialist in every condition, pass one of these
ordered lists to `poi_video_trial --operator`, keeping `--deadline-ms 5000`:

| Condition | Operator order | Models |
|---|---|---|
| Solo | `mac_vjepa,mac_vjepa` | ViT-B/16; retry the same specialist |
| Replica | `mac_vjepa,monaco_vjepa` | ViT-B/16 at both peers |
| Diverse | `mac_vjepa,monaco_vjepa` | ViT-B/16 on Mac and ViT-L/16 on Monaco |

Each task can spend at most two requests. Reserve an equal share of the
remaining task time for each remaining attempt. After a locally verified
answer, stop. The solo condition restricts specialist selection to the Mac
while keeping discovery and client location fixed. Preserve the attempt logs,
checkpoint hashes, and model placements. To deploy the larger model, pass
`--variant large` and the official V-JEPA 2.1 ViT-L/16 checkpoint to the same
resident worker. The enlarged model changes inference cost per query, so
equal request limits and deadlines control the service budget.

### Motion-specialized video peer

For a second specialist tuned to trajectory continuation, freeze the official
ViT-L/16 image encoder and fit two small readouts on generated training tracks.
The first decodes frame position from the encoder's spatial tokens with
supervision from renderer coordinates. The second predicts the two future
position embeddings from the four observed embeddings. The specialist scores
candidate continuations by distance to those predicted positions. It receives
only frames at inference. The PoI verifier still holds the correct index.

```bash
python scripts/poi_vjepa_specialist.py fit-motion \
  --source /path/to/vjepa2 --checkpoint /path/to/vjepa2_1_vitl_dist_vitG_384.pt \
  --device cuda --count 48 --seed 42100 --out motion-head.pt
python scripts/poi_vjepa_specialist.py fixtures --dynamics --count 12 --seed 42101 > calibration.json
python scripts/poi_vjepa_specialist.py fixtures --dynamics --count 24 --seed 42102 > cases.json
python scripts/poi_vjepa_specialist.py serve \
  --source /path/to/vjepa2 --checkpoint /path/to/vjepa2_1_vitl_dist_vitG_384.pt \
  --variant large --motion-head motion-head.pt --device cuda
```

Keep the solo and replica controls on the original ViT-B/16 inference path.
Use the same ordered requests and deadlines for the diverse arm with the
specialized peer. The training, calibration and evaluation seeds are disjoint
samples from one synthetic workload generator. For a generalization test,
hold out entire motion families or use independently collected footage.
