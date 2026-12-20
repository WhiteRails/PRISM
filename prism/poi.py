"""Proof of Intelligence (PoI) protocol subsystem for PRISM (WhiteRails/PRISM#1).

Implements the core primitives proposed in PoI v0.1:
  - VerificationContract & SignedResponse with SHA-384 content digests (Section 2.1)
  - Pre-verification gating (signature, sizes, expiry, replay protection) before running V(x, y, p)
  - ShortestPathVerifier certifying optimality via d(v) - d(u) <= w(u, v) (Section 2.2)
  - LatentEnergyVerifier bridging PoI contracts to PRISM holons
  - PoISpecialistSelector with 100-attempt sliding windows per (domain, difficulty),
    S = (successes + 1) / (attempts + 2) - 0.10 * L - 0.05 * C, and Sybil-capped 10% exploration (Section 3.1)
  - SecurityPolicy downgrade rejection, dual-signed monotonic key rotation, and false-acceptance bound (Section 4)
  - Recipient-bound DelegationBudget preventing double-spend across recursive branches (Section 6.1)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
import time
from typing import Callable, Deque, Dict, List, Optional, Set, Tuple
import uuid
import numpy as np

try:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey,
        Ed25519PublicKey,
    )
    from cryptography.hazmat.primitives import serialization
    from cryptography.exceptions import InvalidSignature

    _HAS_ED25519 = True
except Exception:  # pragma: no cover
    _HAS_ED25519 = False


def sha384_digest(obj: object) -> str:
    """Compute canonical SHA-384 hex digest (Section 4.1 content digest)."""
    if isinstance(obj, bytes):
        raw = obj
    elif isinstance(obj, str):
        raw = obj.encode("utf-8")
    else:
        raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha384(raw).hexdigest()


def false_acceptance_bound(q_certificates: int, verifier_eps: float) -> float:
    """Section 4.2 conditional union bound: Pr[false acceptance] <= min(1, q * eps)."""
    if q_certificates < 0 or verifier_eps < 0.0:
        raise ValueError("q_certificates and verifier_eps must be non-negative")
    return min(1.0, float(q_certificates) * float(verifier_eps))


# ---------------------------------------------------------------------------
# Section 4: Security profile, identities, and dual-signed key rotation
# ---------------------------------------------------------------------------


ALLOWED_PROFILES = {
    "TLS1.3-X25519MLKEM768+AES256GCM+ML-DSA-65+SHA384",
    "TLS1.3-X25519+AES256GCM+Ed25519+SHA384",
}

PROHIBITED_PROFILES = {
    "NONE",
    "TLS1.2-RSA1024",
    "SHA1",
    "MD5",
}


class SecurityPolicy:
    """Enforces minimum channel/object security profile and rejects downgrades (Section 4.1)."""

    def __init__(self, allowed_profiles: Optional[Set[str]] = None):
        self.allowed_profiles = set(allowed_profiles or ALLOWED_PROFILES)

    def negotiate(self, offered_profile: str) -> str:
        if offered_profile in PROHIBITED_PROFILES or offered_profile not in self.allowed_profiles:
            raise ValueError(f"Rejected downgraded or prohibited security profile: {offered_profile}")
        return offered_profile


@dataclass
class KeyRotationRecord:
    """Ordinary key rotation signed by both old and new keys over a monotonic counter (Section 4.1)."""

    old_key_id: str
    new_key_id: str
    new_public_bytes: bytes
    counter: int
    sig_by_old: bytes
    sig_by_new: bytes


class KeyIdentity:
    """Pseudonymous cryptographic identity backed by Ed25519 (pluggable for ML-DSA-65)."""

    def __init__(self, key_id: Optional[str] = None, profile: str = "TLS1.3-X25519+AES256GCM+Ed25519+SHA384"):
        if not _HAS_ED25519:  # pragma: no cover
            raise RuntimeError("cryptography package with Ed25519 is required")
        self._priv = Ed25519PrivateKey.generate()
        self.pub = self._priv.public_key()
        self.pub_bytes = self.pub.public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        self.key_id = key_id or sha384_digest(self.pub_bytes)[:24]
        self.profile = profile
        self.rotation_counter = 0

    def sign(self, message: bytes) -> bytes:
        return self._priv.sign(message)

    @staticmethod
    def verify_with_public(pub_bytes: bytes, message: bytes, signature: bytes) -> bool:
        try:
            pub = Ed25519PublicKey.from_public_bytes(pub_bytes)
            pub.verify(signature, message)
            return True
        except (InvalidSignature, ValueError):
            return False

    def create_rotation(self, new_identity: "KeyIdentity") -> KeyRotationRecord:
        next_counter = self.rotation_counter + 1
        payload = self._rotation_payload(self.key_id, new_identity.key_id, new_identity.pub_bytes, next_counter)
        rec = KeyRotationRecord(
            old_key_id=self.key_id,
            new_key_id=new_identity.key_id,
            new_public_bytes=new_identity.pub_bytes,
            counter=next_counter,
            sig_by_old=self.sign(payload),
            sig_by_new=new_identity.sign(payload),
        )
        self.rotation_counter = next_counter
        new_identity.rotation_counter = next_counter
        return rec

    @staticmethod
    def _rotation_payload(old_id: str, new_id: str, new_pub: bytes, counter: int) -> bytes:
        return sha384_digest(
            {
                "kind": "poi-key-rotation",
                "old_key_id": old_id,
                "new_key_id": new_id,
                "new_pub_hex": new_pub.hex(),
                "counter": counter,
            }
        ).encode("utf-8")

    @classmethod
    def verify_rotation(
        cls,
        record: KeyRotationRecord,
        old_public_bytes: bytes,
        last_seen_counter: int,
    ) -> bool:
        if record.counter <= last_seen_counter:
            return False
        payload = cls._rotation_payload(
            record.old_key_id, record.new_key_id, record.new_public_bytes, record.counter
        )
        return cls.verify_with_public(old_public_bytes, payload, record.sig_by_old) and cls.verify_with_public(
            record.new_public_bytes, payload, record.sig_by_new
        )


# ---------------------------------------------------------------------------
# Section 2: Verification contracts, signed responses, and local verifiers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerificationContract:
    """Pre-discovery verification contract pinning task statement, verifier, limits, and expiry."""

    task_id: str
    domain: str
    difficulty: str
    problem_statement: dict
    verifier_id: str
    permitted_dependencies: Tuple[str, ...]
    max_bytes: int
    max_cost: float
    deadline_ms: float
    expires_at: float
    security_profile: str = "TLS1.3-X25519+AES256GCM+Ed25519+SHA384"

    @classmethod
    def create(
        cls,
        domain: str,
        difficulty: str,
        problem_statement: dict,
        verifier_id: str,
        permitted_dependencies: Tuple[str, ...] = (),
        max_bytes: int = 65536,
        max_cost: float = 1.0,
        deadline_ms: float = 500.0,
        ttl_s: float = 30.0,
        security_profile: str = "TLS1.3-X25519+AES256GCM+Ed25519+SHA384",
        now: Optional[float] = None,
    ) -> "VerificationContract":
        t0 = time.time() if now is None else now
        return cls(
            task_id=str(uuid.uuid4()),
            domain=domain,
            difficulty=difficulty,
            problem_statement=problem_statement,
            verifier_id=verifier_id,
            permitted_dependencies=tuple(permitted_dependencies),
            max_bytes=max_bytes,
            max_cost=max_cost,
            deadline_ms=deadline_ms,
            expires_at=t0 + ttl_s,
            security_profile=security_profile,
        )

    @property
    def digest(self) -> str:
        return sha384_digest(
            {
                "task_id": self.task_id,
                "domain": self.domain,
                "difficulty": self.difficulty,
                "problem_statement": self.problem_statement,
                "verifier_id": self.verifier_id,
                "permitted_dependencies": list(self.permitted_dependencies),
                "max_bytes": self.max_bytes,
                "max_cost": self.max_cost,
                "deadline_ms": self.deadline_ms,
                "expires_at": round(self.expires_at, 6),
                "security_profile": self.security_profile,
            }
        )


@dataclass
class SignedResponse:
    """Specialist response binding task_id, contract_digest, answer_digest, and cert_digest."""

    task_id: str
    contract_digest: str
    key_id: str
    answer: object
    certificate: object
    answer_digest: str
    cert_digest: str
    signature: bytes
    latency_ms: float = 0.0
    cost: float = 0.0
    declared_dependencies: Tuple[str, ...] = ()

    @staticmethod
    def signing_payload(task_id: str, contract_digest: str, answer_digest: str, cert_digest: str) -> bytes:
        return sha384_digest(
            {
                "task_id": task_id,
                "contract_digest": contract_digest,
                "answer_digest": answer_digest,
                "cert_digest": cert_digest,
            }
        ).encode("utf-8")

    @classmethod
    def create_signed(
        cls,
        identity: KeyIdentity,
        contract: VerificationContract,
        answer: object,
        certificate: object,
        latency_ms: float = 0.0,
        cost: float = 0.0,
        declared_dependencies: Tuple[str, ...] = (),
    ) -> "SignedResponse":
        ans_d = sha384_digest(answer)
        cert_d = sha384_digest(certificate)
        payload = cls.signing_payload(contract.task_id, contract.digest, ans_d, cert_d)
        sig = identity.sign(payload)
        return cls(
            task_id=contract.task_id,
            contract_digest=contract.digest,
            key_id=identity.key_id,
            answer=answer,
            certificate=certificate,
            answer_digest=ans_d,
            cert_digest=cert_d,
            signature=sig,
            latency_ms=latency_ms,
            cost=cost,
            declared_dependencies=tuple(declared_dependencies),
        )

    def serialized_size_bytes(self) -> int:
        body = json.dumps(
            {"answer": self.answer, "certificate": self.certificate},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return len(body) + len(self.signature)


@dataclass
class VerificationVerdict:
    accepted: bool
    status: str  # "accepted" | "rejected_signature" | "rejected_contract" | "rejected_replay" | "rejected_verifier" | "pending_verification"
    reason: str = ""
    verifier_ran: bool = False


class ShortestPathVerifier:
    """
    Section 2.2 local optimality verifier for graphs with positive integer weights.
    Certifies shortest distance without solving the graph:
      1. Path starts at source, ends at target, uses valid edges, sums to claimed distance.
      2. Certificate label d satisfies d(source) == 0, d(target) == claimed_distance,
         and d(v) - d(u) <= w(u, v) for every directed edge (u, v, w).
    """

    verifier_id = "shortest-path-opt-v1"

    @staticmethod
    def verify(problem: dict, answer: object, certificate: object) -> bool:
        if not isinstance(answer, dict) or not isinstance(certificate, dict):
            return False
        source = problem.get("source")
        target = problem.get("target")
        edges = problem.get("edges", [])
        path = answer.get("path")
        claimed_dist = answer.get("distance")
        labels = certificate.get("labels")

        if not isinstance(path, list) or len(path) < 1 or not isinstance(labels, dict):
            return False
        if path[0] != source or path[-1] != target:
            return False

        # Build edge lookup and verify positive integer weights
        edge_map: Dict[Tuple[str, str], int] = {}
        for u, v, w in edges:
            if not isinstance(w, int) or w <= 0:
                return False
            if (u, v) not in edge_map or w < edge_map[(u, v)]:
                edge_map[(u, v)] = w

        # 1) Verify path cost equals claimed distance
        path_cost = 0
        for u, v in zip(path[:-1], path[1:]):
            if (u, v) not in edge_map:
                return False
            path_cost += edge_map[(u, v)]
        if path_cost != claimed_dist:
            return False

        # 2) Dual optimality certificate: d(source)=0, d(target)=path_cost, d(v)-d(u) <= w(u,v)
        if labels.get(source) != 0 or labels.get(target) != claimed_dist:
            return False
        for u, v, w in edges:
            if u not in labels or v not in labels:
                return False
            if labels[v] - labels[u] > w:
                return False
        return True


class LatentEnergyVerifier:
    """Local verifier bridging PoI contracts to PRISM latent prediction certificates."""

    verifier_id = "prism-energy-v1"

    @staticmethod
    def verify(problem: dict, answer: object, certificate: object) -> bool:
        if not isinstance(answer, dict) or not isinstance(certificate, dict):
            return False
        pred = np.asarray(answer.get("s_pred", []), dtype=np.float64)
        max_norm = float(problem.get("max_norm", 8.0))
        max_disagree = float(problem.get("max_disagreement", 0.15))
        disagree = float(certificate.get("epistemic_disagreement", 999.0))
        expected_sig = problem.get("protocol_signature")
        if expected_sig and certificate.get("protocol_signature") != expected_sig:
            return False
        if pred.size == 0 or not np.all(np.isfinite(pred)):
            return False
        if float(np.linalg.norm(pred)) > max_norm:
            return False
        if disagree > max_disagree:
            return False
        if "s_true" in problem:
            s_true = np.asarray(problem["s_true"], dtype=np.float64)
            max_energy = float(problem.get("max_energy", 0.5))
            if float(np.sum((s_true - pred) ** 2)) > max_energy:
                return False
        return True


class PoIClientVerifier:
    """
    Executes Section 2.1 acceptance equation:
        Accept(x, y, p) = ValidSignature ∧ ValidContract ∧ (V(x, y, p) = 1)
    Enforcing signature, size, dependency, expiry, and replay checks BEFORE invoking V.
    """

    def __init__(self, policy: Optional[SecurityPolicy] = None):
        self.policy = policy or SecurityPolicy()
        self.verifiers: Dict[str, Callable[[dict, object, object], bool]] = {
            ShortestPathVerifier.verifier_id: ShortestPathVerifier.verify,
            LatentEnergyVerifier.verifier_id: LatentEnergyVerifier.verify,
        }
        self.seen_task_ids: Set[str] = set()

    def register_verifier(self, verifier_id: str, fn: Callable[[dict, object, object], bool]) -> None:
        self.verifiers[verifier_id] = fn

    def evaluate(
        self,
        contract: VerificationContract,
        response: SignedResponse,
        specialist_public_bytes: bytes,
        now: Optional[float] = None,
        verifier_budget_exhausted: bool = False,
    ) -> VerificationVerdict:
        t_now = time.time() if now is None else now

        # Replay check before opening payload
        if contract.task_id in self.seen_task_ids:
            return VerificationVerdict(False, "rejected_replay", "Replayed task_id")

        # Security profile negotiation (no downgrades)
        try:
            self.policy.negotiate(contract.security_profile)
        except ValueError as exc:
            return VerificationVerdict(False, "rejected_contract", str(exc))

        # Contract binding, expiry, size, cost, and dependency checks before invoking V
        if response.task_id != contract.task_id or response.contract_digest != contract.digest:
            return VerificationVerdict(False, "rejected_contract", "Contract or task_id mismatch")
        if t_now > contract.expires_at or response.latency_ms > contract.deadline_ms:
            return VerificationVerdict(False, "rejected_contract", "Contract expired or missed deadline")
        if response.cost > contract.max_cost:
            return VerificationVerdict(False, "rejected_contract", "Cost exceeds contract limit")
        if response.serialized_size_bytes() > contract.max_bytes:
            return VerificationVerdict(False, "rejected_contract", "Payload exceeds max_bytes")
        allowed_deps = set(contract.permitted_dependencies)
        if any(dep not in allowed_deps for dep in response.declared_dependencies):
            return VerificationVerdict(False, "rejected_contract", "Unapproved dependency")

        # Verify digests and cryptographic signature BEFORE executing verifier V
        if sha384_digest(response.answer) != response.answer_digest or sha384_digest(response.certificate) != response.cert_digest:
            return VerificationVerdict(False, "rejected_signature", "Content digest mismatch")
        payload = SignedResponse.signing_payload(
            response.task_id, response.contract_digest, response.answer_digest, response.cert_digest
        )
        if not KeyIdentity.verify_with_public(specialist_public_bytes, payload, response.signature):
            return VerificationVerdict(False, "rejected_signature", "Invalid cryptographic signature")

        if verifier_budget_exhausted:
            return VerificationVerdict(False, "pending_verification", "Local verifier budget exhausted")

        verifier_fn = self.verifiers.get(contract.verifier_id)
        if verifier_fn is None:
            return VerificationVerdict(False, "rejected_contract", f"Unknown verifier {contract.verifier_id}")

        ok = bool(verifier_fn(contract.problem_statement, response.answer, response.certificate))
        if ok:
            self.seen_task_ids.add(contract.task_id)
            return VerificationVerdict(True, "accepted", "Verified", verifier_ran=True)
        return VerificationVerdict(False, "rejected_verifier", "Verifier returned 0", verifier_ran=True)


# ---------------------------------------------------------------------------
# Section 3: Local reputation, Laplace score S, and Sybil-capped 10% exploration
# ---------------------------------------------------------------------------


@dataclass
class AttemptRecord:
    success: bool
    norm_latency: float
    norm_cost: float


class PoISpecialistSelector:
    """
    Section 3.1 specialist selector:
      - Groups history by (domain, difficulty)
      - Keeps last 100 attempts per key
      - Scores each key with S = (successes + 1) / (attempts + 2) - 0.10 * L - 0.05 * C
      - Reserves 10% of assignments for exploring limited-history keys,
        with an aggregate cap independent of the number of Sybil keys.
      - Optional hierarchical domain fallback prior (`use_domain_fallback=True`):
        when a fine `(domain, difficulty)` bucket is empty or sparse, shrinks toward
        the key's domain-level history with bounded pseudo-count `prior_strength`,
        preserving Section 3.1 behavior for newcomers (`n_dom == 0`) and high-count buckets.
    """

    def __init__(
        self,
        window_size: int = 100,
        explore_rate: float = 0.10,
        limited_history_threshold: int = 5,
        use_domain_fallback: bool = False,
        prior_strength: float = 6.0,
        seed: int = 42,
    ):
        self.window_size = window_size
        self.explore_rate = explore_rate
        self.limited_history_threshold = limited_history_threshold
        self.use_domain_fallback = use_domain_fallback
        self.prior_strength = prior_strength
        self.rng = np.random.default_rng(seed)

        # (domain, difficulty) -> key_id -> deque[AttemptRecord]
        self.history: Dict[Tuple[str, str], Dict[str, Deque[AttemptRecord]]] = {}
        # Coarse domain-level history for optional hierarchical fallback
        self.domain_history: Dict[str, Dict[str, Deque[AttemptRecord]]] = {}
        self.total_assignments: Dict[Tuple[str, str], int] = {}
        self.explore_assignments: Dict[Tuple[str, str], int] = {}

    def record_outcome(
        self,
        domain: str,
        difficulty: str,
        key_id: str,
        success: bool,
        latency_ms: float,
        deadline_ms: float,
        cost: float,
        max_cost: float,
    ) -> None:
        norm_l = float(np.clip(latency_ms / max(deadline_ms, 1e-6), 0.0, 1.0))
        norm_c = float(np.clip(cost / max(max_cost, 1e-6), 0.0, 1.0))
        rec = AttemptRecord(success=bool(success), norm_latency=norm_l, norm_cost=norm_c)

        group = (domain, difficulty)
        bucket = self.history.setdefault(group, {})
        dq = bucket.setdefault(key_id, deque(maxlen=self.window_size))
        dq.append(rec)

        dom_bucket = self.domain_history.setdefault(domain, {})
        dom_dq = dom_bucket.setdefault(key_id, deque(maxlen=self.window_size))
        dom_dq.append(rec)

    def score(self, domain: str, difficulty: str, key_id: str) -> float:
        """
        Section 3.1 heuristic: S = (successes + 1) / (attempts + 2) - 0.10*L - 0.05*C.
        With `use_domain_fallback=True`, blends fine-bucket counts with a bounded
        domain-level empirical-Bayes prior when domain history exists.
        """
        dq = self.history.get((domain, difficulty), {}).get(key_id)
        n_fine = len(dq) if dq else 0
        s_fine = sum(1 for r in dq if r.success) if dq else 0
        sum_l_fine = sum(r.norm_latency for r in dq) if dq else 0.0
        sum_c_fine = sum(r.norm_cost for r in dq) if dq else 0.0

        if not self.use_domain_fallback:
            if n_fine == 0:
                return 0.5
            mean_l = sum_l_fine / n_fine
            mean_c = sum_c_fine / n_fine
            return (s_fine + 1.0) / (n_fine + 2.0) - 0.10 * mean_l - 0.05 * mean_c

        dom_dq = self.domain_history.get(domain, {}).get(key_id)
        n_dom = len(dom_dq) if dom_dq else 0
        if n_dom == 0:
            if n_fine == 0:
                return 0.5
            return (s_fine + 1.0) / (n_fine + 2.0) - 0.10 * (sum_l_fine / n_fine) - 0.05 * (sum_c_fine / n_fine)

        s_dom = sum(1 for r in dom_dq if r.success)
        p_dom = (s_dom + 1.0) / (n_dom + 2.0)
        mean_l_dom = sum(r.norm_latency for r in dom_dq) / n_dom
        mean_c_dom = sum(r.norm_cost for r in dom_dq) / n_dom

        m_prior = min(self.prior_strength, float(n_dom))
        eff_n = n_fine + m_prior
        eff_s = s_fine + m_prior * p_dom
        mean_l = (sum_l_fine + m_prior * mean_l_dom) / eff_n
        mean_c = (sum_c_fine + m_prior * mean_c_dom) / eff_n
        return (eff_s + 1.0) / (eff_n + 2.0) - 0.10 * mean_l - 0.05 * mean_c

    def select(
        self,
        domain: str,
        difficulty: str,
        candidate_keys: List[str],
        count: int = 1,
    ) -> Tuple[List[str], bool]:
        """
        Choose up to `count` specialist keys. Returns (selected_keys, was_exploration).
        Aggregate exploration is strictly capped at `explore_rate` regardless of how many
        Sybil keys enter `candidate_keys`.
        """
        if not candidate_keys:
            return [], False
        group = (domain, "*" if self.use_domain_fallback else difficulty)
        total = self.total_assignments.get(group, 0) + 1
        explored = self.explore_assignments.get(group, 0)
        self.total_assignments[group] = total

        bucket = self.history.get((domain, difficulty), {})
        dom_bucket = self.domain_history.get(domain, {})
        if self.use_domain_fallback:
            limited = [
                k
                for k in candidate_keys
                if len(bucket.get(k, ())) < self.limited_history_threshold
                and len(dom_bucket.get(k, ())) < self.limited_history_threshold
            ]
        else:
            limited = [k for k in candidate_keys if len(bucket.get(k, ())) < self.limited_history_threshold]

        # Enforce aggregate cap <= explore_rate independent of len(limited) (Sybil defense)
        can_explore = bool(limited) and (explored / total) < self.explore_rate
        if can_explore and self.rng.random() < self.explore_rate:
            self.explore_assignments[group] = explored + 1
            chosen_idx = int(self.rng.integers(0, len(limited)))
            first = limited[chosen_idx]
            rest = [k for k in candidate_keys if k != first]
            rest.sort(key=lambda k: self.score(domain, difficulty, k), reverse=True)
            return ([first] + rest)[:count], True

        ranked = sorted(
            candidate_keys,
            key=lambda k: (self.score(domain, difficulty, k), float(self.rng.random()) * 1e-9),
            reverse=True,
        )
        return ranked[:count], False


# ---------------------------------------------------------------------------
# Section 6.1: Recursive delegation limits & recipient-bound allowances
# ---------------------------------------------------------------------------


@dataclass
class RecipientAllowance:
    """Individual recipient-bound permission preventing double-spending across parallel branches."""

    allowance_id: str
    recipient_key_id: str
    max_tasks: int
    max_bytes: int
    max_cost: float
    remaining_depth: int
    used_tasks: int = 0
    used_bytes: int = 0
    used_cost: float = 0.0
    revoked: bool = False

    def consume(self, recipient_key_id: str, tasks: int = 1, n_bytes: int = 0, cost: float = 0.0) -> bool:
        if self.revoked or recipient_key_id != self.recipient_key_id:
            return False
        if self.remaining_depth < 0:
            return False
        if (
            self.used_tasks + tasks > self.max_tasks
            or self.used_bytes + n_bytes > self.max_bytes
            or self.used_cost + cost > self.max_cost + 1e-12
        ):
            return False
        self.used_tasks += tasks
        self.used_bytes += n_bytes
        self.used_cost += cost
        return True


class DelegationBudget:
    """
    Client-local budget controller (Section 6.1):
    Bounds cumulative work E[T] = 1/(1-R) by enforcing task, byte, cost, and depth limits,
    issuing disjoint recipient-bound allowances, and halting authorizations on disconnect.
    """

    def __init__(self, max_tasks: int, max_bytes: int, max_cost: float, max_depth: int):
        self.max_tasks = max_tasks
        self.max_bytes = max_bytes
        self.max_cost = max_cost
        self.max_depth = max_depth
        self.allocated_tasks = 0
        self.allocated_bytes = 0
        self.allocated_cost = 0.0
        self.connected = True
        self.allowances: Dict[str, RecipientAllowance] = {}

    def disconnect(self) -> None:
        self.connected = False
        for a in self.allowances.values():
            a.revoked = True

    def issue_allowance(
        self,
        recipient_key_id: str,
        tasks: int,
        n_bytes: int,
        cost: float,
        current_depth: int,
    ) -> Optional[RecipientAllowance]:
        """Carve out an exclusive allowance for one recipient; prevents branch double-spending."""
        if not self.connected or current_depth >= self.max_depth:
            return None
        if (
            self.allocated_tasks + tasks > self.max_tasks
            or self.allocated_bytes + n_bytes > self.max_bytes
            or self.allocated_cost + cost > self.max_cost + 1e-12
        ):
            return None
        self.allocated_tasks += tasks
        self.allocated_bytes += n_bytes
        self.allocated_cost += cost
        allow = RecipientAllowance(
            allowance_id=str(uuid.uuid4()),
            recipient_key_id=recipient_key_id,
            max_tasks=tasks,
            max_bytes=n_bytes,
            max_cost=cost,
            remaining_depth=self.max_depth - current_depth - 1,
        )
        self.allowances[allow.allowance_id] = allow
        return allow
