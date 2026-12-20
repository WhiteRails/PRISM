"""PRISM: Decentralized Fractal JEPA + Proof of Intelligence (PoI) verification and selection."""

from prism.engine import FractalJEPANetwork, generate_sample
from prism.holon import (
    BilinearIntentRouter,
    CenteredPrototypeHead,
    FractalHolon,
    LocalAdamMLP,
    SpectralPrism,
)
from prism.math_utils import (
    SIGReg,
    SimHashLSH,
    compute_protocol_signature,
    cosine_sim,
    l2_normalize,
    layer_norm,
    smooth_l1_grad,
    softmax,
)
from prism.network import PhysicalNetwork, SemanticDHT
from prism.p2p_runtime import AsyncPrismMesh, MachineNode
from prism.poi import (
    DelegationBudget,
    KeyIdentity,
    KeyRotationRecord,
    LatentEnergyVerifier,
    PoIClientVerifier,
    PoISpecialistSelector,
    RecipientAllowance,
    SecurityPolicy,
    ShortestPathVerifier,
    SignedResponse,
    VerificationContract,
    VerificationVerdict,
    false_acceptance_bound,
    sha384_digest,
)
from prism.poi_sim import (
    PartitionSpec,
    run_falsification_experiment,
    simulate_burst_saturation,
    simulate_partitioned_queues,
)

__all__ = [
    "AsyncPrismMesh",
    "BilinearIntentRouter",
    "CenteredPrototypeHead",
    "DelegationBudget",
    "FractalHolon",
    "FractalJEPANetwork",
    "KeyIdentity",
    "KeyRotationRecord",
    "LatentEnergyVerifier",
    "LocalAdamMLP",
    "MachineNode",
    "PartitionSpec",
    "PhysicalNetwork",
    "PoIClientVerifier",
    "PoISpecialistSelector",
    "RecipientAllowance",
    "SIGReg",
    "SecurityPolicy",
    "SemanticDHT",
    "ShortestPathVerifier",
    "SignedResponse",
    "SimHashLSH",
    "SpectralPrism",
    "VerificationContract",
    "VerificationVerdict",
    "compute_protocol_signature",
    "cosine_sim",
    "false_acceptance_bound",
    "generate_sample",
    "l2_normalize",
    "layer_norm",
    "run_falsification_experiment",
    "sha384_digest",
    "simulate_burst_saturation",
    "simulate_partitioned_queues",
    "smooth_l1_grad",
    "softmax",
]
