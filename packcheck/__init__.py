"""PackCheck operator verification engine (pure Python stdlib, Python 3.9+)."""
from __future__ import annotations

from .catalog import (
    SKU,
    SKURegistry,
    build_simulated_d2c_registry,
    cosine_similarity,
    l2_normalize,
    load_measured_baseline_summary,
)
from .pack_proof import create_pack_proof, verify_pack_proof
from .verifier import (
    ItemScanEvent,
    OrderVerificationResult,
    PackVerifier,
    ScaleDropEvent,
    StageDecision,
    VerifierConfig,
)

__all__ = [
    "ItemScanEvent",
    "OrderVerificationResult",
    "PackVerifier",
    "SKU",
    "SKURegistry",
    "ScaleDropEvent",
    "StageDecision",
    "VerifierConfig",
    "build_simulated_d2c_registry",
    "cosine_similarity",
    "create_pack_proof",
    "l2_normalize",
    "load_measured_baseline_summary",
    "verify_pack_proof",
]
