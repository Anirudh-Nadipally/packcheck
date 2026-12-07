"""Tamper-evident Pack-Proof handover receipt generation and verification."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Sequence, Tuple

from .verifier import OrderVerificationResult


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def create_pack_proof(
    result: OrderVerificationResult,
    *,
    manifest_sku_ids: Sequence[str],
    store_id: str = "GGN-DS-04",
    station_id: str = "PACK-02",
    photo_bytes: Optional[bytes] = None,
    timestamp_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a SHA-256 sealed Pack-Proof handover record for rider/D2C dispute defence."""
    ts = timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest_list = list(manifest_sku_ids)
    photo_sha = (
        hashlib.sha256(photo_bytes).hexdigest()
        if photo_bytes is not None
        else hashlib.sha256(f"{result.order_id}:{ts}:tote-frame".encode("utf-8")).hexdigest()
    )
    body: Dict[str, Any] = {
        "schema_version": "packcheck.pack_proof.v1",
        "order_id": result.order_id,
        "store_id": store_id,
        "station_id": station_id,
        "timestamp_utc": ts,
        "manifest_sku_ids": manifest_list,
        "manifest_sha256": _canonical_sha256(manifest_list),
        "expected_weight_g": result.expected_weight_g,
        "measured_weight_g": result.measured_weight_g,
        "weight_delta_g": result.weight_delta_g,
        "scale_mode": result.scale_mode,
        "verdict": result.verdict,
        "stage2_ocr_calls": result.stage2_ocr_calls,
        "stage2_vlm_calls": result.stage2_vlm_calls,
        "stage2_cost_inr": result.stage2_cost_inr,
        "photo_sha256": photo_sha,
    }
    record = dict(body)
    record["record_sha256"] = _canonical_sha256(body)
    return record


def verify_pack_proof(record: Dict[str, Any]) -> Tuple[bool, str]:
    """Verify both manifest integrity and full Pack-Proof record SHA-256 signature."""
    if "record_sha256" not in record or "manifest_sha256" not in record:
        return False, "Missing SHA-256 fields in Pack-Proof record."

    expected_manifest_sha = _canonical_sha256(record.get("manifest_sku_ids", []))
    if expected_manifest_sha != record.get("manifest_sha256"):
        return False, "TAMPERED: manifest_sha256 does not match manifest_sku_ids."

    body = {k: v for k, v in record.items() if k != "record_sha256"}
    expected_record_sha = _canonical_sha256(body)
    if expected_record_sha != record.get("record_sha256"):
        return False, "TAMPERED: record_sha256 mismatch (post-seal modification detected)."

    return True, "VERIFIED: Pack-Proof SHA-256 intact."
