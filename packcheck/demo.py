"""Run an end-to-end terminal walkthrough of PackCheck on realistic dark-store scenarios."""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from packcheck import (
    ItemScanEvent,
    PackVerifier,
    ScaleDropEvent,
    VerifierConfig,
    build_simulated_d2c_registry,
    create_pack_proof,
    load_measured_baseline_summary,
    verify_pack_proof,
)


def run_cli_demo() -> int:
    """Execute 5 dark-store scenarios + zero-retraining enrollment + Pack-Proof tamper check."""
    reg = build_simulated_d2c_registry()
    verifier = PackVerifier(reg, VerifierConfig())
    offline_verifier = PackVerifier(reg, VerifierConfig(offline_mode=True))

    print("=" * 74)
    print("PACKCHECK CLI WALKTHROUGH  [SIMULATED D2C BENCH + MEASURED BASELINE]")
    print("=" * 74)

    # 1. Clean 4-item order with a 2-item batch-drop handful
    m1 = ["MIN-NIA-5-30", "TWT-BAR-COCOA-52", "EPI-YOG-NAT-90", "RAW-VAL-250"]
    r1 = verifier.verify_order(
        order_id="ZPP-GGN-90412",
        manifest_sku_ids=m1,
        item_scans=[ItemScanEvent(expected_sku_id=s) for s in m1],
        scale_drops=[
            ScaleDropEvent(sku_ids=["MIN-NIA-5-30"], measured_delta_g=95.0),
            ScaleDropEvent(sku_ids=["TWT-BAR-COCOA-52", "EPI-YOG-NAT-90"], measured_delta_g=160.0),
            ScaleDropEvent(sku_ids=["RAW-VAL-250"], measured_delta_g=275.0),
        ],
        measured_total_net_g=530.0,
    )
    print(f"[1] Clean Batch-Drop Order  -> {r1.verdict} | scale={r1.scale_mode} | {r1.total_latency_ms}ms | {r1.packer_message}")

    # 2. Iso-weight swap caught offline by Stage-2A PaddleOCR (Rs 0)
    e_nia5 = reg.get("MIN-NIA-5-30").prototype_embedding
    e_nia10 = reg.get("MIN-NIA-10-30").prototype_embedding
    blended_nia = [0.51 * a + 0.49 * b for a, b in zip(e_nia5, e_nia10)]
    r2 = verifier.verify_order(
        order_id="ZPP-GGN-90419",
        manifest_sku_ids=["MIN-NIA-5-30", "SO-CB-ORIG-200"],
        item_scans=[
            ItemScanEvent(
                expected_sku_id="MIN-NIA-5-30",
                observed_embedding=blended_nia,
                observed_ocr_tokens=["minimalist", "niacinamide", "10%", "30ml"],
                ocr_confidence=0.91,
            ),
            ItemScanEvent(expected_sku_id="SO-CB-ORIG-200"),
        ],
        measured_total_net_g=321.0,
    )
    print(f"[2] Iso-Weight Swap (OCR)   -> {r2.verdict} | vlm_calls={r2.stage2_vlm_calls} | cost=Rs {r2.stage2_cost_inr:.2f} | {r2.packer_message}")

    # 3. Foil glare -> VLM fallback vs Wi-Fi outage graceful degradation
    e_yog_n = reg.get("EPI-YOG-NAT-90").prototype_embedding
    e_yog_b = reg.get("EPI-YOG-BLU-90").prototype_embedding
    blended_yog = [0.52 * a + 0.48 * b for a, b in zip(e_yog_n, e_yog_b)]
    r3 = verifier.verify_order(
        order_id="ZPP-GGN-90425",
        manifest_sku_ids=["EPI-YOG-NAT-90"],
        item_scans=[
            ItemScanEvent(
                expected_sku_id="EPI-YOG-NAT-90",
                observed_embedding=blended_yog,
                observed_ocr_tokens=["epigamia"],
                ocr_confidence=0.31,
                vlm_predicted_sku_id="EPI-YOG-NAT-90",
                vlm_confidence=0.94,
            )
        ],
        measured_total_net_g=102.0,
    )
    r3_off = offline_verifier.verify_order(
        order_id="ZPP-GGN-90425-OFF",
        manifest_sku_ids=["EPI-YOG-NAT-90"],
        item_scans=[
            ItemScanEvent(
                expected_sku_id="EPI-YOG-NAT-90",
                observed_embedding=blended_yog,
                observed_ocr_tokens=["epigamia"],
                ocr_confidence=0.31,
            )
        ],
        measured_total_net_g=102.0,
    )
    print(f"[3] Foil Glare (VLM Online) -> {r3.verdict} | suppressed={r3.alert_suppressed_by_stage2} | cost=Rs {r3.stage2_cost_inr:.2f}")
    print(f"    Foil Glare (Wi-Fi Drop) -> {r3_off.verdict} | method={r3_off.item_decisions[0].stage2_method} | cost=Rs {r3_off.stage2_cost_inr:.2f}")

    # 4. Missing occluded item caught by total-bag net weight fallback
    r4 = verifier.verify_order(
        order_id="ZPP-GGN-90441",
        manifest_sku_ids=["DRL-PUP-400", "SO-CB-ORIG-200"],
        item_scans=[],
        scale_drops=[ScaleDropEvent(sku_ids=["SO-CB-ORIG-200"], measured_delta_g=None, scale_stable=False)],
        measured_total_net_g=225.0,
    )
    print(f"[4] Missing Occluded Item   -> {r4.verdict} | scale={r4.scale_mode} | {r4.total_latency_ms}ms | delta={r4.weight_delta_g}g")

    # 5. Zero-retraining SKU enrollment + SHA-256 Pack-Proof tamper test
    reg.enroll_sku(
        sku_id="PLUM-VITC-15-20",
        name="Plum 15% Vitamin C Face Serum 20ml",
        brand="Plum",
        category="Skincare",
        variant_label="15% Vitamin C",
        expected_weight_g=85.0,
        unit_price_inr=550.0,
        label_tokens=["plum", "vitamin", "c", "15%", "20ml"],
        sibling_group="minimalist_serum_30ml",
        prototype_embedding=[0.95, 0.2, 0.1, 0.05, 0.05, 0.0, 0.0, 0.45],
    )
    proof = create_pack_proof(r1, manifest_sku_ids=m1)
    ok_clean, msg_clean = verify_pack_proof(proof)
    tampered = dict(proof, measured_weight_g=float(proof["measured_weight_g"]) - 95.0)
    ok_tampered, msg_tampered = verify_pack_proof(tampered)
    print(f"[5] Zero-Retrain Enroll     -> catalog={len(reg)} SKUs (PLUM-VITC-15-20 active immediately)")
    print(f"    Pack-Proof Intact       -> {ok_clean} ({msg_clean})")
    print(f"    Pack-Proof Tampered     -> {ok_tampered} ({msg_tampered})")

    baseline = load_measured_baseline_summary()
    alerts = baseline["bin_slotting_alerts"]
    print("-" * 74)
    print(
        f"MEASURED BIN-SLOTTING TELEMETRY (probe_results_clip_vitb16.json): "
        f"{alerts['top5_directional_error_sum']}/{alerts['total_test_errors']} errors "
        f"({alerts['top5_share_of_all_errors']:.1%}) in 5 pairs."
    )
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli_demo())
