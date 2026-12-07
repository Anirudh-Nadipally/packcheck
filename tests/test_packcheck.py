"""Unit tests for PackCheck operator verification engine and baseline integrity."""
from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from packcheck import (
    ItemScanEvent,
    PackVerifier,
    ScaleDropEvent,
    SKURegistry,
    VerifierConfig,
    build_simulated_d2c_registry,
    create_pack_proof,
    load_measured_baseline_summary,
    verify_pack_proof,
)
from packcheck.ops_sim import run_simulation

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"


class TestBaselineIntegrity(unittest.TestCase):
    def test_untouched_baseline_jsons_and_bin_slotting_math(self) -> None:
        summary = load_measured_baseline_summary(RESULTS_DIR)
        b16 = summary["clip_vitb16_probe"]
        self.assertAlmostEqual(b16["test_top1"], 0.8578745198463509, places=6)
        self.assertAlmostEqual(b16["test_top3"], 0.9859154929577465, places=6)
        alerts = summary["bin_slotting_alerts"]
        self.assertEqual(alerts["total_test_errors"], 111)
        self.assertEqual(alerts["top5_directional_error_sum"], 54)
        self.assertAlmostEqual(alerts["top5_share_of_all_errors"], 54 / 111, places=4)


class TestZeroRetrainingEnrollment(unittest.TestCase):
    def test_enroll_and_online_prototype_update(self) -> None:
        reg = build_simulated_d2c_registry()
        initial_count = len(reg)
        new_sku = reg.enroll_sku(
            sku_id="PLUM-VITC-15-20",
            name="Plum 15% Vitamin C Face Serum 20ml",
            brand="Plum",
            category="Skincare",
            variant_label="15% Vitamin C",
            expected_weight_g=85.0,
            unit_price_inr=550.0,
            label_tokens=["plum", "vitamin", "c", "15%", "20ml"],
            sibling_group="minimalist_serum_30ml",
            prototype_embedding=[1.0, 0.2, 0.1, 0.05, 0.05, 0.0, 0.0, 0.3],
            n_samples=3,
        )
        self.assertEqual(len(reg), initial_count + 1)
        self.assertAlmostEqual(new_sku.weight_tolerance_g, 8.0)
        norm = math.sqrt(sum(x * x for x in new_sku.prototype_embedding))
        self.assertAlmostEqual(norm, 1.0, places=6)

        updated = reg.update_prototype(
            "PLUM-VITC-15-20", [0.9, 0.25, 0.1, 0.05, 0.05, 0.0, 0.0, 0.28]
        )
        self.assertEqual(updated.n_samples, 4)
        upd_norm = math.sqrt(sum(x * x for x in updated.prototype_embedding))
        self.assertAlmostEqual(upd_norm, 1.0, places=6)


class TestScaleAndFusionVerifier(unittest.TestCase):
    def setUp(self) -> None:
        self.reg: SKURegistry = build_simulated_d2c_registry()
        self.verifier = PackVerifier(self.reg, VerifierConfig())

    def test_batch_drop_clean_order_passes_green(self) -> None:
        manifest = ["MIN-NIA-5-30", "TWT-BAR-COCOA-52", "EPI-YOG-NAT-90"]
        drops = [
            ScaleDropEvent(sku_ids=["MIN-NIA-5-30"], measured_delta_g=95.0),
            # Packer drops bar + yogurt together in one handful (56 + 102 = 158g)
            ScaleDropEvent(sku_ids=["TWT-BAR-COCOA-52", "EPI-YOG-NAT-90"], measured_delta_g=160.0),
        ]
        scans = [ItemScanEvent(expected_sku_id=s) for s in manifest]
        res = self.verifier.verify_order(
            order_id="ORD-BATCH-01",
            manifest_sku_ids=manifest,
            item_scans=scans,
            scale_drops=drops,
            measured_total_net_g=255.0,
        )
        self.assertEqual(res.verdict, "GREEN")
        self.assertEqual(res.scale_mode, "batch_drop")
        self.assertTrue(res.scale_passed)

    def test_unstable_incremental_drop_falls_back_to_total_bag_weight(self) -> None:
        manifest = ["TWT-BAR-COCOA-52", "RAW-VAL-250"]
        drops = [
            ScaleDropEvent(sku_ids=["TWT-BAR-COCOA-52"], measured_delta_g=None, scale_stable=False),
            ScaleDropEvent(sku_ids=["RAW-VAL-250"], measured_delta_g=276.0, scale_stable=True),
        ]
        scans = [ItemScanEvent(expected_sku_id=s) for s in manifest]
        res = self.verifier.verify_order(
            order_id="ORD-FALLBACK-01",
            manifest_sku_ids=manifest,
            item_scans=scans,
            scale_drops=drops,
            measured_total_net_g=333.0,  # expected 56 + 275 = 331g
        )
        self.assertEqual(res.verdict, "GREEN")
        self.assertEqual(res.scale_mode, "total_bag_fallback")

    def test_missing_item_and_size_swap_caught_by_scale_in_18ms(self) -> None:
        manifest = ["RAW-VAL-250", "DRL-PUP-400"]  # expected 275 + 425 = 700g
        res_missing = self.verifier.verify_order(
            order_id="ORD-MISSING-01",
            manifest_sku_ids=manifest,
            item_scans=[],
            scale_drops=[ScaleDropEvent(sku_ids=["RAW-VAL-250"], measured_delta_g=275.0)],
            measured_total_net_g=275.0,
        )
        self.assertEqual(res_missing.verdict, "RED")
        self.assertFalse(res_missing.scale_passed)
        self.assertEqual(res_missing.total_latency_ms, 18.0)

        # Size swap: 1L bottle (1060g) packed instead of 250ml (275g)
        res_size = self.verifier.verify_order(
            order_id="ORD-SIZE-01",
            manifest_sku_ids=["RAW-VAL-250"],
            item_scans=[],
            scale_drops=[ScaleDropEvent(sku_ids=["RAW-VAL-250"], measured_delta_g=1060.0)],
            measured_total_net_g=1060.0,
        )
        self.assertEqual(res_size.verdict, "RED")
        self.assertFalse(res_size.scale_passed)

    def test_amber_resolved_offline_by_local_ocr_at_zero_cost(self) -> None:
        expected = self.reg.get("MIN-NIA-5-30")
        sibling = self.reg.get("MIN-NIA-10-30")
        # Midpoint ambiguous visual embedding (margin ~ 0, falls into Amber)
        blended = [
            0.52 * a + 0.48 * b
            for a, b in zip(expected.prototype_embedding, sibling.prototype_embedding)
        ]
        # Case A: Clean item, label reads "5%" -> Amber silently suppressed to GREEN at Rs 0
        res_clean = self.verifier.verify_order(
            order_id="ORD-OCR-GREEN",
            manifest_sku_ids=["MIN-NIA-5-30"],
            item_scans=[
                ItemScanEvent(
                    expected_sku_id="MIN-NIA-5-30",
                    observed_embedding=blended,
                    observed_ocr_tokens=["minimalist", "niacinamide", "5%", "30ml"],
                    ocr_confidence=0.91,
                )
            ],
            measured_total_net_g=95.0,
        )
        self.assertEqual(res_clean.verdict, "GREEN")
        self.assertTrue(res_clean.alert_suppressed_by_stage2)
        self.assertEqual(res_clean.stage2_ocr_calls, 1)
        self.assertEqual(res_clean.stage2_vlm_calls, 0)
        self.assertEqual(res_clean.stage2_cost_inr, 0.0)

        # Case B: Iso-weight swap, label reads "10%" -> caught RED offline at Rs 0
        res_swap = self.verifier.verify_order(
            order_id="ORD-OCR-SWAP",
            manifest_sku_ids=["MIN-NIA-5-30"],
            item_scans=[
                ItemScanEvent(
                    expected_sku_id="MIN-NIA-5-30",
                    observed_embedding=blended,
                    observed_ocr_tokens=["minimalist", "niacinamide", "10%", "30ml"],
                    ocr_confidence=0.89,
                )
            ],
            measured_total_net_g=95.0,
        )
        self.assertEqual(res_swap.verdict, "RED")
        self.assertEqual(res_swap.stage2_vlm_calls, 0)
        self.assertEqual(res_swap.stage2_cost_inr, 0.0)

    def test_ocr_glare_escalates_to_vlm_and_offline_degrades_via_cost_gate(self) -> None:
        expected = self.reg.get("EPI-YOG-NAT-90")
        sibling = self.reg.get("EPI-YOG-BLU-90")
        blended = [
            0.51 * a + 0.49 * b
            for a, b in zip(expected.prototype_embedding, sibling.prototype_embedding)
        ]
        # Low OCR confidence (foil glare) -> VLM fallback catches swap at Rs 0.04
        res_vlm = self.verifier.verify_order(
            order_id="ORD-VLM-SWAP",
            manifest_sku_ids=["EPI-YOG-NAT-90"],
            item_scans=[
                ItemScanEvent(
                    expected_sku_id="EPI-YOG-NAT-90",
                    observed_embedding=blended,
                    observed_ocr_tokens=["epigamia", "greek"],
                    ocr_confidence=0.32,
                    vlm_predicted_sku_id="EPI-YOG-BLU-90",
                    vlm_confidence=0.92,
                )
            ],
            measured_total_net_g=102.0,
        )
        self.assertEqual(res_vlm.verdict, "RED")
        self.assertEqual(res_vlm.stage2_vlm_calls, 1)
        self.assertAlmostEqual(res_vlm.stage2_cost_inr, 0.04, places=4)

        # Offline mode: skips VLM, falls back to cost-weighted gate
        offline_verifier = PackVerifier(self.reg, VerifierConfig(offline_mode=True))
        res_offline = offline_verifier.verify_order(
            order_id="ORD-OFFLINE-01",
            manifest_sku_ids=["EPI-YOG-NAT-90"],
            item_scans=[
                ItemScanEvent(
                    expected_sku_id="EPI-YOG-NAT-90",
                    observed_embedding=blended,
                    observed_ocr_tokens=["epigamia", "greek"],
                    ocr_confidence=0.32,
                    vlm_predicted_sku_id="EPI-YOG-BLU-90",
                    vlm_confidence=0.92,
                )
            ],
            measured_total_net_g=102.0,
        )
        self.assertEqual(res_offline.stage2_vlm_calls, 0)
        self.assertEqual(res_offline.stage2_cost_inr, 0.0)
        self.assertEqual(res_offline.item_decisions[0].stage2_method, "cost_gate_offline")

    def test_cost_weighted_gate_differentiates_high_vs_low_value_sku(self) -> None:
        # Strict recheck cost Rs 90 so low-value item passes while high-value serum halts
        cfg = VerifierConfig(
            enable_stage2_ocr=False,
            enable_stage2_vlm=False,
            packer_recheck_cost_inr=90.0,
            reverse_logistics_inr=40.0,
            brand_churn_penalty_inr=50.0,
        )
        v = PackVerifier(self.reg, cfg)
        # Slightly ambiguous positive margin (~0.04 < green_margin 0.06 -> p_error ~ 0.32)
        hi = self.reg.get("MIN-NIA-10-30")
        hi_sib = self.reg.get("MIN-NIA-5-30")
        hi_obs = [0.68 * a + 0.32 * b for a, b in zip(hi.prototype_embedding, hi_sib.prototype_embedding)]

        lo = self.reg.get("EPI-YOG-NAT-90")
        lo_sib = self.reg.get("EPI-YOG-STR-90")
        lo_obs = [0.68 * a + 0.32 * b for a, b in zip(lo.prototype_embedding, lo_sib.prototype_embedding)]

        dec_hi = v.verify_item(ItemScanEvent("MIN-NIA-10-30", observed_embedding=hi_obs), ["MIN-NIA-10-30"])
        dec_lo = v.verify_item(ItemScanEvent("EPI-YOG-NAT-90", observed_embedding=lo_obs), ["EPI-YOG-NAT-90"])
        self.assertEqual(dec_hi.tier, "RED")
        self.assertEqual(dec_lo.tier, "GREEN")


class TestPackProofAndSimulation(unittest.TestCase):
    def test_pack_proof_tamper_detection(self) -> None:
        reg = build_simulated_d2c_registry()
        verifier = PackVerifier(reg)
        manifest = ["MIN-NIA-5-30", "TWT-BAR-COCOA-52"]
        res = verifier.verify_order(
            order_id="ORD-PROOF-01",
            manifest_sku_ids=manifest,
            item_scans=[ItemScanEvent(expected_sku_id=s) for s in manifest],
            measured_total_net_g=151.0,
        )
        proof = create_pack_proof(res, manifest_sku_ids=manifest)
        ok, msg = verify_pack_proof(proof)
        self.assertTrue(ok, msg)

        tampered_weight = dict(proof)
        tampered_weight["measured_weight_g"] = 95.0
        ok_w, _ = verify_pack_proof(tampered_weight)
        self.assertFalse(ok_w)

        tampered_manifest = dict(proof)
        tampered_manifest["manifest_sku_ids"] = ["MIN-NIA-5-30"]
        ok_m, _ = verify_pack_proof(tampered_manifest)
        self.assertFalse(ok_m)

    def test_ops_simulation_reduces_alert_fatigue_sharply(self) -> None:
        sim = run_simulation(n_orders=10000, results_dir=RESULTS_DIR)
        ablation = sim["ablation"]
        self.assertEqual(len(ablation), 4)
        vision_only_fa = ablation[0]["clean_order_hard_stop_rate"]
        full_fusion_fa = ablation[2]["clean_order_hard_stop_rate"]
        offline_fusion = ablation[3]
        self.assertGreater(sim["headline_alert_fatigue_reduction"], 0.70)
        self.assertLess(full_fusion_fa, vision_only_fa)
        self.assertGreater(
            ablation[2]["overall_error_catch_rate"],
            ablation[0]["overall_error_catch_rate"],
        )
        # Offline outage mode stays resilient: Rs 0 VLM cost, <1.2% FA, >90% error catch
        self.assertEqual(offline_fusion["monthly_stage2_vlm_cost_inr"], 0.0)
        self.assertLess(offline_fusion["clean_order_hard_stop_rate"], 0.012)
        self.assertGreater(offline_fusion["overall_error_catch_rate"], 0.90)


if __name__ == "__main__":
    unittest.main()
