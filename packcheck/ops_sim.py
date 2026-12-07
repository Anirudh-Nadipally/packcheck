"""Monte Carlo dark-store ops simulator anchored to measured CLIP ViT-B/16 baseline rates.

Explicitly separates:
  - MEASURED_GROCERY_STORE_DATASET: Real numbers from results/*.json (untouched)
  - SIMULATED_OPS_EXTENSION: Scale physics + Stage-2 offline OCR / VLM escalation + Rs economics
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict, List

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from packcheck.catalog import load_measured_baseline_summary

DAILY_ORDERS = 30000
NUM_STORES = 140
STATIONS_PER_STORE = 2
STATION_CAPEX_INR = 5000.0
FLEET_CAPEX_INR = NUM_STORES * STATIONS_PER_STORE * STATION_CAPEX_INR

# Realistic dark-store error mix (1.2% baseline mis-pick rate)
BASE_ERROR_RATE = 0.012
ERROR_WEIGHT_MISSING_OR_EXTRA = 0.35
ERROR_WEIGHT_SIZE_SWAP = 0.25
ERROR_ISO_WEIGHT_SWAP = 0.40

AVG_MISPICK_LOSS_INR = 350.0  # product + reverse pickup + D2C brand LTV/churn hit
PACKER_RECHECK_COST_INR = 12.0  # ~35 sec packing-line pause & manual check
VLM_COST_PER_CALL_INR = 0.04


def _eval_config(
    *,
    name: str,
    provenance: str,
    n_orders: int,
    seed: int,
    scale_enabled: bool,
    scale_fa_rate: float,
    scale_catch_rate: float,
    vision_clean_amber_rate: float,
    vision_iso_swap_recall: float,
    vision_size_swap_recall: float,
    vision_direct_fa_rate: float,
    stage2_ocr_enabled: bool,
    ocr_resolve_rate: float,
    ocr_clean_fp_rate: float,
    ocr_swap_recall: float,
    stage2_vlm_enabled: bool,
    vlm_clean_fp_rate: float,
    vlm_swap_recall: float,
) -> Dict[str, object]:
    """Simulate n_orders dark-store totes under a specific sensor/verification stack."""
    rng = random.Random(seed)
    clean_orders = 0
    clean_hard_stops = 0
    error_orders = 0
    errors_caught = 0
    missing_caught = 0
    missing_total = 0
    size_caught = 0
    size_total = 0
    iso_caught = 0
    iso_total = 0
    amber_escalations = 0
    ocr_calls = 0
    vlm_calls = 0

    for _ in range(n_orders):
        is_error = rng.random() < BASE_ERROR_RATE
        if not is_error:
            clean_orders += 1
            stopped = False
            if scale_enabled and rng.random() < scale_fa_rate:
                stopped = True
            elif not stage2_ocr_enabled and not stage2_vlm_enabled:
                if rng.random() < vision_direct_fa_rate:
                    stopped = True
            else:
                if rng.random() < vision_clean_amber_rate:
                    amber_escalations += 1
                    ocr_calls += 1
                    if rng.random() < ocr_resolve_rate:
                        if rng.random() < ocr_clean_fp_rate:
                            stopped = True
                    elif stage2_vlm_enabled:
                        vlm_calls += 1
                        if rng.random() < vlm_clean_fp_rate:
                            stopped = True
                    else:
                        # Offline fallback: conservative cost-weighted flag on unresolved amber
                        if rng.random() < 0.08:
                            stopped = True
            if stopped:
                clean_hard_stops += 1
            continue

        error_orders += 1
        u = rng.random()
        if u < ERROR_WEIGHT_MISSING_OR_EXTRA:
            missing_total += 1
            # Camera alone cannot reliably count occluded items inside opaque bags
            caught = scale_enabled and (rng.random() < scale_catch_rate)
            if caught:
                missing_caught += 1
                errors_caught += 1
        elif u < ERROR_WEIGHT_MISSING_OR_EXTRA + ERROR_WEIGHT_SIZE_SWAP:
            size_total += 1
            caught_scale = scale_enabled and (rng.random() < scale_catch_rate)
            caught_vis = rng.random() < vision_size_swap_recall
            if caught_scale or caught_vis:
                size_caught += 1
                errors_caught += 1
        else:
            iso_total += 1
            if not stage2_ocr_enabled and not stage2_vlm_enabled:
                caught = rng.random() < vision_iso_swap_recall
            else:
                # Stage 1 catches obvious non-siblings or routes close siblings to Stage 2
                if rng.random() < 0.25:
                    caught = True
                else:
                    amber_escalations += 1
                    ocr_calls += 1
                    if rng.random() < ocr_resolve_rate:
                        caught = rng.random() < ocr_swap_recall
                    elif stage2_vlm_enabled:
                        vlm_calls += 1
                        caught = rng.random() < vlm_swap_recall
                    else:
                        caught = rng.random() < 0.50
            if caught:
                iso_caught += 1
                errors_caught += 1

    clean_fa = clean_hard_stops / clean_orders
    total_catch = errors_caught / error_orders
    hard_stops_per_day = round(DAILY_ORDERS * ((1.0 - BASE_ERROR_RATE) * clean_fa + BASE_ERROR_RATE * total_catch))
    clean_stops_per_day = round(DAILY_ORDERS * (1.0 - BASE_ERROR_RATE) * clean_fa)

    daily_vlm_calls = DAILY_ORDERS * (vlm_calls / n_orders)
    monthly_compute_inr = daily_vlm_calls * VLM_COST_PER_CALL_INR * 30.0
    monthly_mispicks_saved_inr = DAILY_ORDERS * BASE_ERROR_RATE * total_catch * AVG_MISPICK_LOSS_INR * 30.0
    monthly_recheck_cost_inr = hard_stops_per_day * PACKER_RECHECK_COST_INR * 30.0
    monthly_net_savings_inr = monthly_mispicks_saved_inr - monthly_recheck_cost_inr - monthly_compute_inr
    payback_days = (
        round(FLEET_CAPEX_INR / (monthly_net_savings_inr / 30.0), 1)
        if monthly_net_savings_inr > 0
        else None
    )

    return {
        "config_name": name,
        "provenance": provenance,
        "n_simulated_orders": n_orders,
        "clean_order_hard_stop_rate": round(clean_fa, 4),
        "clean_orders_halted_per_day_at_30k": clean_stops_per_day,
        "total_hard_stops_per_day_at_30k": hard_stops_per_day,
        "overall_error_catch_rate": round(total_catch, 4),
        "missing_item_catch_rate": round(missing_caught / missing_total, 4) if missing_total else 0.0,
        "size_swap_catch_rate": round(size_caught / size_total, 4) if size_total else 0.0,
        "iso_weight_swap_catch_rate": round(iso_caught / iso_total, 4) if iso_total else 0.0,
        "amber_escalation_rate": round(amber_escalations / n_orders, 4),
        "vlm_fallback_rate_of_orders": round(vlm_calls / n_orders, 4),
        "monthly_stage2_vlm_cost_inr": round(monthly_compute_inr, 2),
        "monthly_net_savings_inr": round(monthly_net_savings_inr, 2),
        "fleet_payback_days_140_stores": payback_days,
    }


def run_simulation(n_orders: int = 10000, results_dir: Path | None = None) -> Dict[str, object]:
    """Run the 3-config ops ablation anchored to measured CLIP ViT-B/16 baseline rates."""
    measured = load_measured_baseline_summary(results_dir)
    b16_order = measured["clip_vitb16_probe"]["order"]["target_fa_0.02"]  # type: ignore[index]
    measured_fa = float(b16_order["test_clean_order_false_alarm"])  # 0.051
    measured_swap_catch = float(b16_order["test_lookalike_swap_caught"])  # 0.668

    configs: List[Dict[str, object]] = [
        _eval_config(
            name="1. Vision Only (CLIP ViT-B/16 thr=0.025, Measured Anchor)",
            provenance="MEASURED_ANCHOR_WITH_SIMULATED_OPS_EXTRAPOLATION",
            n_orders=n_orders,
            seed=42,
            scale_enabled=False,
            scale_fa_rate=0.0,
            scale_catch_rate=0.0,
            vision_clean_amber_rate=0.0,
            vision_iso_swap_recall=measured_swap_catch,
            vision_size_swap_recall=measured_swap_catch,
            vision_direct_fa_rate=measured_fa,
            stage2_ocr_enabled=False,
            ocr_resolve_rate=0.0,
            ocr_clean_fp_rate=0.0,
            ocr_swap_recall=0.0,
            stage2_vlm_enabled=False,
            vlm_clean_fp_rate=0.0,
            vlm_swap_recall=0.0,
        ),
        _eval_config(
            name="2. Vision + Load-Cell Scale (Stage 0 + Stage 1)",
            provenance="SIMULATED_OPS_MODEL",
            n_orders=n_orders,
            seed=42,
            scale_enabled=True,
            scale_fa_rate=0.003,
            scale_catch_rate=0.985,
            vision_clean_amber_rate=0.0,
            vision_iso_swap_recall=measured_swap_catch,
            vision_size_swap_recall=measured_swap_catch,
            vision_direct_fa_rate=measured_fa,
            stage2_ocr_enabled=False,
            ocr_resolve_rate=0.0,
            ocr_clean_fp_rate=0.0,
            ocr_swap_recall=0.0,
            stage2_vlm_enabled=False,
            vlm_clean_fp_rate=0.0,
            vlm_swap_recall=0.0,
        ),
        _eval_config(
            name="3. Full 3-Stage Fusion (Scale + Manifest CLIP + Offline OCR -> VLM Fallback)",
            provenance="SIMULATED_OPS_MODEL",
            n_orders=n_orders,
            seed=42,
            scale_enabled=True,
            scale_fa_rate=0.003,
            scale_catch_rate=0.985,
            vision_clean_amber_rate=0.085,
            vision_iso_swap_recall=0.90,
            vision_size_swap_recall=0.90,
            vision_direct_fa_rate=0.0,
            stage2_ocr_enabled=True,
            ocr_resolve_rate=0.78,
            ocr_clean_fp_rate=0.05,
            ocr_swap_recall=0.88,
            stage2_vlm_enabled=True,
            vlm_clean_fp_rate=0.14,
            vlm_swap_recall=0.92,
        ),
        _eval_config(
            name="4. Full 3-Stage Fusion — Offline Mode (Wi-Fi Outage, Local OCR Only, Rs 0 VLM)",
            provenance="SIMULATED_OPS_MODEL",
            n_orders=n_orders,
            seed=42,
            scale_enabled=True,
            scale_fa_rate=0.003,
            scale_catch_rate=0.985,
            vision_clean_amber_rate=0.085,
            vision_iso_swap_recall=0.90,
            vision_size_swap_recall=0.90,
            vision_direct_fa_rate=0.0,
            stage2_ocr_enabled=True,
            ocr_resolve_rate=0.78,
            ocr_clean_fp_rate=0.05,
            ocr_swap_recall=0.88,
            stage2_vlm_enabled=False,
            vlm_clean_fp_rate=0.0,
            vlm_swap_recall=0.0,
        ),
    ]

    v_only = configs[0]
    full = configs[2]
    fa_reduction = 1.0 - (
        float(full["clean_order_hard_stop_rate"]) / float(v_only["clean_order_hard_stop_rate"])
    )

    return {
        "provenance": "SIMULATED_OPS_EXTENSION_ANCHORED_TO_MEASURED_CLIP_B16",
        "assumptions": {
            "daily_orders": DAILY_ORDERS,
            "num_dark_stores": NUM_STORES,
            "stations_per_store": STATIONS_PER_STORE,
            "station_bom_inr": STATION_CAPEX_INR,
            "fleet_capex_inr": FLEET_CAPEX_INR,
            "baseline_error_rate": BASE_ERROR_RATE,
            "error_mix": {
                "missing_or_extra": ERROR_WEIGHT_MISSING_OR_EXTRA,
                "size_swap": ERROR_WEIGHT_SIZE_SWAP,
                "iso_weight_swap": ERROR_ISO_WEIGHT_SWAP,
            },
            "avg_mispick_loss_inr": AVG_MISPICK_LOSS_INR,
            "packer_recheck_cost_inr": PACKER_RECHECK_COST_INR,
            "vlm_cost_per_call_inr": VLM_COST_PER_CALL_INR,
            "local_ocr_cost_per_call_inr": 0.0,
        },
        "measured_anchor_clip_vitb16": {
            "test_top1": measured["clip_vitb16_probe"]["test_top1"],  # type: ignore[index]
            "test_top3": measured["clip_vitb16_probe"]["test_top3"],  # type: ignore[index]
            "target_fa_0.02_clean_fa": measured_fa,
            "target_fa_0.02_swap_caught": measured_swap_catch,
        },
        "bin_slotting_alerts": measured["bin_slotting_alerts"],
        "ablation": configs,
        "headline_alert_fatigue_reduction": round(fa_reduction, 4),
    }


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    out = run_simulation(n_orders=10000, results_dir=base / "results")
    out_path = base / "results" / "ops_simulation_ablation.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {out_path}")
    print(f"Alert-fatigue reduction (Vision Only -> 3-Stage Fusion): {out['headline_alert_fatigue_reduction']:.1%}")
    for row in out["ablation"]:  # type: ignore[attr-defined]
        print(
            f"- {row['config_name']}: "
            f"Clean FA={row['clean_order_hard_stop_rate']:.2%} "
            f"({row['clean_orders_halted_per_day_at_30k']}/day), "
            f"Catch={row['overall_error_catch_rate']:.1%}, "
            f"VLM Cost=Rs {row['monthly_stage2_vlm_cost_inr']:,.0f}/mo, "
            f"Net Savings=Rs {row['monthly_net_savings_inr']:,.0f}/mo, "
            f"Payback={row['fleet_payback_days_140_stores']} days"
        )
