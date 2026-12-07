"""Zero-retraining SKU enrollment registry and baseline telemetry loader."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


def l2_normalize(vec: Sequence[float]) -> Tuple[float, ...]:
    """Return an L2-normalized tuple copy of a numeric vector."""
    norm = math.sqrt(sum(float(x) * float(x) for x in vec))
    if norm <= 1e-12:
        raise ValueError("Cannot L2-normalize a zero-norm embedding vector.")
    return tuple(float(x) / norm for x in vec)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b):
        raise ValueError(f"Embedding dimension mismatch: {len(a)} vs {len(b)}")
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(x) * float(x) for x in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    return dot / (na * nb)


@dataclass(frozen=True)
class SKU:
    """Single enrolled dark-store SKU profile for zero-retraining verification."""

    sku_id: str
    name: str
    brand: str
    category: str
    variant_label: str
    expected_weight_g: float
    weight_tolerance_g: float
    unit_price_inr: float
    label_tokens: Tuple[str, ...]
    sibling_group: str
    prototype_embedding: Tuple[float, ...]
    n_samples: int = 5
    provenance: str = "SIMULATED_D2C"


class SKURegistry:
    """In-memory catalog supporting zero-retraining onboarding and online prototype updates."""

    def __init__(self) -> None:
        self._skus: Dict[str, SKU] = {}

    def __len__(self) -> int:
        return len(self._skus)

    def __contains__(self, sku_id: str) -> bool:
        return sku_id in self._skus

    def enroll_sku(
        self,
        *,
        sku_id: str,
        name: str,
        brand: str,
        category: str,
        variant_label: str,
        expected_weight_g: float,
        unit_price_inr: float,
        label_tokens: Iterable[str],
        sibling_group: str,
        prototype_embedding: Sequence[float],
        weight_tolerance_g: Optional[float] = None,
        n_samples: int = 5,
        provenance: str = "SIMULATED_D2C",
    ) -> SKU:
        """Enroll a brand-new SKU immediately from inwarding photos + scale weight."""
        if expected_weight_g <= 0:
            raise ValueError("expected_weight_g must be positive.")
        tol = (
            float(weight_tolerance_g)
            if weight_tolerance_g is not None
            else max(8.0, round(0.03 * float(expected_weight_g), 1))
        )
        tokens = tuple(t.strip().lower() for t in label_tokens if t.strip())
        sku = SKU(
            sku_id=sku_id,
            name=name,
            brand=brand,
            category=category,
            variant_label=variant_label,
            expected_weight_g=float(expected_weight_g),
            weight_tolerance_g=tol,
            unit_price_inr=float(unit_price_inr),
            label_tokens=tokens,
            sibling_group=sibling_group,
            prototype_embedding=l2_normalize(prototype_embedding),
            n_samples=max(1, int(n_samples)),
            provenance=provenance,
        )
        self._skus[sku_id] = sku
        return sku

    def update_prototype(self, sku_id: str, new_embedding: Sequence[float]) -> SKU:
        """Update an existing SKU's prototype via weighted running mean (no retraining)."""
        cur = self.get(sku_id)
        norm_new = l2_normalize(new_embedding)
        if len(norm_new) != len(cur.prototype_embedding):
            raise ValueError("New embedding dimension does not match SKU prototype.")
        n = cur.n_samples
        blended = [
            (cur.prototype_embedding[i] * n + norm_new[i]) / (n + 1)
            for i in range(len(norm_new))
        ]
        updated = SKU(
            sku_id=cur.sku_id,
            name=cur.name,
            brand=cur.brand,
            category=cur.category,
            variant_label=cur.variant_label,
            expected_weight_g=cur.expected_weight_g,
            weight_tolerance_g=cur.weight_tolerance_g,
            unit_price_inr=cur.unit_price_inr,
            label_tokens=cur.label_tokens,
            sibling_group=cur.sibling_group,
            prototype_embedding=l2_normalize(blended),
            n_samples=n + 1,
            provenance=cur.provenance,
        )
        self._skus[sku_id] = updated
        return updated

    def get(self, sku_id: str) -> SKU:
        """Fetch an enrolled SKU or raise KeyError."""
        if sku_id not in self._skus:
            raise KeyError(f"Unknown SKU: {sku_id}")
        return self._skus[sku_id]

    def all_skus(self) -> List[SKU]:
        """Return all enrolled SKUs sorted by SKU ID."""
        return [self._skus[k] for k in sorted(self._skus)]

    def get_siblings(self, sku_id: str) -> List[SKU]:
        """Return confusable look-alike SKUs sharing the same sibling_group."""
        target = self.get(sku_id)
        return [
            sku
            for sku in self._skus.values()
            if sku.sibling_group == target.sibling_group and sku.sku_id != sku_id
        ]

    def manifest_candidates(
        self, expected_sku_id: str, manifest_sku_ids: Sequence[str]
    ) -> List[SKU]:
        """Return closed-set comparison candidates: expected SKU + siblings + manifest items."""
        seen = {expected_sku_id}
        candidates = [self.get(expected_sku_id)]
        for sib in self.get_siblings(expected_sku_id):
            if sib.sku_id not in seen:
                seen.add(sib.sku_id)
                candidates.append(sib)
        for m_id in manifest_sku_ids:
            if m_id in self._skus and m_id not in seen:
                seen.add(m_id)
                candidates.append(self.get(m_id))
        return candidates


def _make_group_embedding(
    axis_primary: int, axis_secondary: int, variant_delta: Tuple[float, float, float]
) -> Tuple[float, ...]:
    """Create a deterministic 8-D vector where same-group variants have ~0.88-0.91 cosine sim."""
    vec = [0.05] * 8
    vec[axis_primary] = 1.00
    vec[axis_secondary] = 0.45
    scale = 1.25
    vec[5] += variant_delta[0] * scale
    vec[6] += variant_delta[1] * scale
    vec[7] += variant_delta[2] * scale
    return l2_normalize(vec)


def build_simulated_d2c_registry() -> SKURegistry:
    """Build a SIMULATED Indian D2C quick-commerce catalog across 6 brands (18 SKUs)."""
    reg = SKURegistry()
    specs = [
        # Minimalist serums (30ml glass dropper bottle, 95g gross)
        ("MIN-NIA-5-30", "Minimalist Niacinamide 5% Face Serum 30ml", "Minimalist", "Skincare", "5% Niacinamide", 95.0, 549.0, ("minimalist", "niacinamide", "5%", "30ml"), "minimalist_serum_30ml", _make_group_embedding(0, 1, (0.30, 0.00, 0.00))),
        ("MIN-NIA-10-30", "Minimalist Niacinamide 10% Face Serum 30ml", "Minimalist", "Skincare", "10% Niacinamide", 95.0, 599.0, ("minimalist", "niacinamide", "10%", "30ml"), "minimalist_serum_30ml", _make_group_embedding(0, 1, (0.00, 0.30, 0.00))),
        ("MIN-SAL-2-30", "Minimalist Salicylic Acid 2% Serum 30ml", "Minimalist", "Skincare", "2% Salicylic", 95.0, 549.0, ("minimalist", "salicylic", "2%", "30ml"), "minimalist_serum_30ml", _make_group_embedding(0, 1, (0.00, 0.00, 0.30))),
        # The Whole Truth protein bars (52g bar, 56g gross)
        ("TWT-BAR-COCOA-52", "The Whole Truth Double Cocoa Protein Bar 52g", "The Whole Truth", "Nutrition", "Double Cocoa", 56.0, 120.0, ("whole", "truth", "cocoa", "52g"), "twt_bar_52g", _make_group_embedding(1, 2, (0.28, 0.00, 0.00))),
        ("TWT-BAR-COFFEE-52", "The Whole Truth Coffee Cocoa Protein Bar 52g", "The Whole Truth", "Nutrition", "Coffee Cocoa", 56.0, 120.0, ("whole", "truth", "coffee", "52g"), "twt_bar_52g", _make_group_embedding(1, 2, (0.00, 0.28, 0.00))),
        ("TWT-BAR-PB-52", "The Whole Truth Peanut Butter Protein Bar 52g", "The Whole Truth", "Nutrition", "Peanut Butter", 56.0, 120.0, ("whole", "truth", "peanut", "52g"), "twt_bar_52g", _make_group_embedding(1, 2, (0.00, 0.00, 0.28))),
        # Epigamia Greek Yogurt (90g cup, 102g gross)
        ("EPI-YOG-NAT-90", "Epigamia Greek Yogurt Natural 90g", "Epigamia", "Dairy", "Natural", 102.0, 65.0, ("epigamia", "greek", "natural", "90g"), "epigamia_cup_90g", _make_group_embedding(2, 3, (0.26, 0.00, 0.00))),
        ("EPI-YOG-STR-90", "Epigamia Greek Yogurt Strawberry 90g", "Epigamia", "Dairy", "Strawberry", 102.0, 70.0, ("epigamia", "greek", "strawberry", "90g"), "epigamia_cup_90g", _make_group_embedding(2, 3, (0.00, 0.26, 0.00))),
        ("EPI-YOG-BLU-90", "Epigamia Greek Yogurt Blueberry 90g", "Epigamia", "Dairy", "Blueberry", 102.0, 70.0, ("epigamia", "greek", "blueberry", "90g"), "epigamia_cup_90g", _make_group_embedding(2, 3, (0.00, 0.00, 0.26))),
        # Sleepy Owl cold brew packs (iso-weight flavours + larger pack)
        ("SO-CB-ORIG-200", "Sleepy Owl Cold Brew Original 200g", "Sleepy Owl", "Beverages", "Original 200g", 225.0, 350.0, ("sleepy", "owl", "original", "200g"), "sleepy_owl_200g", _make_group_embedding(3, 4, (0.28, 0.00, 0.00))),
        ("SO-CB-HAZ-200", "Sleepy Owl Cold Brew Hazelnut 200g", "Sleepy Owl", "Beverages", "Hazelnut 200g", 225.0, 375.0, ("sleepy", "owl", "hazelnut", "200g"), "sleepy_owl_200g", _make_group_embedding(3, 4, (0.00, 0.28, 0.00))),
        ("SO-CB-ORIG-500", "Sleepy Owl Cold Brew Original 500g", "Sleepy Owl", "Beverages", "Original 500g", 540.0, 799.0, ("sleepy", "owl", "original", "500g"), "sleepy_owl_200g", _make_group_embedding(3, 4, (0.00, 0.00, 0.32))),
        # Raw Pressery juices (250ml iso-weight flavours + 1L family bottle)
        ("RAW-VAL-250", "Raw Pressery Valencia Orange 250ml", "Raw Pressery", "Beverages", "Valencia 250ml", 275.0, 90.0, ("raw", "pressery", "valencia", "orange", "250ml"), "raw_pressery_juice", _make_group_embedding(4, 0, (0.28, 0.00, 0.00))),
        ("RAW-MIX-250", "Raw Pressery Mixed Fruit 250ml", "Raw Pressery", "Beverages", "Mixed Fruit 250ml", 275.0, 90.0, ("raw", "pressery", "mixed", "fruit", "250ml"), "raw_pressery_juice", _make_group_embedding(4, 0, (0.00, 0.28, 0.00))),
        ("RAW-VAL-1000", "Raw Pressery Valencia Orange 1L", "Raw Pressery", "Beverages", "Valencia 1L", 1060.0, 310.0, ("raw", "pressery", "valencia", "orange", "1l"), "raw_pressery_juice", _make_group_embedding(4, 0, (0.00, 0.00, 0.32))),
        # Drools pet care pouches/packs (400g iso-weight variants + 1.2kg pack)
        ("DRL-PUP-400", "Drools Focus Puppy Dog Food 400g", "Drools", "Pet Care", "Puppy 400g", 425.0, 220.0, ("drools", "puppy", "400g"), "drools_dry_pack", _make_group_embedding(0, 3, (0.27, 0.00, 0.00))),
        ("DRL-ADL-400", "Drools Focus Adult Dog Food 400g", "Drools", "Pet Care", "Adult 400g", 425.0, 220.0, ("drools", "adult", "400g"), "drools_dry_pack", _make_group_embedding(0, 3, (0.00, 0.27, 0.00))),
        ("DRL-PUP-1200", "Drools Focus Puppy Dog Food 1.2kg", "Drools", "Pet Care", "Puppy 1.2kg", 1250.0, 599.0, ("drools", "puppy", "1.2kg"), "drools_dry_pack", _make_group_embedding(0, 3, (0.00, 0.00, 0.32))),
    ]
    for (
        sku_id,
        name,
        brand,
        category,
        variant_label,
        weight_g,
        price_inr,
        tokens,
        group,
        emb,
    ) in specs:
        reg.enroll_sku(
            sku_id=sku_id,
            name=name,
            brand=brand,
            category=category,
            variant_label=variant_label,
            expected_weight_g=weight_g,
            unit_price_inr=price_inr,
            label_tokens=tokens,
            sibling_group=group,
            prototype_embedding=emb,
            n_samples=10,
            provenance="SIMULATED_D2C",
        )
    return reg


def load_measured_baseline_summary(results_dir: Optional[Path] = None) -> Dict[str, object]:
    """Load the 3 untouched GroceryStoreDataset JSONs and compute bin-slotting alerts."""
    base_dir = results_dir or (Path(__file__).resolve().parent.parent / "results")
    dino_path = base_dir / "packcheck_results_dinov2_vits14.json"
    b32_path = base_dir / "packcheck_results_clip_vitb32.json"
    b16_path = base_dir / "probe_results_clip_vitb16.json"

    dino = json.loads(dino_path.read_text())["dinov2_vits14"]
    b32 = json.loads(b32_path.read_text())["clip_vitb32"]
    b16 = json.loads(b16_path.read_text())

    n_test = int(b16["n_test"])
    total_errors = round(n_test * (1.0 - float(b16["test_top1"])))
    top5_pairs = []
    top5_sum = 0
    for pair, count in b16["top_confusions"]:
        c = int(count)
        top5_sum += c
        top5_pairs.append(
            {
                "expected_sku": pair[0],
                "confused_with_sku": pair[1],
                "error_count": c,
                "share_of_all_errors": round(c / total_errors, 4) if total_errors else 0.0,
            }
        )

    return {
        "provenance": "MEASURED_GROCERY_STORE_DATASET",
        "dataset": "GroceryStoreDataset (31 packaged SKUs, n_test=781)",
        "dinov2_vits14": dino,
        "clip_vitb32": b32,
        "clip_vitb16_probe": b16,
        "bin_slotting_alerts": {
            "total_test_errors": total_errors,
            "top5_directional_error_sum": top5_sum,
            "top5_share_of_all_errors": round(top5_sum / total_errors, 4) if total_errors else 0.0,
            "pairs": top5_pairs,
            "recommendation": (
                "Physically separate look-alike SKU pairs into non-adjacent bins "
                "(>=2 bays apart) and attach high-contrast variant bin tags."
            ),
        },
    }
