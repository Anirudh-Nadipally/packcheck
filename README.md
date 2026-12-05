# PackCheck: does the tote match the order?

A prototype that checks a packed order against its manifest from photos, built to see how far off-the-shelf vision gets on the error a dark store actually makes: the right brand, the wrong variant.

**Prototype on public data. Not tested in a real dark store.**

## Setup
- Data: [Grocery Store Dataset](https://github.com/marcusklasson/GroceryStoreDataset) (Klasson et al., 2019, MIT licence). I use only its 31 packaged SKUs (milk, juice, oat milk, yoghurt, soyghurt and similar), which are the hard part: same brand, same carton, different flavour.
- 864 train photos, 781 test photos, plus one studio catalog image per SKU.
- Models are frozen. No fine-tuning, CPU only.

## Results (781 held-out test photos, 31 SKUs)

| Approach | Top-1 | Top-3 |
|---|---|---|
| DINOv2 ViT-S/14, match to one catalog image | 32.0% | 58.8% |
| CLIP ViT-B/32, match to one catalog image | 50.8% | 76.8% |
| CLIP ViT-B/32, 10 photos per SKU (prototype) | 70.2% | |
| CLIP ViT-B/32 + linear probe | 83.6% | 97.8% |
| **CLIP ViT-B/16 + linear probe** | **85.8%** | **98.6%** |

**Order check (simulated).** Orders of 3 to 8 SKUs, each item one test photo. Error orders swap one item for a look-alike from the same category (the hardest case). An order is flagged when any item's probability for its expected SKU falls below a threshold, calibrated on half the test photos and reported on the other half.

| Clean orders wrongly flagged | Look-alike swaps caught |
|---|---|
| 5.1% | 66.8% |
| 14.5% | 79.3% |

Missing items are caught 100% in the simulation, but only because the simulation counts items; a real camera would have to detect occlusions.

## What fails, and what I'd do about it
Most errors are same-brand variants: Alpro shelf vs fresh soy milk, Alpro vanilla vs blueberry soyghurt, Bravo apple vs orange juice. The global image embedding sees the carton but not the small flavour text.

1. Barcode scan stays the primary check. Vision is the second check on the final tote photo, which catches the item that was scanned but not packed, or swapped after the scan.
2. Route only low-confidence items to a human, instead of every order.
3. Add OCR or a crop on the flavour band for the confusable pairs.
4. Capture 5 to 10 photos per SKU at onboarding; it moved CLIP B/32 from 50.8% to 70.2% without any training.

## Limits
- One clean product per photo. Real totes have many overlapping items, so a detector is needed first.
- Train and test photos come from the same few Swedish stores. Train cross-validation (96%) is well above test (86%), so expect a further drop in a new store.
- CPU speed on a 2-thread VM: about 76 ms per image for B/32 and about 300 ms for B/16.

## Run
```
pip install -r requirements.txt
git clone https://github.com/marcusklasson/GroceryStoreDataset
python packcheck/embed.py dinov2_vits14 clip_vitb32 clip_vitb16
python packcheck/evaluate.py          # catalog and few-shot baselines
python packcheck/probe_eval.py clip_vitb16   # linear probe and order check
```
