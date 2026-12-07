# PackCheck: Manifest + Scale + 2-Stage Vision for Dark-Store Order Verification

> **Live Interactive Demo:** **[https://anirudh-nadipally.github.io/packcheck/](https://anirudh-nadipally.github.io/packcheck/)** *(zero backend — test the Smart Packing Bench, HX711 scale waveform, alert-fatigue ₹ calculator, and Pack-Proof SHA-256 tamper check in 10 seconds)*  
> **Provenance Guarantee:** All baseline vision numbers are **measured** on [GroceryStoreDataset](https://github.com/marcusklasson/GroceryStoreDataset) (`n = 781` test photos, 31 packaged SKUs). All load-cell sensor fusion, Stage-2 OCR/VLM escalation, and ₹ unit-economics metrics are explicitly marked **simulated**.

---

## Why Single-Stage Vision Fails on a Dark-Store Bench

On the 31 look-alike packaged SKUs in GroceryStoreDataset, a frozen **CLIP ViT-B/16 + linear probe** reaches **85.8% Top-1** (**98.6% Top-3**). At first glance that looks shippable—until you put it on a packing bench doing **30,000 orders/day** across **140+ dark stores**:

1. **Alert fatigue kills it on Day 1:** With average order size $k = 5.5$ items and per-item false-alarm rate $(1 - p)$, bag-level false alarms compound as $1 - p^k$. Requiring Top-1 on CLIP B/32 (`tau = 0`) falsely halts **84.9%** of clean orders. Even after calibrating CLIP B/16 down to `thr = 0.025`, **5.1%** of clean orders still halt (**~1,505–1,530 valid orders/day** at 30k orders/day). Packers chasing a 30-minute SLA will unplug the camera before lunch.
2. **Blind N-way classification throws away the manifest:** The dark store *already knows* what should be in the bag. The real problem is **closed-set verification** against the expected SKU and its 2–3 confusable sibling variants.
3. **Pure vision misses occluded missing items and iso-weight text swaps:** A camera cannot count stacked items inside an opaque bag, and global embeddings compress away small label text (`5%` vs `10%` serum, `Apple` vs `Orange`).

**PackCheck's fix:** Split verification by physics and route only low-margin frames silently.
- **Stage 0 (Load-Cell Scale, 18 ms):** Deterministically catches missing items, extra items, and size swaps (`250ml` vs `1L`). Handles both single-item drops **and** 2-item handful **batch-drops**, falling back gracefully to final total-bag net weight if rapid tossing makes incremental readings unstable (`scale_stable=False`).
- **Stage 1 (Manifest-Aware CLIP):** Compares only against the expected SKU + sibling group (`margin = sim(expected) - max sim(sibling)`). High-margin items auto-seal **GREEN** immediately.
- **Stage 2 (Silent 2-Step Escalation on ~8.6% Amber Frames):**
  - **Stage 2A — Offline-First Local OCR (PaddleOCR on label crop, ₹0/call):** Resolves ~78% of ambiguous frames locally with zero cloud latency or Wi-Fi dependency.
  - **Stage 2B — Lightweight VLM Fallback (₹0.04/call):** Triggered *only* when glare or crinkled pouches break OCR (`conf < 0.65`) while online; if offline, falls back to a **cost-weighted risk gate** (`P(error) × mis-pick loss > ₹12 recheck cost`).
- **Pack-Proof Handover:** Every sealed bag emits a canonical **SHA-256 JSON receipt** binding `manifest_sha256`, `measured_weight_g`, `photo_sha256`, and `record_sha256` to defend D2C brands against false missing-item refund claims.

```mermaid
flowchart LR
    M["Order Manifest + Tare"] --> S0["Stage 0: Load-Cell Scale (18 ms)<br/>Incremental / Batch-Drop / Total-Bag Fallback"]
    S0 -- "Weight Mismatch" --> RED["RED: Stop + Exact Delta"]
    S0 -- "Weight OK" --> S1["Stage 1: Manifest-Aware CLIP<br/>Expected vs Sibling Margin"]
    S1 -- "High Margin" --> GREEN["GREEN: Auto-Seal + SHA-256 Pack-Proof"]
    S1 -- "Amber (~8.6%)" --> S2A["Stage 2A: Offline Local OCR (₹0)<br/>Cropped Label Band"]
    S2A -- "Match Expected" --> GREEN
    S2A -- "Sibling Token" --> RED
    S2A -- "Glare / Low Conf" --> S2B["Stage 2B: VLM Tie-Breaker (₹0.04)<br/>or Offline Cost-Risk Gate"]
    S2B -- "Expected" --> GREEN
    S2B -- "Mismatch / High Risk" --> RED
```

---

## Honest Ablation: Measured Baseline vs. Simulated Ops Fusion

All numbers below come directly from the 3 untouched baseline JSONs in `results/` and [`results/ops_simulation_ablation.json`](results/ops_simulation_ablation.json).

### Part A — Measured Baseline on GroceryStoreDataset (`n = 781` test photos, 31 packaged SKUs, CPU only)

| Approach | Source JSON | Item Top-1 | Item Top-3 | Clean Order FA | Swap Catch | Latency / Notes |
|---|---|---:|---:|---:|---:|---|
| DINOv2 ViT-S/14 (1-shot catalog) | `packcheck_results_dinov2_vits14.json` | 32.0% | 58.8% | — | — | `105.7 ms/img` CPU (2-thread batched) |
| DINOv2 ViT-S/14 (10 real photos/SKU) | `packcheck_results_dinov2_vits14.json` | 44.7% | — | 14.9% (`tau=-0.1`) | 42.9% | `tau` clipped at `-0.1`; `97.6%` FA at `tau=0` |
| CLIP ViT-B/32 (1-shot catalog) | `packcheck_results_clip_vitb32.json` | 50.8% | 76.8% | — | — | `75.7 ms/img` CPU (2-thread batched) |
| CLIP ViT-B/32 (10 real photos/SKU) | `packcheck_results_clip_vitb32.json` | 70.2% | — | 6.8% (`tau=-0.065`) | 49.5% | `84.9%` FA at `tau=0`; 1-shot=44.8%, 5-shot=64.8% |
| **CLIP ViT-B/16 + Linear Probe (`C=30`)** | `probe_results_clip_vitb16.json` | **85.8%** | **98.6%** | **5.1%** (`thr=0.025`) | **66.8%** | `95.9%` 5-fold train CV; **111** test errors; `thr=0.055` gives `14.5%` FA / `79.3%` swap |

> **Methodological honesty note:** `evaluate.py` reports `missing_caught: 1.0` solely because the simulator checks `len(scans) != len(manifest)`—a camera-only array-length tautology. Real occluded bags require a load cell to detect missing items. Also note `probe_eval.py` selects `C` via 5-fold train CV, then calibrates the order threshold on 50% of `test` and evaluates on the remaining 50% (because train CV at 95.9% is overconfident relative to the 85.8% held-out store split).

### Part B — Simulated 10,000-Order Ops Extension (Anchored to CLIP ViT-B/16 Rates)

Assumptions (`ops_sim.py`, seed `42`): `30,000` orders/day across `140` stores (`2` stations/store @ `₹5,000` BOM = `₹14.0L` CAPEX), `1.2%` mis-pick rate (`35%` missing/extra, `25%` size swap, `40%` iso-weight swap), `₹350` avg mis-pick loss, `₹12` packer recheck friction, `₹0` local OCR, `₹0.04` VLM fallback.

| Configuration | Provenance | Clean Order Hard Stop | Halted / Day @ 30k | Overall Error Catch | Missing / Size / Iso Catch | Stage-2 VLM Cost | Net Monthly Savings | 140-Store Payback |
|---|---|---:|---:|---:|---|---:|---:|---:|
| 1. Vision Only (CLIP B/16 `thr=0.025`) | Anchored Sim | 5.08% | 1,505 / day | 39.8% | 0.0% / 68.4% / 60.4% | ₹0 | ₹9.12L | 46.1 days |
| 2. Vision + Load-Cell Scale | Simulated | 5.04% | 1,495 / day | 85.3% | 100.0% / 96.0% / 67.4% | ₹0 | ₹25.76L | 16.3 days |
| **3. Full 3-Stage Fusion (Scale + Manifest + OCR/VLM)** | **Simulated** | **0.79%** | **234 / day** | **96.3%** | **97.9% / 100.0% / 93.4%** | **₹688/mo** | **₹34.29L** | **12.2 days** |
| **4. Full 3-Stage Fusion — Offline Mode (Wi-Fi Outage)** | **Simulated** | **0.65%** | **192 / day** | **94.0%** | **97.9% / 100.0% / 88.5%** | **₹0/mo** | **₹33.63L** | **12.5 days** |

Result: **84.5% reduction in clean-order alert fatigue** (1,505 → 234 stops/day) with **₹688/month** cloud VLM spend across 30,000 daily orders—and **94.0% total error catch at ₹0 cloud spend** even during a dark-store Wi-Fi outage.

---

## Upstream Bin-Slotting Alerts (Measured Confusion Forensics)

From `results/probe_results_clip_vitb16.json`, **54 of all 111 CLIP ViT-B/16 test errors (48.6%)** come from just **5 directional same-brand pairs**. Rather than only flagging errors at the packing bench, PackCheck exports these pairs weekly so dark-store captains physically separate look-alike SKUs by ≥2 shelf bays:

| Expected SKU | Confused With (Look-Alike) | Test Errors (`n=111`) | Share of All Errors | Upstream Store Action |
|---|---|---:|---:|---|
| `Alpro-Shelf-Soy-Milk` | `Alpro-Fresh-Soy-Milk` | 16 | 14.4% | Separate by ≥2 bays + yellow shelf tag |
| `Alpro-Vanilla-Soyghurt` | `Alpro-Blueberry-Soyghurt` | 12 | 10.8% | Separate by ≥2 bays + front-facing label |
| `Bravo-Apple-Juice` | `Bravo-Orange-Juice` | 9 | 8.1% | Separate by ≥2 bays |
| `God-Morgon-Orange-Red-Grapefruit-Juice` | `God-Morgon-Red-Grapefruit-Juice` | 9 | 8.1% | Separate by ≥2 bays |
| `Alpro-Fresh-Soy-Milk` | `Alpro-Shelf-Soy-Milk` | 8 | 7.2% | Bidirectional with row 1 (`24/111 = 21.6%`) |

---

## Zero-Retraining SKU Enrollment (`catalog.py`)

D2C catalogs churn weekly (new serum strengths, festive gift packs, combo pouches). PackCheck keeps the frozen CLIP encoder untouched and enrolls new SKUs in ~30 seconds at dark-store inwarding:
1. Place SKU on the load-cell tray → capture `expected_weight_g` (`tol = max(8g, 3%)`).
2. Snap 5 angles → store normalized mean embedding in `SKURegistry` (online `update_prototype` refines it as verified packs accumulate).
3. Extract `label_tokens` (`["minimalist", "niacinamide", "5%", "30ml"]`) and link `sibling_group`.

---

## ~₹5,000 Edge Hardware BOM (Offline-First)

Runs on the packing bench's existing Windows/Linux/Android billing terminal; local SQLite queues Pack-Proof photos/receipts whenever Wi-Fi drops.

| Component | Purpose | Est. Cost (INR) |
|---|---|---:|
| 1080p Fixed-Focus USB Webcam | Overhead tote/drop capture | ₹1,800 |
| 10 kg Strain-Gauge Load Cell + HX711 | 24-bit ADC for incremental & net weight | ₹450 |
| ESP32-S3 Dev Board | Reads HX711 @ 80 Hz + drives LED/buzzer via USB | ₹550 |
| Acrylic Tray + Aluminium L-Arm | Rigid weighing pad + camera mount | ₹1,100 |
| RGB LED Tower + Piezo Buzzer | Zero-gaze Green/Red feedback | ₹350 |
| LED Ring Strip + Cables + Hardware | Shift-invariant bench lighting | ₹750 |
| **Total per Station** | **140 stores × 2 stations = ₹14.0L fleet CAPEX** | **₹5,000** |

---

## 14-Day Gurgaon Dark-Store Pilot & Kill Criteria

- **Days 1–3 (Passive Shadow Mode):** Mount 2 stations on a high-volume Gurgaon D2C bench with LEDs/buzzer off; capture 5–10 inwarding photos for top-200 SKUs and calibrate vibration/tare offsets.
- **Days 4–7 (Scale Guard Active + Vision Shadow):** Turn on Stage-0 weight alerts (missing items & size swaps only); export first weekly Bin-Slotting Alert to store captain.
- **Days 8–11 (Soft Alerts on Top-20 Look-Alikes):** Enable full 3-stage loop + Pack-Proof handover hashing on high-₹ confusable SKUs; measure cycle-time delta.
- **Days 12–14 (Go / No-Go Evaluation):**
  - **Kill Criteria (Halt Rollout):** Clean-order hard-stop FA `> 1.5%`, packing cycle-time regression `> 4.0 sec/order`, or load-cell drift `> ±15g` over a 12-hour shift.

---

## Repository Structure

```text
packcheck/
├── packcheck/
│   ├── embed.py          # [Baseline ML] Frozen DINOv2 / CLIP embedding extraction (requires torch/transformers)
│   ├── evaluate.py       # [Baseline ML] 1/5/10-shot nearest-prototype & baseline order checks
│   ├── probe_eval.py     # [Baseline ML] 31-class logistic probe (C via 5-fold CV; order thr on 50% test)
│   ├── catalog.py        # [Ops Engine] Zero-retraining SKURegistry, D2C preset, bin-slotting forensics
│   ├── verifier.py       # [Ops Engine] Stage-0 scale (incremental/batch-drop/fallback) + Stage-1/2 fusion
│   ├── pack_proof.py     # [Ops Engine] Canonical SHA-256 handover receipt + tamper verification
│   ├── ops_sim.py        # [Ops Engine] 10,000-order Monte Carlo ablation anchored to CLIP B/16 JSON
│   └── demo.py           # [Ops Engine] End-to-end terminal walkthrough (`python3 -m packcheck.demo`)
├── results/
│   ├── packcheck_results_dinov2_vits14.json   # Untouched measured baseline
│   ├── packcheck_results_clip_vitb32.json     # Untouched measured baseline
│   ├── probe_results_clip_vitb16.json         # Untouched measured baseline
│   └── ops_simulation_ablation.json           # Generated by packcheck/ops_sim.py
├── tests/
│   └── test_packcheck.py                      # Pure-stdlib unittest suite (Python 3.9+)
├── web/                                       # Bright-white zero-backend Vercel interactive demo
├── vercel.json
└── requirements.txt                           # Needed only to re-run baseline PyTorch embedding scripts
```

## Quickstart (Zero Extra Dependencies Required for Ops Engine & Tests)

```bash
# 1. Run the end-to-end CLI walkthrough (batch-drop, offline OCR, glare/offline fallback, Pack-Proof)
python3 -m packcheck.demo

# 2. Run the 10,000-order ops ablation simulation (pure Python 3.9+ stdlib)
python3 packcheck/ops_sim.py

# 3. Run the full unit test suite
python3 -m unittest discover -s tests -v

# 4. Preview the interactive web demo locally
python3 -m http.server 8765 --directory web
```

*(To re-run the original PyTorch embedding/probe experiments from scratch, install `requirements.txt` and clone `https://github.com/marcusklasson/GroceryStoreDataset`.)*

---

## Honest Limitations

1. **Public proxy dataset:** Measured accuracy (`85.8%` Top-1) comes from Swedish supermarket cartons (`GroceryStoreDataset`), not Indian D2C pouches/bottles, and train vs. test comes from different store visits in the same region (95.9% CV → 85.8% test).
2. **No physical load-cell or dark-store bench logs yet:** Stage-0 weight fusion, Stage-2 OCR/VLM recovery rates, and ₹ savings are modeled until the 14-day Gurgaon pilot runs.
3. **Single-crop assumption:** Stage 1 assumes an overhead tote crop (either drop-frame ROI as each item passes the camera or a lightweight detector before embedding).
