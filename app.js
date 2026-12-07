"use strict";

/* Pure-JS SHA-256 so Pack-Proof hashing works identically on https://, http://localhost, and file:// */
function sha256Hex(input) {
  const utf8 = unescape(encodeURIComponent(input));
  const bytes = [];
  for (let i = 0; i < utf8.length; i++) bytes.push(utf8.charCodeAt(i));

  const K = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
  ];
  const H = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
  ];

  const bitLen = bytes.length * 8;
  bytes.push(0x80);
  while ((bytes.length % 64) !== 56) bytes.push(0);
  const hi = Math.floor(bitLen / 0x100000000);
  const lo = bitLen >>> 0;
  for (let i = 3; i >= 0; i--) bytes.push((hi >>> (i * 8)) & 0xff);
  for (let i = 3; i >= 0; i--) bytes.push((lo >>> (i * 8)) & 0xff);

  const rrot = (v, n) => (v >>> n) | (v << (32 - n));
  const w = new Array(64);
  for (let off = 0; off < bytes.length; off += 64) {
    for (let i = 0; i < 16; i++) {
      w[i] = (bytes[off + i * 4] << 24) | (bytes[off + i * 4 + 1] << 16) | (bytes[off + i * 4 + 2] << 8) | bytes[off + i * 4 + 3];
    }
    for (let i = 16; i < 64; i++) {
      const s0 = rrot(w[i - 15], 7) ^ rrot(w[i - 15], 18) ^ (w[i - 15] >>> 3);
      const s1 = rrot(w[i - 2], 17) ^ rrot(w[i - 2], 19) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) | 0;
    }
    let [a, b, c, d, e, f, g, h] = H;
    for (let i = 0; i < 64; i++) {
      const S1 = rrot(e, 6) ^ rrot(e, 11) ^ rrot(e, 25);
      const ch = (e & f) ^ (~e & g);
      const t1 = (h + S1 + ch + K[i] + w[i]) | 0;
      const S0 = rrot(a, 2) ^ rrot(a, 13) ^ rrot(a, 22);
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const t2 = (S0 + maj) | 0;
      h = g; g = f; f = e; e = (d + t1) | 0;
      d = c; c = b; b = a; a = (t1 + t2) | 0;
    }
    H[0] = (H[0] + a) | 0; H[1] = (H[1] + b) | 0; H[2] = (H[2] + c) | 0; H[3] = (H[3] + d) | 0;
    H[4] = (H[4] + e) | 0; H[5] = (H[5] + f) | 0; H[6] = (H[6] + g) | 0; H[7] = (H[7] + h) | 0;
  }
  return H.map((x) => (x >>> 0).toString(16).padStart(8, "0")).join("");
}

function canonicalJson(obj) {
  if (Array.isArray(obj)) return "[" + obj.map(canonicalJson).join(",") + "]";
  if (obj !== null && typeof obj === "object") {
    const keys = Object.keys(obj).sort();
    return "{" + keys.map((k) => JSON.stringify(k) + ":" + canonicalJson(obj[k])).join(",") + "}";
  }
  return JSON.stringify(obj);
}

function svgEl(tag, attrs, text) {
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  Object.entries(attrs || {}).forEach(([k, v]) => n.setAttribute(k, String(v)));
  if (text !== undefined) n.textContent = text;
  return n;
}

/* Enrolled D2C Catalog (mirrors packcheck/catalog.py) */
const SKU_REGISTRY = [
  { id: "MIN-NIA-5-30", short: "Niac. 5%", brand: "Minimalist", name: "Minimalist Niacinamide 5% 30ml", weightG: 95, priceInr: 549, group: "minimalist_serum_30ml", color: "#0f172a", tokens: ["minimalist", "niacinamide", "5%", "30ml"] },
  { id: "MIN-NIA-10-30", short: "Niac. 10%", brand: "Minimalist", name: "Minimalist Niacinamide 10% 30ml", weightG: 95, priceInr: 599, group: "minimalist_serum_30ml", color: "#334155", tokens: ["minimalist", "niacinamide", "10%", "30ml"] },
  { id: "MIN-SAL-2-30", short: "Salicylic 2%", brand: "Minimalist", name: "Minimalist Salicylic 2% 30ml", weightG: 95, priceInr: 549, group: "minimalist_serum_30ml", color: "#475569", tokens: ["minimalist", "salicylic", "2%", "30ml"] },
  { id: "TWT-BAR-COCOA-52", short: "Cocoa 52g", brand: "Whole Truth", name: "The Whole Truth Double Cocoa 52g", weightG: 56, priceInr: 120, group: "twt_bar_52g", color: "#78350f", tokens: ["whole", "truth", "cocoa", "52g"] },
  { id: "TWT-BAR-COFFEE-52", short: "Coffee 52g", brand: "Whole Truth", name: "The Whole Truth Coffee Cocoa 52g", weightG: 56, priceInr: 120, group: "twt_bar_52g", color: "#92400e", tokens: ["whole", "truth", "coffee", "52g"] },
  { id: "TWT-BAR-PB-52", short: "Peanut 52g", brand: "Whole Truth", name: "The Whole Truth Peanut Butter 52g", weightG: 56, priceInr: 120, group: "twt_bar_52g", color: "#b45309", tokens: ["whole", "truth", "peanut", "52g"] },
  { id: "EPI-YOG-NAT-90", short: "Natural 90g", brand: "Epigamia", name: "Epigamia Greek Yogurt Natural 90g", weightG: 102, priceInr: 65, group: "epigamia_cup_90g", color: "#0369a1", tokens: ["epigamia", "natural", "90g"] },
  { id: "EPI-YOG-STR-90", short: "Strawb. 90g", brand: "Epigamia", name: "Epigamia Greek Yogurt Strawberry 90g", weightG: 102, priceInr: 70, group: "epigamia_cup_90g", color: "#be123c", tokens: ["epigamia", "strawberry", "90g"] },
  { id: "EPI-YOG-BLU-90", short: "Blueb. 90g", brand: "Epigamia", name: "Epigamia Greek Yogurt Blueberry 90g", weightG: 102, priceInr: 70, group: "epigamia_cup_90g", color: "#4338ca", tokens: ["epigamia", "blueberry", "90g"] },
  { id: "SO-CB-ORIG-200", short: "Orig. 200g", brand: "Sleepy Owl", name: "Sleepy Owl Cold Brew Original 200g", weightG: 225, priceInr: 350, group: "sleepy_owl_200g", color: "#1e3a8a", tokens: ["sleepy", "owl", "original", "200g"] },
  { id: "SO-CB-HAZ-200", short: "Hazelnut", brand: "Sleepy Owl", name: "Sleepy Owl Cold Brew Hazelnut 200g", weightG: 225, priceInr: 375, group: "sleepy_owl_200g", color: "#9a3412", tokens: ["sleepy", "owl", "hazelnut", "200g"] },
  { id: "SO-CB-ORIG-500", short: "Orig. 500g", brand: "Sleepy Owl", name: "Sleepy Owl Cold Brew Original 500g", weightG: 540, priceInr: 799, group: "sleepy_owl_200g", color: "#1d4ed8", tokens: ["sleepy", "owl", "original", "500g"] },
  { id: "RAW-VAL-250", short: "Orange 250", brand: "Raw Pressery", name: "Raw Pressery Valencia Orange 250ml", weightG: 275, priceInr: 90, group: "raw_pressery_juice", color: "#ea580c", tokens: ["raw", "valencia", "250ml"] },
  { id: "RAW-MIX-250", short: "Mixed 250", brand: "Raw Pressery", name: "Raw Pressery Mixed Fruit 250ml", weightG: 275, priceInr: 90, group: "raw_pressery_juice", color: "#db2777", tokens: ["raw", "mixed", "250ml"] },
  { id: "RAW-VAL-1000", short: "Orange 1L", brand: "Raw Pressery", name: "Raw Pressery Valencia Orange 1L", weightG: 1060, priceInr: 310, group: "raw_pressery_juice", color: "#c2410c", tokens: ["raw", "valencia", "1l"] },
  { id: "DRL-PUP-400", short: "Puppy 400g", brand: "Drools", name: "Drools Focus Puppy 400g", weightG: 425, priceInr: 220, group: "drools_dry_pack", color: "#047857", tokens: ["drools", "puppy", "400g"] },
  { id: "DRL-ADL-400", short: "Adult 400g", brand: "Drools", name: "Drools Focus Adult 400g", weightG: 425, priceInr: 220, group: "drools_dry_pack", color: "#0f766e", tokens: ["drools", "adult", "400g"] },
  { id: "DRL-PUP-1200", short: "Puppy 1.2kg", brand: "Drools", name: "Drools Focus Puppy 1.2kg", weightG: 1250, priceInr: 599, group: "drools_dry_pack", color: "#065f46", tokens: ["drools", "puppy", "1.2kg"] },
  { id: "Alpro-Shelf-Soy-Milk", short: "Shelf Soy 1L", brand: "Alpro (GSD)", name: "Alpro Shelf Soy Milk 1L", weightG: 1045, priceInr: 280, group: "alpro_soy_1l", color: "#0284c7", tokens: ["alpro", "soy", "original", "shelf"] },
  { id: "Alpro-Fresh-Soy-Milk", short: "Fresh Soy 1L", brand: "Alpro (GSD)", name: "Alpro Fresh Soy Milk 1L", weightG: 1045, priceInr: 280, group: "alpro_soy_1l", color: "#0369a1", tokens: ["alpro", "soy", "fresh", "chilled"] },
];

function findSku(id) {
  return SKU_REGISTRY.find((s) => s.id === id) || SKU_REGISTRY[0];
}

/* 6 Grounded Scenarios — live bench perturbation re-evaluates them dynamically */
const SCENARIOS = [
  {
    id: "clean-batch",
    title: "1. Clean 4-Item Order (Batch-Drop)",
    tag: "SIMULATED D2C",
    badgeClass: "badge-simulated",
    shortVerdict: "GREEN · 96 ms",
    orderId: "ZPP-GGN-90412",
    manifest: ["MIN-NIA-5-30", "TWT-BAR-COCOA-52", "EPI-YOG-NAT-90", "RAW-VAL-250"],
    packed: ["MIN-NIA-5-30", "TWT-BAR-COCOA-52", "EPI-YOG-NAT-90", "RAW-VAL-250"],
    focusIdx: 0,
    defaultDropMode: "batch_drop",
    defaultGlare: false,
    stage1Margin: 0.092,
    rivalSkuId: "MIN-NIA-10-30",
    ocrReadToken: "5%",
    expectedToken: "5%",
    vlmConfirmsExpected: true,
  },
  {
    id: "iso-ocr-swap",
    title: "2. Iso-Weight Swap: Minimalist 5% -> 10%",
    tag: "SIMULATED D2C",
    badgeClass: "badge-simulated",
    shortVerdict: "RED · OCR ₹0",
    orderId: "ZPP-GGN-90419",
    manifest: ["MIN-NIA-5-30", "SO-CB-ORIG-200"],
    packed: ["MIN-NIA-10-30", "SO-CB-ORIG-200"],
    focusIdx: 0,
    defaultDropMode: "incremental",
    defaultGlare: false,
    stage1Margin: 0.011,
    rivalSkuId: "MIN-NIA-10-30",
    ocrReadToken: "10%",
    expectedToken: "5%",
    vlmConfirmsExpected: false,
  },
  {
    id: "glare-vlm",
    title: "3. Foil Glare -> VLM Tie-Breaker",
    tag: "SIMULATED D2C",
    badgeClass: "badge-simulated",
    shortVerdict: "GREEN · ₹0.04",
    orderId: "ZPP-GGN-90425",
    manifest: ["EPI-YOG-BLU-90", "TWT-BAR-PB-52"],
    packed: ["EPI-YOG-BLU-90", "TWT-BAR-PB-52"],
    focusIdx: 0,
    defaultDropMode: "incremental",
    defaultGlare: true,
    stage1Margin: 0.019,
    rivalSkuId: "EPI-YOG-NAT-90",
    ocrReadToken: "blueberry",
    expectedToken: "blueberry",
    vlmConfirmsExpected: true,
  },
  {
    id: "size-swap-scale",
    title: "4. Size Swap: Raw Pressery 250ml -> 1L",
    tag: "SIMULATED D2C",
    badgeClass: "badge-simulated",
    shortVerdict: "RED · Scale 18 ms",
    orderId: "ZPP-GGN-90433",
    manifest: ["RAW-VAL-250", "TWT-BAR-COCOA-52"],
    packed: ["RAW-VAL-1000", "TWT-BAR-COCOA-52"],
    focusIdx: 0,
    defaultDropMode: "incremental",
    defaultGlare: false,
    stage1Margin: -0.045,
    rivalSkuId: "RAW-VAL-1000",
    ocrReadToken: "1l",
    expectedToken: "250ml",
    vlmConfirmsExpected: false,
  },
  {
    id: "missing-opaque",
    title: "5. Missing Drools 400g in Opaque Bag",
    tag: "SIMULATED D2C",
    badgeClass: "badge-simulated",
    shortVerdict: "RED · Scale 18 ms",
    orderId: "ZPP-GGN-90441",
    manifest: ["DRL-PUP-400", "SO-CB-ORIG-200"],
    packed: ["SO-CB-ORIG-200"],
    focusIdx: 0,
    defaultDropMode: "total_bag_fallback",
    defaultGlare: false,
    stage1Margin: 0.088,
    rivalSkuId: "DRL-ADL-400",
    ocrReadToken: "puppy",
    expectedToken: "puppy",
    vlmConfirmsExpected: true,
  },
  {
    id: "measured-alpro",
    title: "6. Real Dataset Failure: Alpro Shelf vs Fresh",
    tag: "MEASURED FAILURE",
    badgeClass: "badge-measured",
    shortVerdict: "RED · 24/111 Errs",
    orderId: "GSD-TEST-ALPRO-16",
    manifest: ["Alpro-Shelf-Soy-Milk"],
    packed: ["Alpro-Fresh-Soy-Milk"],
    focusIdx: 0,
    defaultDropMode: "incremental",
    defaultGlare: false,
    stage1Margin: -0.008,
    rivalSkuId: "Alpro-Fresh-Soy-Milk",
    ocrReadToken: "fresh",
    expectedToken: "shelf",
    vlmConfirmsExpected: false,
  },
];

const BIN_SLOTTING_PAIRS = [
  { expected: "Alpro-Shelf-Soy-Milk", confused: "Alpro-Fresh-Soy-Milk", count: 16, share: 14.4 },
  { expected: "Alpro-Vanilla-Soyghurt", confused: "Alpro-Blueberry-Soyghurt", count: 12, share: 10.8 },
  { expected: "Bravo-Apple-Juice", confused: "Bravo-Orange-Juice", count: 9, share: 8.1 },
  { expected: "God-Morgon-Orange-Red-Grapefruit-Juice", confused: "God-Morgon-Red-Grapefruit-Juice", count: 9, share: 8.1 },
  { expected: "Alpro-Fresh-Soy-Milk", confused: "Alpro-Shelf-Soy-Milk", count: 8, share: 7.2 },
];

let activeScenario = SCENARIOS[0];
let activeDropMode = activeScenario.defaultDropMode;
let tamperedProof = false;
let currentProof = null;

/* Real Client-Side Verifier Engine (mirrors packcheck/verifier.py) */
function evaluateScenario(sc, dropMode, glare, offline) {
  const manifestSkus = sc.manifest.map(findSku);
  const packedSkus = sc.packed.map(findSku);
  const expectedG = manifestSkus.reduce((s, k) => s + k.weightG, 0);
  const measuredG = packedSkus.reduce((s, k) => s + k.weightG, 0) + (sc.id === "clean-batch" ? 2 : 0);
  const deltaG = measuredG - expectedG;
  const combinedTol = Math.sqrt(manifestSkus.reduce((s, k) => {
    const t = Math.max(8, 0.03 * k.weightG);
    return s + t * t;
  }, 0));
  const bagTol = Math.round((combinedTol + 15) * 10) / 10;

  const steps = [];
  const scalePassed = Math.abs(deltaG) <= bagTol;
  const scaleDesc = !scalePassed
    ? `${deltaG < 0 ? "MISSING_ITEM_OR_SMALLER_SIZE" : "EXTRA_ITEM_OR_LARGER_SIZE"}: Measured ${measuredG}g vs expected ${expectedG}g (${deltaG > 0 ? "+" : ""}${deltaG}g, tol ±${bagTol}g).`
    : dropMode === "batch_drop" && manifestSkus.length >= 3
      ? `Batch-drop handful verified (combined tol sqrt(Σtol²)+6g) + total bag net weight ${measuredG}g vs ${expectedG}g.`
      : dropMode === "total_bag_fallback"
        ? `Rapid toss set scale_stable=False; degraded gracefully to total-bag net weight (${measuredG}g vs ${expectedG}g ±${bagTol}g).`
        : `All incremental drop steps + total bag net weight (${measuredG}g vs ${expectedG}g) within tolerance.`;

  steps.push({
    name: `Stage 0 · HX711 Load-Cell Scale (${dropMode})`,
    status: scalePassed ? "PASS" : "RED",
    ms: 18,
    detail: scaleDesc,
  });

  if (!scalePassed) {
    return {
      verdict: "RED",
      led: "red",
      buzzer: "BEEP 2kHz",
      headline: deltaG < 0 ? "RED — STOP PACKER (Underweight / Missing Item)" : "RED — STOP PACKER (Overweight / Size Swap)",
      sub: scaleDesc + " Caught deterministically before vision runs.",
      expectedG,
      measuredG,
      deltaG,
      bagTol,
      margin: sc.stage1Margin,
      latencyMs: 18,
      costInr: 0.0,
      stage2Triggered: false,
      ocrGlare: false,
      steps,
    };
  }

  const focusSku = manifestSkus[sc.focusIdx] || manifestSkus[0];
  const rivalSku = findSku(sc.rivalSkuId);
  const margin = sc.stage1Margin;

  if (margin >= 0.06) {
    steps.push({
      name: `Stage 1 · Manifest CLIP (${manifestSkus.length} items)`,
      status: "GREEN",
      ms: 42 + manifestSkus.length * 9,
      detail: `Closed-set margin ${margin >= 0 ? "+" : ""}${margin.toFixed(3)} >= +0.060 vs sibling ${rivalSku.id}. Zero Stage-2 calls.`,
    });
    return {
      verdict: "GREEN",
      led: "green",
      buzzer: "Silent",
      headline: "GREEN — AUTO-SEAL (0 Packer Friction)",
      sub: `Scale (${dropMode}) and manifest vision clear. Pack-Proof sealed automatically.`,
      expectedG,
      measuredG,
      deltaG,
      bagTol,
      margin,
      latencyMs: 18 + 42 + manifestSkus.length * 9,
      costInr: 0.0,
      stage2Triggered: false,
      ocrGlare: false,
      steps,
    };
  }

  // Amber zone -> Stage 2A Offline PaddleOCR
  steps.push({
    name: `Stage 1 · Manifest CLIP (${focusSku.id})`,
    status: "AMBER",
    ms: 42,
    detail: `Low margin (${margin >= 0 ? "+" : ""}${margin.toFixed(3)}) vs look-alike ${rivalSku.id}. Escalated silently to Stage 2A.`,
  });

  if (!glare) {
    const isMatch = sc.ocrReadToken === sc.expectedToken;
    steps.push({
      name: "Stage 2A · Offline PaddleOCR (Label Crop, ₹0)",
      status: isMatch ? "GREEN" : "RED",
      ms: 180,
      detail: isMatch
        ? `Matched expected token ['${sc.expectedToken}'] (0.91 conf). Suppressed false stop silently at Rs 0.00.`
        : `Detected sibling token ['${sc.ocrReadToken}'] instead of ['${sc.expectedToken}'] (0.91 conf). Cost: Rs 0.00.`,
    });
    return {
      verdict: isMatch ? "GREEN" : "RED",
      led: isMatch ? "green" : "red",
      buzzer: isMatch ? "Silent" : "BEEP 2kHz",
      headline: isMatch
        ? "GREEN — AMBER CLEARED OFFLINE BY LOCAL OCR"
        : `RED — STOP PACKER (Iso-Weight Swap: ${rivalSku.short})`,
      sub: isMatch
        ? "Scale passed; Stage-2A local PaddleOCR confirmed variant label offline with zero packer alert."
        : `Scale saw ~0g delta (iso-weight pair). Offline PaddleOCR read '${sc.ocrReadToken}' instead of '${sc.expectedToken}' at Rs 0.00.`,
      expectedG,
      measuredG,
      deltaG,
      bagTol,
      margin,
      latencyMs: 240,
      costInr: 0.0,
      stage2Triggered: true,
      ocrGlare: false,
      steps,
    };
  }

  // Glare breaks OCR -> Stage 2B VLM Fallback or Offline Cost-Weighted Gate
  steps.push({
    name: "Stage 2A · Offline PaddleOCR (Label Crop)",
    status: "FALLBACK",
    ms: 180,
    detail: "Specular foil glare degraded OCR (conf 0.31 < 0.65). Checking Stage 2B availability.",
  });

  if (!offline) {
    const isMatch = sc.vlmConfirmsExpected;
    steps.push({
      name: "Stage 2B · Lightweight VLM Tie-Breaker (₹0.04)",
      status: isMatch ? "GREEN" : "RED",
      ms: 350,
      detail: isMatch
        ? `Binary check [${focusSku.short} vs ${rivalSku.short}]: confirmed expected variant (94% conf). Suppressed false stop.`
        : `Binary check [${focusSku.short} vs ${rivalSku.short}]: flagged swap to ${rivalSku.short} (92% conf).`,
    });
    return {
      verdict: isMatch ? "GREEN" : "RED",
      led: isMatch ? "green" : "red",
      buzzer: isMatch ? "Silent" : "BEEP 2kHz",
      headline: isMatch
        ? "GREEN — ALERT SUPPRESSED BY STAGE 2B VLM"
        : "RED — STOP PACKER (VLM Caught Glare Swap)",
      sub: isMatch
        ? "Foil glare broke local OCR; single-crop VLM tie-breaker confirmed variant for Rs 0.04 without halting packer."
        : `Foil glare broke local OCR; VLM fallback caught ${rivalSku.short} swap for Rs 0.04.`,
      expectedG,
      measuredG,
      deltaG,
      bagTol,
      margin,
      latencyMs: 590,
      costInr: 0.04,
      stage2Triggered: true,
      ocrGlare: true,
      steps,
    };
  }

  // Offline Wi-Fi outage -> Cost-Weighted Risk Gate
  const pErr = Math.max(0.03, Math.min(0.95, 0.5 - margin * 4.5));
  const riskInr = pErr * (focusSku.priceInr + 85 + 150);
  const triggerRed = riskInr > 12 || margin < -0.02;
  steps.push({
    name: "Stage 2C · Offline Cost-Weighted Risk Gate (Wi-Fi Down)",
    status: triggerRed ? "RED" : "GREEN",
    ms: 2,
    detail: `Cloud VLM bypassed (offline). E[Loss] = ${(pErr * 100).toFixed(0)}% × (₹${focusSku.priceInr} + ₹85 rev + ₹150 churn) = ₹${riskInr.toFixed(0)} ${triggerRed ? ">" : "<="} ₹12 recheck.`,
  });
  return {
    verdict: triggerRed ? "RED" : "GREEN",
    led: triggerRed ? "red" : "green",
    buzzer: triggerRed ? "BEEP 2kHz" : "Silent",
    headline: triggerRed
      ? "RED — OFFLINE COST-RISK STOP (Wi-Fi Outage Fallback)"
      : "GREEN — LOW-RISK AMBIGUITY PASSED OFFLINE",
    sub: `Wi-Fi offline & foil glare broke OCR. Cost-weighted gate protected ₹${focusSku.priceInr} SKU (E[Loss] ₹${riskInr.toFixed(0)} > ₹12 friction) at Rs 0.00.`,
    expectedG,
    measuredG,
    deltaG,
    bagTol,
    margin,
    latencyMs: 242,
    costInr: 0.0,
    stage2Triggered: true,
    ocrGlare: true,
    steps,
  };
}

/* Render Overhead Camera SVG + Label-Band OCR Crop */
function renderCameraViewport(sc, res) {
  const svg = document.getElementById("cam-viewport");
  svg.replaceChildren();

  // Outer bench background + tote frame
  svg.appendChild(svgEl("rect", { x: 0, y: 0, width: 600, height: 220, fill: "#f8fafc" }));
  svg.appendChild(svgEl("rect", { x: 14, y: 14, width: 376, height: 192, rx: 10, fill: "#ffffff", stroke: "#cbd5e1", "stroke-width": 1.5, "stroke-dasharray": "5 3" }));
  svg.appendChild(svgEl("text", { x: 26, y: 33, "font-size": 10.5, "font-weight": 700, fill: "#64748b", class: "mono" }, `CAM-01 · 1080p OVERHEAD TOTE (${sc.orderId})`));

  const packedSkus = sc.packed.map(findSku);
  const manifestSkus = sc.manifest.map(findSku);
  const startX = 26;
  const itemW = Math.min(112, Math.floor((352 - (manifestSkus.length - 1) * 8) / Math.max(1, manifestSkus.length)));

  manifestSkus.forEach((mSku, idx) => {
    const pSku = packedSkus[idx];
    const x = startX + idx * (itemW + 8);
    const y = 50;
    const h = 136;

    if (!pSku) {
      // Missing item ghost outline
      svg.appendChild(svgEl("rect", { x, y, width: itemW, height: h, rx: 8, fill: "#fef2f2", stroke: "#ef4444", "stroke-width": 1.8, "stroke-dasharray": "4 3" }));
      svg.appendChild(svgEl("text", { x: x + itemW / 2, y: y + 64, "text-anchor": "middle", "font-size": 10, "font-weight": 700, fill: "#dc2626" }, "MISSING"));
      svg.appendChild(svgEl("text", { x: x + itemW / 2, y: y + 80, "text-anchor": "middle", "font-size": 9.5, fill: "#991b1b", class: "mono" }, `-${mSku.weightG}g`));
      return;
    }

    const isSwap = pSku.id !== mSku.id;
    const isFocus = idx === sc.focusIdx;
    const stroke = isSwap && res.verdict === "RED" ? "#dc2626" : isFocus ? "#2563eb" : "#cbd5e1";

    svg.appendChild(svgEl("rect", { x, y, width: itemW, height: h, rx: 8, fill: "#ffffff", stroke, "stroke-width": isFocus ? 2 : 1.2 }));
    svg.appendChild(svgEl("rect", { x, y, width: itemW, height: 22, rx: 7, fill: pSku.color }));
    svg.appendChild(svgEl("text", { x: x + itemW / 2, y: 65, "text-anchor": "middle", "font-size": 8.8, "font-weight": 700, fill: "#ffffff" }, pSku.brand.slice(0, 12)));
    svg.appendChild(svgEl("text", { x: x + itemW / 2, y: 92, "text-anchor": "middle", "font-size": 9.8, "font-weight": 700, fill: "#0f172a" }, pSku.short.slice(0, 12)));
    svg.appendChild(svgEl("text", { x: x + itemW / 2, y: 108, "text-anchor": "middle", "font-size": 9, fill: "#64748b", class: "mono" }, `${pSku.weightG}g · ₹${pSku.priceInr}`));

    // Label band box inside carton
    svg.appendChild(svgEl("rect", {
      x: x + 6, y: 120, width: itemW - 12, height: 28, rx: 4,
      fill: isSwap ? "#fef2f2" : "#eff6ff",
      stroke: isSwap ? "#fca5a5" : "#93c5fd",
    }));
    svg.appendChild(svgEl("text", {
      x: x + itemW / 2, y: 138, "text-anchor": "middle", "font-size": 9.5, "font-weight": 700,
      fill: isSwap ? "#b91c1c" : "#1d4ed8", class: "mono",
    }, (isFocus ? sc.ocrReadToken : pSku.tokens[pSku.tokens.length - 1]).toUpperCase()));

    if (isFocus && res.ocrGlare) {
      svg.appendChild(svgEl("polygon", { points: `${x + 4},118 ${x + itemW - 4},118 ${x + itemW - 12},152 ${x + 12},152`, fill: "rgba(255,255,255,0.72)" }));
      svg.appendChild(svgEl("text", { x: x + itemW / 2, y: 168, "text-anchor": "middle", "font-size": 9, "font-weight": 700, fill: "#d97706" }, "FOIL GLARE"));
    }
  });

  // Right Side Inset: Stage-2 Label-Band Crop Inspector
  svg.appendChild(svgEl("rect", { x: 404, y: 14, width: 182, height: 192, rx: 10, fill: "#ffffff", stroke: "#cbd5e1", "stroke-width": 1.3 }));
  svg.appendChild(svgEl("text", { x: 416, y: 33, "font-size": 10, "font-weight": 700, fill: "#475569", class: "mono" }, "STAGE-2 LABEL CROP"));

  if (!res.stage2Triggered) {
    svg.appendChild(svgEl("rect", { x: 418, y: 54, width: 154, height: 74, rx: 8, fill: "#f8fafc", stroke: "#e2e8f0" }));
    svg.appendChild(svgEl("text", { x: 495, y: 86, "text-anchor": "middle", "font-size": 11, "font-weight": 700, fill: "#059669" }, res.verdict === "RED" ? "STOPPED AT SCALE" : "SKIPPED (GREEN)"));
    svg.appendChild(svgEl("text", { x: 495, y: 104, "text-anchor": "middle", "font-size": 10, fill: "#64748b" }, res.verdict === "RED" ? "18 ms weight catch" : "0 ms · Rs 0.00"));
  } else {
    const isErr = res.verdict === "RED";
    svg.appendChild(svgEl("rect", { x: 418, y: 48, width: 154, height: 64, rx: 7, fill: res.ocrGlare ? "#fffbeb" : (isErr ? "#fef2f2" : "#ecfdf5"), stroke: res.ocrGlare ? "#fcd34d" : (isErr ? "#fca5a5" : "#6ee7b7") }));
    svg.appendChild(svgEl("text", { x: 495, y: 74, "text-anchor": "middle", "font-size": 14, "font-weight": 800, fill: "#0f172a", class: "mono" }, res.ocrGlare ? "GLARE [0.31]" : `"${sc.ocrReadToken.toUpperCase()}"`));
    svg.appendChild(svgEl("text", { x: 495, y: 96, "text-anchor": "middle", "font-size": 10, fill: "#475569", class: "mono" }, `Exp: "${sc.expectedToken.toUpperCase()}"`));
    svg.appendChild(svgEl("text", { x: 418, y: 136, "font-size": 10.5, "font-weight": 700, fill: "#0f172a" }, res.ocrGlare ? "Route: OCR -> VLM / Gate" : "Route: Offline PaddleOCR"));
    svg.appendChild(svgEl("text", { x: 418, y: 154, "font-size": 10.5, fill: "#475569", class: "mono" }, `Cloud Cost: Rs ${res.costInr.toFixed(2)}`));
    svg.appendChild(svgEl("text", { x: 418, y: 172, "font-size": 10.5, fill: isErr ? "#dc2626" : "#059669", "font-weight": 700 }, isErr ? "Action: Halt & Replace" : "Action: Auto-Seal Silent"));
  }
}

/* Render 80 Hz Load-Cell Step-Response Waveform */
function renderScaleWaveform(sc, res, dropMode) {
  const svg = document.getElementById("scale-waveform");
  svg.replaceChildren();
  const packedSkus = sc.packed.map(findSku);
  const maxW = Math.max(res.expectedG, res.measuredG, 200) * 1.15;
  const yOf = (g) => 72 - (g / maxW) * 58;

  // Expected tolerance band
  const yTop = yOf(res.expectedG + res.bagTol);
  const yBot = yOf(Math.max(0, res.expectedG - res.bagTol));
  svg.appendChild(svgEl("rect", { x: 8, y: yTop, width: 364, height: Math.max(4, yBot - yTop), fill: "#ecfdf5" }));
  svg.appendChild(svgEl("line", { x1: 8, y1: yOf(res.expectedG), x2: 372, y2: yOf(res.expectedG), stroke: "#10b981", "stroke-dasharray": "4 3", "stroke-width": 1 }));

  // Build step points
  const steps = [0];
  let cum = 0;
  if (dropMode === "batch_drop" && packedSkus.length >= 3) {
    cum += packedSkus[0].weightG; steps.push(cum);
    cum += packedSkus[1].weightG + packedSkus[2].weightG; steps.push(cum);
    for (let i = 3; i < packedSkus.length; i++) { cum += packedSkus[i].weightG; steps.push(cum); }
  } else {
    packedSkus.forEach((k) => { cum += k.weightG; steps.push(cum); });
  }
  if (steps[steps.length - 1] !== res.measuredG) steps[steps.length - 1] = res.measuredG;

  const segW = 340 / Math.max(1, steps.length);
  const pts = [];
  steps.forEach((g, idx) => {
    const x0 = 14 + idx * segW;
    const x1 = 14 + (idx + 1) * segW;
    const y = yOf(g);
    if (idx > 0) {
      // slight physical overshoot ring on drop impact
      const ring = dropMode === "total_bag_fallback" ? 11 : 4;
      pts.push(`${x0.toFixed(1)},${Math.max(6, y - ring).toFixed(1)}`);
      pts.push(`${(x0 + 8).toFixed(1)},${Math.min(76, y + ring * 0.5).toFixed(1)}`);
    }
    pts.push(`${(x0 + (idx > 0 ? 15 : 0)).toFixed(1)},${y.toFixed(1)}`);
    pts.push(`${x1.toFixed(1)},${y.toFixed(1)}`);
  });

  const strokeColor = Math.abs(res.deltaG) > res.bagTol ? "#dc2626" : "#2563eb";
  svg.appendChild(svgEl("polyline", { points: pts.join(" "), fill: "none", stroke: strokeColor, "stroke-width": 2.2, "stroke-linejoin": "round" }));
  svg.appendChild(svgEl("text", { x: 10, y: 12, "font-size": 9.5, fill: "#64748b", class: "mono" }, `Expected band: ${res.expectedG}g ±${res.bagTol}g`));
  svg.appendChild(svgEl("text", { x: 370, y: 83, "text-anchor": "end", "font-size": 9, fill: "#64748b", class: "mono" }, "Time (HX711 @ 80 Hz) ->"));
}

/* Pack Proof Helpers */
function buildProof(sc, res, dropMode, tampered) {
  const actualWeight = tampered ? Math.max(0, res.measuredG - 95) : res.measuredG;
  const body = {
    schema_version: "packcheck.pack_proof.v1",
    order_id: sc.orderId,
    store_id: "GGN-DS-04",
    station_id: "PACK-02",
    timestamp_utc: "2026-12-05T16:30:00Z",
    manifest_sku_ids: sc.manifest,
    manifest_sha256: sha256Hex(canonicalJson(sc.manifest)),
    expected_weight_g: res.expectedG,
    measured_weight_g: actualWeight,
    weight_delta_g: res.deltaG,
    scale_mode: dropMode,
    verdict: res.verdict,
    stage2_cost_inr: res.costInr,
    photo_sha256: sha256Hex(sc.orderId + ":tote-frame"),
  };
  const originalBody = Object.assign({}, body, { measured_weight_g: res.measuredG });
  return Object.assign({}, body, { record_sha256: sha256Hex(canonicalJson(originalBody)) });
}

function verifyProofObj(rec) {
  if (sha256Hex(canonicalJson(rec.manifest_sku_ids)) !== rec.manifest_sha256) {
    return { ok: false, msg: "TAMPERED: manifest_sha256 mismatch" };
  }
  const clone = {};
  Object.keys(rec).forEach((k) => { if (k !== "record_sha256") clone[k] = rec[k]; });
  if (sha256Hex(canonicalJson(clone)) !== rec.record_sha256) {
    return { ok: false, msg: "TAMPERED: record_sha256 mismatch (weight altered post-seal)" };
  }
  return { ok: true, msg: "VERIFIED: Pack-Proof SHA-256 intact" };
}

/* Render Tab 1 */
function renderScenarios() {
  const host = document.getElementById("scenario-list");
  host.replaceChildren();
  SCENARIOS.forEach((sc) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "scenario-btn" + (sc.id === activeScenario.id ? " active" : "");

    const title = document.createElement("span");
    title.className = "scenario-title";
    title.textContent = sc.title;

    const meta = document.createElement("div");
    meta.className = "scenario-meta";

    const tag = document.createElement("span");
    tag.className = "badge " + sc.badgeClass;
    tag.textContent = sc.tag;

    const shortV = document.createElement("span");
    shortV.className = "mono";
    shortV.textContent = sc.shortVerdict;

    meta.append(tag, shortV);
    btn.append(title, meta);
    btn.addEventListener("click", () => {
      activeScenario = sc;
      activeDropMode = sc.defaultDropMode;
      document.getElementById("bench-glare").checked = sc.defaultGlare;
      document.getElementById("bench-offline").checked = false;
      tamperedProof = false;
      syncDropModeButtons();
      renderScenarios();
      renderStation();
    });
    host.appendChild(btn);
  });
}

function syncDropModeButtons() {
  document.querySelectorAll(".seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.dropMode === activeDropMode);
  });
}

function renderStation() {
  const glare = document.getElementById("bench-glare").checked;
  const offline = document.getElementById("bench-offline").checked;
  const res = evaluateScenario(activeScenario, activeDropMode, glare, offline);

  const prov = document.getElementById("scenario-provenance-badge");
  prov.className = "badge " + activeScenario.badgeClass;
  prov.textContent = activeScenario.tag;

  // Visual camera & scale waveform
  renderCameraViewport(activeScenario, res);
  renderScaleWaveform(activeScenario, res, activeDropMode);

  // Digital scale readout + LED Tower
  document.getElementById("scale-readout").textContent = `${res.measuredG.toFixed(1)} g`;
  document.getElementById("scale-expected").textContent = `Exp: ${res.expectedG.toFixed(1)} g (±${res.bagTol}g)`;
  const dPill = document.getElementById("scale-delta-pill");
  const scaleOk = Math.abs(res.deltaG) <= res.bagTol;
  dPill.className = "badge " + (scaleOk ? "badge-green" : "badge-red");
  dPill.textContent = `${res.deltaG >= 0 ? "+" : ""}${res.deltaG.toFixed(1)}g ${scaleOk ? "OK" : "FAIL"}`;

  document.getElementById("lamp-green").classList.toggle("on", res.led === "green");
  document.getElementById("lamp-amber").classList.toggle("on", res.stage2Triggered);
  document.getElementById("lamp-red").classList.toggle("on", res.led === "red");

  const ledLabel = document.getElementById("led-label");
  ledLabel.textContent = res.verdict === "GREEN" ? "AUTO-SEAL" : "HARD STOP";
  ledLabel.style.color = res.verdict === "GREEN" ? "var(--green)" : "var(--red)";
  const buz = document.getElementById("buzzer-label");
  buz.textContent = `Buzzer: ${res.buzzer}`;
  buz.className = "badge " + (res.verdict === "RED" ? "badge-red" : "");

  // Margin Meter (-0.08 to +0.14 -> 0% to 100%)
  const clamped = Math.max(-0.08, Math.min(0.14, res.margin));
  const pct = ((clamped + 0.08) / 0.22) * 100;
  document.getElementById("margin-marker").style.left = pct.toFixed(1) + "%";
  const mZone = res.margin >= 0.06 ? "GREEN" : "AMBER -> STAGE 2";
  document.getElementById("margin-readout").textContent = `${res.margin >= 0 ? "+" : ""}${res.margin.toFixed(3)} (${mZone})`;

  // Verdict & Trace
  const banner = document.getElementById("verdict-banner");
  banner.className = "verdict-box " + (res.verdict === "GREEN" ? "green" : "red");
  document.getElementById("verdict-headline").textContent = res.headline;
  document.getElementById("verdict-sub").textContent = res.sub;
  document.getElementById("verdict-metrics").textContent = `${res.latencyMs} ms · ₹${res.costInr.toFixed(2)}`;

  const traceHost = document.getElementById("trace-steps");
  traceHost.replaceChildren();
  res.steps.forEach((st) => {
    const row = document.createElement("div");
    row.className = "trace-step";
    const left = document.createElement("div");
    const name = document.createElement("div"); name.className = "trace-name"; name.textContent = st.name;
    const det = document.createElement("div"); det.className = "trace-detail"; det.textContent = st.detail;
    left.append(name, det);

    const right = document.createElement("div"); right.className = "trace-right";
    const pill = document.createElement("span");
    pill.className = "badge " + (st.status === "RED" ? "badge-red" : (st.status === "AMBER" || st.status === "FALLBACK" ? "badge-simulated" : "badge-green"));
    pill.textContent = st.status;
    const ms = document.createElement("div");
    ms.className = "mono"; ms.style.fontSize = "11px"; ms.style.marginTop = "4px"; ms.textContent = `${st.ms} ms`;
    right.append(pill, ms);
    row.append(left, right);
    traceHost.appendChild(row);
  });

  // Pack-Proof
  currentProof = buildProof(activeScenario, res, activeDropMode, tamperedProof);
  const chk = verifyProofObj(currentProof);
  const pStatus = document.getElementById("proof-status");
  pStatus.className = "badge " + (chk.ok ? "badge-green" : "badge-red");
  pStatus.textContent = chk.msg;
  document.getElementById("proof-json").textContent = JSON.stringify(currentProof, null, 2);
}

/* Tab 2: Alert Fatigue & Economics */
function updateEconomics() {
  const dailyOrders = Number(document.getElementById("sl-orders").value);
  const errRate = Number(document.getElementById("sl-err").value) / 100;
  const mispickLoss = Number(document.getElementById("sl-loss").value);
  const recheckCost = Number(document.getElementById("sl-recheck").value);
  const vlmShare = Number(document.getElementById("sl-vlm-share").value) / 100;

  const useScale = document.getElementById("chk-scale").checked;
  const useOcr = document.getElementById("chk-ocr").checked;
  const useVlm = document.getElementById("chk-vlm").checked;
  const offline = document.getElementById("chk-offline").checked;

  document.getElementById("val-orders").textContent = dailyOrders.toLocaleString("en-IN");
  document.getElementById("val-err").textContent = (errRate * 100).toFixed(1) + "%";
  document.getElementById("val-loss").textContent = "₹" + mispickLoss;
  document.getElementById("val-recheck").textContent = "₹" + recheckCost;
  document.getElementById("val-vlm-share").textContent = Math.round(vlmShare * 100) + "%";

  const scaleFa = useScale ? 0.003 : 0.0;
  const amberRate = 0.085;
  let cleanFa = scaleFa;
  let vlmCallsPerOrder = 0;

  if (!useOcr && !useVlm) {
    cleanFa += 0.0508 * (useScale ? 0.994 : 1.0);
  } else {
    const ocrShare = useOcr ? (1 - vlmShare) : 0;
    const remShare = 1 - ocrShare;
    const vlmActive = useVlm && !offline;
    cleanFa += amberRate * (ocrShare * 0.05 + remShare * (vlmActive ? 0.14 : 0.08));
    if (vlmActive) vlmCallsPerOrder = amberRate * remShare;
  }

  const missingCatch = useScale ? 0.98 : 0.0;
  const sizeCatch = useScale ? 0.985 : 0.668;
  let isoCatch = 0.668;
  if (useOcr || (useVlm && !offline)) {
    const ocrShare = useOcr ? (1 - vlmShare) : 0;
    const remShare = 1 - ocrShare;
    const vlmActive = useVlm && !offline;
    isoCatch = 0.25 + 0.75 * (ocrShare * 0.88 + remShare * (vlmActive ? 0.92 : 0.50));
  }
  const overallCatch = 0.35 * missingCatch + 0.25 * sizeCatch + 0.40 * isoCatch;

  const cleanHalted = Math.round(dailyOrders * (1 - errRate) * cleanFa);
  const visionOnlyHalted = Math.round(dailyOrders * (1 - errRate) * 0.0508);
  const offlineHalted = Math.round(dailyOrders * (1 - errRate) * 0.0065);
  const totalStops = cleanHalted + Math.round(dailyOrders * errRate * overallCatch);

  const monthlyVlm = dailyOrders * vlmCallsPerOrder * 0.04 * 30;
  const monthlyPrevented = dailyOrders * errRate * overallCatch * mispickLoss * 30;
  const monthlyFriction = totalStops * recheckCost * 30;
  const netMonthly = monthlyPrevented - monthlyFriction - monthlyVlm;
  const fleetCapex = 140 * 2 * 5000;
  const paybackDays = netMonthly > 0 ? fleetCapex / (netMonthly / 30) : null;

  document.getElementById("eco-halted").textContent = cleanHalted.toLocaleString("en-IN");
  document.getElementById("eco-halted-sub").textContent = `vs ${visionOnlyHalted.toLocaleString("en-IN")}/day Vision-Only`;
  document.getElementById("eco-catch").textContent = (overallCatch * 100).toFixed(1) + "%";
  document.getElementById("eco-compute").textContent = "₹" + Math.round(monthlyVlm).toLocaleString("en-IN");
  document.getElementById("eco-compute-sub").textContent = offline ? "Offline: VLM paused (₹0)" : "Local OCR ₹0 + VLM ₹0.04/call";
  document.getElementById("eco-savings").textContent = "₹" + (netMonthly / 100000).toFixed(1) + "L";
  document.getElementById("eco-payback").textContent = paybackDays ? `140-store payback: ${paybackDays.toFixed(1)} days` : "Net negative under current settings";

  renderFatigueChart(visionOnlyHalted, cleanHalted, offlineHalted);
  renderWaterfallChart(monthlyPrevented, monthlyFriction, monthlyVlm, netMonthly, paybackDays);
}

function renderFatigueChart(vOnly, cur, offlineRef) {
  const svg = document.getElementById("eco-fatigue-chart");
  svg.replaceChildren();
  const maxVal = Math.max(vOnly, cur, 600);
  const xStart = 128;
  const barMax = 290;
  const scaleX = (v) => xStart + (v / maxVal) * barMax;

  // 500/day Alert Fatigue Danger Cliff
  const cliffX = scaleX(500);
  svg.appendChild(svgEl("rect", { x: cliffX, y: 12, width: Math.max(0, xStart + barMax + 60 - cliffX), height: 145, fill: "#fef2f2", opacity: 0.7 }));
  svg.appendChild(svgEl("line", { x1: cliffX, y1: 12, x2: cliffX, y2: 158, stroke: "#dc2626", "stroke-dasharray": "4 3", "stroke-width": 1.3 }));
  svg.appendChild(svgEl("text", { x: cliffX + 4, y: 24, "font-size": 10, "font-weight": 700, fill: "#dc2626" }, "500/d Fatigue Cliff"));

  const rows = [
    { label: "Vision-Only (B/16)", val: vOnly, fill: "#94a3b8", textFill: "#475569" },
    { label: "Active Stack", val: cur, fill: cur > 500 ? "#dc2626" : "#059669", textFill: cur > 500 ? "#dc2626" : "#059669" },
    { label: "Offline Mode (₹0)", val: offlineRef, fill: "#2563eb", textFill: "#1d4ed8" },
  ];
  rows.forEach((r, idx) => {
    const y = 44 + idx * 38;
    const w = Math.max(6, (r.val / maxVal) * barMax);
    svg.appendChild(svgEl("text", { x: 10, y: y + 14, "font-size": 11.5, "font-weight": idx === 1 ? 700 : 500, fill: "#0f172a" }, r.label));
    svg.appendChild(svgEl("rect", { x: xStart, y, width: w, height: 20, rx: 5, fill: r.fill }));
    svg.appendChild(svgEl("text", { x: xStart + w + 7, y: y + 14, "font-size": 11.5, "font-weight": 700, fill: r.textFill, class: "mono" }, `${r.val.toLocaleString("en-IN")}/d`));
  });

  svg.appendChild(svgEl("text", { x: 10, y: 176, "font-size": 9.8, fill: "#64748b" }, "Compounding bag FA = 1 − p^k (k=5.5). Silent Stage-2 keeps hard stops safely in the green zone."));
}

function renderWaterfallChart(prevented, friction, vlm, net, paybackDays) {
  const svg = document.getElementById("eco-waterfall-chart");
  svg.replaceChildren();
  const maxRs = Math.max(prevented, Math.abs(net), 100000);
  const xStart = 148;
  const barMax = 250;

  const items = [
    { label: "Mis-Picks Prevented", val: prevented, sign: "+", fill: "#059669" },
    { label: "Packer Recheck Cost", val: friction, sign: "−", fill: "#f59e0b" },
    { label: "Stage-2 VLM Compute", val: vlm, sign: "−", fill: "#64748b" },
    { label: "Net Monthly Savings", val: Math.max(0, net), sign: "=", fill: net >= 0 ? "#2563eb" : "#dc2626" },
  ];

  items.forEach((it, idx) => {
    const y = 16 + idx * 34;
    const w = Math.max(4, (it.val / maxRs) * barMax);
    svg.appendChild(svgEl("text", { x: 10, y: y + 13, "font-size": 11.5, "font-weight": idx === 3 ? 700 : 500, fill: "#0f172a" }, it.label));
    svg.appendChild(svgEl("rect", { x: xStart, y, width: w, height: 18, rx: 4, fill: it.fill }));
    const fmt = it.val >= 100000 ? `${it.sign}₹${(it.val / 100000).toFixed(2)}L` : `${it.sign}₹${Math.round(it.val).toLocaleString("en-IN")}`;
    svg.appendChild(svgEl("text", { x: xStart + w + 7, y: y + 13, "font-size": 11, "font-weight": 700, fill: "#0f172a", class: "mono" }, fmt));
  });

  // Payback bar
  svg.appendChild(svgEl("line", { x1: 10, y1: 156, x2: 490, y2: 156, stroke: "#e2e8f0" }));
  svg.appendChild(svgEl("text", { x: 10, y: 178, "font-size": 11.5, "font-weight": 700, fill: "#0f172a" },
    paybackDays ? `140-Store Hardware Payback: ${paybackDays.toFixed(1)} days (₹14.0L fleet CAPEX)` : "Payback: Net negative under current settings"
  ));
}

/* Tab 3 Visuals: Measured Onboarding Curve + Shelf Planogram + Bin-Slotting Table */
function renderOnboardingCurve() {
  const svg = document.getElementById("onboarding-chart");
  svg.replaceChildren();
  const points = [
    { label: "DINOv2\n1-shot", val: 32.0, fill: "#94a3b8" },
    { label: "DINOv2\n10-shot", val: 44.7, fill: "#94a3b8" },
    { label: "CLIP B/32\n1 Studio", val: 50.8, fill: "#60a5fa" },
    { label: "CLIP B/32\n5 Store", val: 64.8, fill: "#3b82f6" },
    { label: "CLIP B/32\n10 Store", val: 70.2, fill: "#2563eb" },
    { label: "CLIP B/16\nTop-1", val: 85.8, fill: "#059669" },
    { label: "CLIP B/16\nTop-3", val: 98.6, fill: "#047857" },
  ];

  // Gridlines
  [25, 50, 75, 100].forEach((g) => {
    const y = 165 - (g / 100) * 140;
    svg.appendChild(svgEl("line", { x1: 36, y1: y, x2: 506, y2: y, stroke: "#f1f5f9" }));
    svg.appendChild(svgEl("text", { x: 30, y: y + 3, "text-anchor": "end", "font-size": 9.5, fill: "#64748b", class: "mono" }, g + "%"));
  });

  const barW = 46;
  const gap = 20;
  points.forEach((pt, idx) => {
    const x = 48 + idx * (barW + gap);
    const h = (pt.val / 100) * 140;
    const y = 165 - h;
    svg.appendChild(svgEl("rect", { x, y, width: barW, height: h, rx: 5, fill: pt.fill }));
    svg.appendChild(svgEl("text", { x: x + barW / 2, y: y - 5, "text-anchor": "middle", "font-size": 10.5, "font-weight": 700, fill: "#0f172a", class: "mono" }, pt.val.toFixed(1) + "%"));
    const lines = pt.label.split("\n");
    lines.forEach((ln, li) => {
      svg.appendChild(svgEl("text", { x: x + barW / 2, y: 181 + li * 12, "text-anchor": "middle", "font-size": 9.5, fill: "#475569" }, ln));
    });
  });
}

function renderPlanogramSvg() {
  const svg = document.getElementById("planogram-svg");
  svg.replaceChildren();

  // BEFORE panel
  svg.appendChild(svgEl("rect", { x: 8, y: 10, width: 244, height: 192, rx: 8, fill: "#fef2f2", stroke: "#fecaca" }));
  svg.appendChild(svgEl("text", { x: 20, y: 30, "font-size": 11, "font-weight": 700, fill: "#dc2626" }, "BEFORE: Adjacent Look-Alikes"));
  svg.appendChild(svgEl("rect", { x: 24, y: 46, width: 98, height: 86, rx: 6, fill: "#ffffff", stroke: "#ef4444", "stroke-width": 1.6 }));
  svg.appendChild(svgEl("text", { x: 73, y: 78, "text-anchor": "middle", "font-size": 10.5, "font-weight": 700, fill: "#0f172a" }, "Alpro Shelf"));
  svg.appendChild(svgEl("text", { x: 73, y: 95, "text-anchor": "middle", "font-size": 9.5, fill: "#64748b", class: "mono" }, "Bay A-01"));

  svg.appendChild(svgEl("rect", { x: 132, y: 46, width: 98, height: 86, rx: 6, fill: "#ffffff", stroke: "#ef4444", "stroke-width": 1.6 }));
  svg.appendChild(svgEl("text", { x: 181, y: 78, "text-anchor": "middle", "font-size": 10.5, "font-weight": 700, fill: "#0f172a" }, "Alpro Fresh"));
  svg.appendChild(svgEl("text", { x: 181, y: 95, "text-anchor": "middle", "font-size": 9.5, fill: "#64748b", class: "mono" }, "Bay A-02"));
  svg.appendChild(svgEl("text", { x: 130, y: 158, "text-anchor": "middle", "font-size": 10.5, "font-weight": 700, fill: "#b91c1c" }, "24 / 111 measured errors (21.6%)"));
  svg.appendChild(svgEl("text", { x: 130, y: 175, "text-anchor": "middle", "font-size": 10, fill: "#7f1d1d" }, "Fast picker reaches 10 cm left -> swap"));

  // AFTER panel
  svg.appendChild(svgEl("rect", { x: 268, y: 10, width: 244, height: 192, rx: 8, fill: "#ecfdf5", stroke: "#a7f3d0" }));
  svg.appendChild(svgEl("text", { x: 280, y: 30, "font-size": 11, "font-weight": 700, fill: "#059669" }, "AFTER: >=2-Bay Physical Buffer"));
  svg.appendChild(svgEl("rect", { x: 280, y: 46, width: 66, height: 86, rx: 6, fill: "#ffffff", stroke: "#059669", "stroke-width": 1.6 }));
  svg.appendChild(svgEl("text", { x: 313, y: 78, "text-anchor": "middle", "font-size": 9.5, "font-weight": 700, fill: "#0f172a" }, "Alpro"));
  svg.appendChild(svgEl("text", { x: 313, y: 92, "text-anchor": "middle", "font-size": 9.5, "font-weight": 700, fill: "#059669" }, "SHELF"));
  svg.appendChild(svgEl("text", { x: 313, y: 112, "text-anchor": "middle", "font-size": 8.5, fill: "#64748b", class: "mono" }, "A-01"));

  svg.appendChild(svgEl("rect", { x: 355, y: 46, width: 70, height: 86, rx: 6, fill: "#f1f5f9", stroke: "#cbd5e1", "stroke-dasharray": "3 3" }));
  svg.appendChild(svgEl("text", { x: 390, y: 86, "text-anchor": "middle", "font-size": 9.5, "font-weight": 700, fill: "#475569" }, "BUFFER"));
  svg.appendChild(svgEl("text", { x: 390, y: 102, "text-anchor": "middle", "font-size": 8.5, fill: "#64748b" }, "Oats / Pasta"));

  svg.appendChild(svgEl("rect", { x: 434, y: 46, width: 66, height: 86, rx: 6, fill: "#ffffff", stroke: "#2563eb", "stroke-width": 1.6 }));
  svg.appendChild(svgEl("text", { x: 467, y: 78, "text-anchor": "middle", "font-size": 9.5, "font-weight": 700, fill: "#0f172a" }, "Alpro"));
  svg.appendChild(svgEl("text", { x: 467, y: 92, "text-anchor": "middle", "font-size": 9.5, "font-weight": 700, fill: "#2563eb" }, "FRESH"));
  svg.appendChild(svgEl("text", { x: 467, y: 112, "text-anchor": "middle", "font-size": 8.5, fill: "#64748b", class: "mono" }, "A-04"));

  svg.appendChild(svgEl("text", { x: 390, y: 158, "text-anchor": "middle", "font-size": 10.5, "font-weight": 700, fill: "#065f46" }, "Prevents mis-picks upstream"));
  svg.appendChild(svgEl("text", { x: 390, y: 175, "text-anchor": "middle", "font-size": 10, fill: "#047857" }, "Weekly CSV auto-exported from PackCheck"));
}

function renderBinSlottingTable() {
  const host = document.getElementById("bin-slotting-table");
  const wrap = document.createElement("div");
  wrap.className = "table-wrap";
  const table = document.createElement("table");
  const thead = document.createElement("thead");
  const hr = document.createElement("tr");
  ["Expected SKU", "Confused With (Look-Alike)", "Errors (n=111)", "Share", "Recommended Dark-Store Action"].forEach((h) => {
    const th = document.createElement("th"); th.scope = "col"; th.textContent = h; hr.appendChild(th);
  });
  thead.appendChild(hr);

  const tbody = document.createElement("tbody");
  BIN_SLOTTING_PAIRS.forEach((p) => {
    const tr = document.createElement("tr");
    const td1 = document.createElement("td"); td1.className = "mono"; td1.textContent = p.expected;
    const td2 = document.createElement("td"); td2.className = "mono"; td2.textContent = p.confused;
    const td3 = document.createElement("td"); td3.className = "mono"; td3.textContent = String(p.count);
    const td4 = document.createElement("td");
    const pct = document.createElement("span"); pct.className = "mono"; pct.textContent = p.share.toFixed(1) + "%";
    const track = document.createElement("div"); track.className = "bar-track";
    const fill = document.createElement("div"); fill.className = "bar-fill"; fill.style.width = Math.min(100, p.share * 5) + "%";
    track.appendChild(fill);
    td4.append(pct, track);
    const td5 = document.createElement("td"); td5.textContent = "Separate >=2 bays apart + high-contrast variant bin tag";
    tr.append(td1, td2, td3, td4, td5);
    tbody.appendChild(tr);
  });
  table.append(thead, tbody);
  wrap.appendChild(table);
  host.replaceChildren(wrap);
}

/* Tab 4 Visual: Edge Hardware Wiring Schematic SVG */
function renderEdgeArchitectureSvg() {
  const svg = document.getElementById("edge-arch-svg");
  svg.replaceChildren();

  const box = (x, y, w, h, title, sub, fill, stroke) => {
    svg.appendChild(svgEl("rect", { x, y, width: w, height: h, rx: 9, fill, stroke, "stroke-width": 1.5 }));
    svg.appendChild(svgEl("text", { x: x + 12, y: y + 23, "font-size": 12, "font-weight": 700, fill: "#0f172a" }, title));
    sub.forEach((line, i) => {
      svg.appendChild(svgEl("text", { x: x + 12, y: y + 41 + i * 15, "font-size": 10.5, fill: "#475569", class: i === 1 ? "mono" : "" }, line));
    });
  };
  const arrow = (x1, y1, x2, y2, label) => {
    svg.appendChild(svgEl("line", { x1, y1, x2, y2, stroke: "#64748b", "stroke-width": 1.6 }));
    svg.appendChild(svgEl("polygon", { points: `${x2},${y2} ${x2 - 7},${y2 - 4} ${x2 - 7},${y2 + 4}`, fill: "#64748b" }));
    if (label) svg.appendChild(svgEl("text", { x: (x1 + x2) / 2, y: y1 - 6, "text-anchor": "middle", "font-size": 9.5, fill: "#64748b", class: "mono" }, label));
  };

  box(12, 16, 200, 68, "1080p Overhead Webcam", ["Fixed drop-zone frame", "USB UVC · ₹1,800"], "#ffffff", "#cbd5e1");
  box(12, 102, 200, 68, "10kg Load Cell + HX711", ["ESP32-S3 @ 80 Hz", "USB-CDC · ₹1,000"], "#ffffff", "#cbd5e1");

  arrow(212, 50, 278, 72, "UVC");
  arrow(212, 136, 278, 114, "80 Hz");

  box(282, 24, 305, 138, "Existing Packing Terminal (Offline-First)", [
    "Stage 0: Incremental / Batch-Drop Scale (18 ms)",
    "Stage 1: Frozen CLIP Manifest Margin",
    "Stage 2A: Local PaddleOCR on Amber Crops (₹0)",
    "SQLite: SKU Prototypes + Pack-Proof SHA-256 Queue",
  ], "#eff6ff", "#93c5fd");

  arrow(587, 62, 658, 50, "GPIO/USB");
  arrow(587, 124, 658, 136, "Async");

  box(662, 16, 196, 68, "RGB LED + Piezo Buzzer", ["Zero-gaze Green / Red", "Hard Stop <1% · ₹350"], "#ecfdf5", "#6ee7b7");
  box(662, 102, 196, 68, "Optional Cloud (Non-Blocking)", ["Stage 2B VLM Glare (₹0.04)", "Async Pack-Proof Upload"], "#fffbeb", "#fcd34d");

  arrow(858, 136, 912, 136, "");
  box(916, 96, 172, 74, "Ops & Brand Disputes", ["Weekly Bin-Slotting CSV", "Rider Handover Audit"], "#f8fafc", "#cbd5e1");
}

/* Downloads */
function downloadFile(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 500);
}

/* Tabs with Keyboard Arrow Navigation */
function setupTabs() {
  const buttons = Array.from(document.querySelectorAll(".tab-btn"));
  const panels = Array.from(document.querySelectorAll(".panel"));
  const activate = (btn) => {
    buttons.forEach((b) => b.setAttribute("aria-selected", b === btn ? "true" : "false"));
    const targetId = btn.getAttribute("aria-controls");
    panels.forEach((p) => { p.hidden = p.id !== targetId; });
  };
  buttons.forEach((btn, idx) => {
    btn.addEventListener("click", () => activate(btn));
    btn.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") { const next = buttons[(idx + 1) % buttons.length]; activate(next); next.focus(); }
      if (e.key === "ArrowLeft") { const prev = buttons[(idx - 1 + buttons.length) % buttons.length]; activate(prev); prev.focus(); }
    });
  });
}

/* Enroll New SKU Dialog */
function setupEnrollmentDialog() {
  const dialog = document.getElementById("enroll-dialog");
  document.getElementById("open-enroll-btn").addEventListener("click", () => {
    if (typeof dialog.showModal === "function") dialog.showModal();
  });
  document.getElementById("close-enroll-btn").addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", (e) => { if (e.target === dialog) dialog.close(); });

  document.getElementById("enroll-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const skuId = document.getElementById("new-sku-id").value.trim().toUpperCase();
    const skuName = document.getElementById("new-sku-name").value.trim();
    const group = document.getElementById("new-sku-group").value;
    const weightG = Math.max(10, Number(document.getElementById("new-sku-weight").value));
    const priceInr = Math.max(10, Number(document.getElementById("new-sku-price").value));
    const tokens = document.getElementById("new-sku-tokens").value.split(",").map((s) => s.trim().toLowerCase()).filter(Boolean);
    if (!skuId || !skuName) return;

    SKU_REGISTRY.push({
      id: skuId,
      short: skuName.slice(0, 14),
      brand: skuName.split(" ")[0] || "D2C",
      name: skuName,
      weightG,
      priceInr,
      group,
      color: "#7c3aed",
      tokens: tokens.length ? tokens : [skuId.toLowerCase()],
    });
    const d2cCount = SKU_REGISTRY.filter((s) => !s.id.startsWith("Alpro-")).length;
    document.getElementById("catalog-count").textContent = `${d2cCount} SKUs`;

    const tok = tokens[tokens.length - 1] || skuId.toLowerCase();
    const newSc = {
      id: "enrolled-" + skuId.toLowerCase(),
      title: `Enrolled: ${skuName}`,
      tag: "ZERO-RETRAIN SKU",
      badgeClass: "badge-green",
      shortVerdict: "GREEN · Enrolled",
      orderId: "ZPP-NEW-" + String(d2cCount).padStart(3, "0"),
      manifest: [skuId, "TWT-BAR-COCOA-52"],
      packed: [skuId, "TWT-BAR-COCOA-52"],
      focusIdx: 0,
      defaultDropMode: "incremental",
      defaultGlare: false,
      stage1Margin: 0.089,
      rivalSkuId: "MIN-NIA-10-30",
      ocrReadToken: tok,
      expectedToken: tok,
      vlmConfirmsExpected: true,
    };
    SCENARIOS.unshift(newSc);
    activeScenario = newSc;
    activeDropMode = "incremental";
    document.getElementById("bench-glare").checked = false;
    document.getElementById("bench-offline").checked = false;
    tamperedProof = false;
    syncDropModeButtons();
    renderScenarios();
    renderStation();
    dialog.close();
  });
}

/* Init */
document.addEventListener("DOMContentLoaded", () => {
  setupTabs();
  setupEnrollmentDialog();
  document.getElementById("catalog-count").textContent = `${SKU_REGISTRY.filter((s) => !s.id.startsWith("Alpro-")).length} SKUs`;

  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeDropMode = btn.dataset.dropMode;
      tamperedProof = false;
      syncDropModeButtons();
      renderStation();
    });
  });

  ["bench-glare", "bench-offline"].forEach((id) => {
    document.getElementById(id).addEventListener("change", () => {
      tamperedProof = false;
      renderStation();
    });
  });

  document.getElementById("tamper-btn").addEventListener("click", () => {
    tamperedProof = true;
    renderStation();
  });
  document.getElementById("reset-proof-btn").addEventListener("click", () => {
    tamperedProof = false;
    renderStation();
  });
  document.getElementById("download-proof-btn").addEventListener("click", () => {
    if (currentProof) downloadFile(`${currentProof.order_id}_pack_proof.json`, JSON.stringify(currentProof, null, 2), "application/json");
  });
  document.getElementById("export-csv-btn").addEventListener("click", () => {
    const rows = [
      "expected_sku,confused_with_sku,measured_errors_n111,share_pct,recommended_action",
      ...BIN_SLOTTING_PAIRS.map((p) => `${p.expected},${p.confused},${p.count},${p.share},"Separate >=2 bays apart + high-contrast variant tag"`),
    ];
    downloadFile("packcheck_weekly_bin_slotting_alerts.csv", rows.join("\n") + "\n", "text/csv");
  });

  ["sl-orders", "sl-err", "sl-loss", "sl-recheck", "sl-vlm-share", "chk-scale", "chk-ocr", "chk-vlm", "chk-offline"].forEach((id) => {
    document.getElementById(id).addEventListener("input", updateEconomics);
    document.getElementById(id).addEventListener("change", updateEconomics);
  });

  renderScenarios();
  syncDropModeButtons();
  renderStation();
  updateEconomics();
  renderOnboardingCurve();
  renderPlanogramSvg();
  renderBinSlottingTable();
  renderEdgeArchitectureSvg();
});
