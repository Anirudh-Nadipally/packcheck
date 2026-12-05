"""SKU identification + order-level pack verification on the 31 packaged SKUs.

Item ID: nearest prototype by cosine similarity.
  - 1-shot catalog: one studio 'iconic' image per SKU (what a brand uploads at onboarding)
  - k-shot: k real photos per SKU from the train split (what a dark store could capture in a minute)
Order check (simulated): an order is a set of SKUs, each 'scanned' as one held-out test photo.
  Error orders swap one item for a same-category look-alike (e.g. Arla vs Garant milk) or drop one item.
  An item is flagged when its best match among ALL SKUs isn't the expected SKU, or the margin
  sim(expected) - max sim(other) is below tau. tau is chosen on train-only orders for ~2% clean-order false alarms.
"""
import json, sys
from pathlib import Path
import numpy as np

F = Path(__file__).resolve().parent / "features"
RES = Path(__file__).resolve().parent.parent / "results"; RES.mkdir(exist_ok=True)
rng = np.random.default_rng(0)

def load(bb, split):
    return np.load(F / f"{bb}_{split}.npy"), np.array(json.loads((F / f"{bb}_{split}.json").read_text()))

CATEGORY = {}  # sku -> category folder
root = Path(__file__).resolve().parent.parent / "GroceryStoreDataset/dataset/iconic-images-and-descriptions/Packages"
for f in root.rglob("*_Iconic.jpg"):
    CATEGORY[f.parent.name] = f.parent.parent.name

def protos(X, y, skus):
    P = np.stack([X[y == s].mean(0) for s in skus]); return P / np.linalg.norm(P, axis=1, keepdims=True)

def item_acc(Q, yq, P, skus):
    S = Q @ P.T; pred = np.array(skus)[S.argmax(1)]
    top1 = (pred == yq).mean()
    top3 = np.mean([yq[i] in np.array(skus)[np.argsort(-S[i])[:3]] for i in range(len(yq))])
    return float(top1), float(top3), S

def margins(S, yq, skus):
    idx = {s: i for i, s in enumerate(skus)}
    m = []
    for i, t in enumerate(yq):
        j = idx[t]; o = np.delete(S[i], j); m.append(S[i, j] - o.max())
    return np.array(m)

def sim_orders(S, yq, skus, n=2000, tau=0.0, err_rate=0.5):
    """Return per-order (is_error, flagged)."""
    idx = {s: i for i, s in enumerate(skus)}
    by_sku = {s: np.where(yq == s)[0] for s in skus}
    out = []
    for _ in range(n):
        k = rng.integers(3, 9)
        manifest = list(rng.choice(skus, size=k, replace=False))
        scans = [(s, rng.choice(by_sku[s])) for s in manifest]   # (expected sku, photo index)
        kind = "clean"
        if rng.random() < err_rate:
            if rng.random() < 0.8:  # wrong item: same-category look-alike
                pos = rng.integers(k); exp = manifest[pos]
                cands = [s for s in skus if CATEGORY[s] == CATEGORY[exp] and s != exp] or [s for s in skus if s != exp]
                wrong = rng.choice(cands); scans[pos] = (exp, rng.choice(by_sku[wrong])); kind = "swap"
            else:
                scans.pop(rng.integers(k)); kind = "missing"
        flagged = len(scans) != len(manifest)  # count check (camera sees fewer items)
        for exp, pi in scans:
            j = idx[exp]; o = np.delete(S[pi], j)
            if S[pi, j] - o.max() < tau: flagged = True
        out.append((kind, flagged))
    return out

def summarize(o):
    k = np.array([x[0] for x in o]); f = np.array([x[1] for x in o])
    return {"clean_false_alarm": float(f[k == "clean"].mean()),
            "swap_caught": float(f[k == "swap"].mean()), "missing_caught": float(f[k == "missing"].mean()),
            "n_orders": len(o)}

if __name__ == "__main__":
    report = {}
    for bb in (sys.argv[1:] or ["dinov2_vits14", "clip_vitb32"]):
        Xc, yc = load(bb, "catalog"); Xtr, ytr = load(bb, "train"); Xte, yte = load(bb, "test")
        skus = sorted(set(yc))
        r = {}
        P1 = protos(Xc, yc, skus)
        r["catalog_1shot"] = dict(zip(["top1", "top3"], item_acc(Xte, yte, P1, skus)[:2]))
        for k in [1, 5, 10]:
            accs = []
            for seed in range(5):
                g = np.random.default_rng(seed); sel = np.concatenate([g.choice(np.where(ytr == s)[0], size=min(k, (ytr == s).sum()), replace=False) for s in skus])
                accs.append(item_acc(Xte, yte, protos(Xtr[sel], ytr[sel], skus), skus)[0])
            r[f"photos_{k}shot_top1"] = {"mean": float(np.mean(accs)), "std": float(np.std(accs))}
        # order verification with 10-shot prototypes (seed 0); tau tuned on TRAIN photos not used as prototypes
        g = np.random.default_rng(0); sel = np.concatenate([g.choice(np.where(ytr == s)[0], size=10, replace=False) for s in skus])
        P = protos(Xtr[sel], ytr[sel], skus); rest = np.setdiff1d(np.arange(len(ytr)), sel)
        Str = Xtr[rest] @ P.T; mtr = margins(Str, ytr[rest], skus)
        Ste = Xte @ P.T
        # pick tau so that ~2% of clean orders (avg 5.5 items) false-alarm on train-tuning photos
        best = None
        for tau in np.linspace(-0.1, 0.1, 81):
            fa = summarize(sim_orders(Str, ytr[rest], skus, n=1500, tau=tau, err_rate=0.0))["clean_false_alarm"]
            if fa <= 0.02: best = tau
        tau = best if best is not None else -0.1
        r["order_check"] = {"tau": float(tau), "prototype": "10 photos/SKU", **summarize(sim_orders(Ste, yte, skus, n=4000, tau=tau))}
        r["order_check_strict_tau0"] = summarize(sim_orders(Ste, yte, skus, n=4000, tau=0.0))
        meta = json.loads((F / f"{bb}_meta.json").read_text())
        r["ms_per_image_cpu_2threads_batched"] = round(meta["test"]["median_s_per_img_batched"] * 1000, 1)
        r["n_test_photos"] = int(len(yte)); r["n_skus"] = len(skus)
        report[bb] = r
        print(bb, json.dumps(r, indent=1), flush=True)
    (RES / f"packcheck_results_{'_'.join(report)}.json").write_text(json.dumps(report, indent=1))
