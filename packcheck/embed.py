"""Embed catalog (iconic) and photo images for the 31 packaged SKUs with frozen backbones."""
import json, time, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parent.parent / "GroceryStoreDataset" / "dataset"
OUT = Path(__file__).resolve().parent / "features"; OUT.mkdir(exist_ok=True)
torch.set_num_threads(max(2, (__import__('os').cpu_count() or 2)))

def load_split(name):
    rows = []
    for line in (ROOT / f"{name}.txt").read_text().splitlines():
        p, fine, coarse = [x.strip() for x in line.split(",")]
        if "/Packages/" in p:
            rows.append((p, p.split("/")[-2]))
    return rows

def catalog():
    rows = []
    for f in sorted((ROOT / "iconic-images-and-descriptions" / "Packages").rglob("*_Iconic.jpg")):
        rows.append((str(f.relative_to(ROOT)), f.parent.name))
    return rows

def backbone(name):
    if name == "dinov2_vits14":
        proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
        m = AutoModel.from_pretrained("facebook/dinov2-small").eval()
        f = lambda x: m(**x).pooler_output
    elif name.startswith("clip_"):
        hf = {"clip_vitb32": "openai/clip-vit-base-patch32", "clip_vitb16": "openai/clip-vit-base-patch16", "clip_vitl14": "openai/clip-vit-large-patch14"}[name]
        proc = CLIPProcessor.from_pretrained(hf).image_processor
        m = CLIPModel.from_pretrained(hf).eval()
        def f(x):
            o = m.get_image_features(**x)
            if not torch.is_tensor(o):
                o = o.image_embeds if getattr(o, "image_embeds", None) is not None else o.pooler_output
            return o
    return proc, f

@torch.no_grad()
def embed(rows, proc, f, bs=16):
    out, times = [], []
    for i in range(0, len(rows), bs):
        ims = [Image.open(ROOT / p).convert("RGB") for p, _ in rows[i:i+bs]]
        x = proc(images=ims, return_tensors="pt")
        t = time.perf_counter(); e = f(x); times.append((time.perf_counter() - t) / len(ims))
        out.append(torch.nn.functional.normalize(e, dim=-1).numpy())
    return np.concatenate(out), float(np.median(times))

if __name__ == "__main__":
    for bb in sys.argv[1:] or ["dinov2_vits14", "clip_vitb32"]:
        proc, f = backbone(bb)
        meta = {}
        for split, rows in [("catalog", catalog()), ("train", load_split("train")), ("test", load_split("test"))]:
            X, ms = embed(rows, proc, f)
            np.save(OUT / f"{bb}_{split}.npy", X)
            (OUT / f"{bb}_{split}.json").write_text(json.dumps([r[1] for r in rows]))
            meta[split] = {"n": len(rows), "median_s_per_img_batched": ms}
            print(bb, split, X.shape, f"{ms*1000:.1f} ms/img", flush=True)
        (OUT / f"{bb}_meta.json").write_text(json.dumps(meta, indent=1))
