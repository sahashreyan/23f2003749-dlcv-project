"""End-to-end CLI runner for single-image layered RGBA decomposition."""
import argparse, glob, os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from segment import segment
from depth import estimate_depth
from layers import build_layers, composite, save_layers
import matting, intrinsics


def load(path, max_side=768):
    im = Image.open(path).convert("RGB")
    s = max_side / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="out")
    ap.add_argument("--matting", action="store_true", help="Refine foreground alpha edges with ViTMatte-small")
    ap.add_argument("--intrinsics", action="store_true", help="Export per-layer albedo & shading via Marigold-IID")
    a = ap.parse_args()
    paths = sorted(p for e in ("jpg", "jpeg", "png") for p in glob.glob(os.path.join(a.data, f"*.{e}")))
    for p in paths:
        name = os.path.splitext(os.path.basename(p))[0]
        img = load(p)
        segs = segment(img)
        depth = estimate_depth(img)
        layers = build_layers(img, segs, depth, matte_fn=matting.matte if a.matting else None)
        if a.matting:
            matting.free()
        if a.intrinsics:
            alb, shd, _ = intrinsics.decompose(img)
            layers = intrinsics.per_layer(alb, shd, layers)
        save_layers(layers, a.out, name)
        rec = composite(layers)
        Image.fromarray(rec).save(os.path.join(a.out, name, "recomposed.png"))
        Image.fromarray((depth * 255).astype(np.uint8)).save(os.path.join(a.out, name, "depth.png"))
        psnr = 10 * np.log10(255 ** 2 / (np.mean((rec.astype(float) - np.array(img)) ** 2) + 1e-8))
        print(f"{name}: {len(layers)} layers, recomposition PSNR {psnr:.1f} dB")


if __name__ == "__main__":
    main()
