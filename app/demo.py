"""Gradio demo: upload an image -> depth-ordered RGBA layers, parallax GIF, albedo/shading.
Run: python app/demo.py"""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, gradio as gr
from PIL import Image
import segment, layers as lay, matting, intrinsics
from depth import estimate_depth


def parallax(layers, path, max_shift=14, frames=24):
    ds = [l["depth"] for l in layers]; lo, hi = min(ds), max(ds)
    fr = []
    for t in range(frames):
        dx = np.sin(2 * np.pi * t / frames); out = None
        for l in reversed(layers):
            sh = int(round(dx * max_shift * (l["depth"] - lo) / (hi - lo + 1e-6)))
            r = np.roll(l["rgba"], sh, axis=1).astype(np.float32) / 255.
            out = r[..., :3] if out is None else r[..., :3] * r[..., 3:4] + out * (1 - r[..., 3:4])
        fr.append(Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8)))
    fr[0].save(path, save_all=True, append_images=fr[1:], duration=60, loop=0)


def run(image, use_matting, use_intrinsics):
    img = Image.fromarray(image).convert("RGB")
    s = 768 / max(img.size)
    if s < 1:
        img = img.resize((round(img.width * s), round(img.height * s)))
    segs = segment.segment(img); dp = estimate_depth(img)
    L = lay.build_layers(img, segs, dp, matte_fn=matting.matte if use_matting else None)
    if use_matting:
        matting.free()
    gallery = []
    for i, l in enumerate(L):
        bg = np.full(l["rgba"].shape[:2] + (3,), 200, np.uint8); bg[::16] = 150
        a = l["rgba"][..., 3:4] / 255.
        gallery.append(((l["rgba"][..., :3] * a + bg * (1 - a)).astype(np.uint8), f"#{i} {l['group']}:{l['label']}"))
    gif = os.path.join(tempfile.mkdtemp(), "parallax.gif"); parallax(L, gif)
    alb = sh = None
    if use_intrinsics:
        a_, s_, m = intrinsics.decompose(img)
        alb, sh = (a_ * 255).astype(np.uint8), (np.clip(s_, 0, 1) * 255).astype(np.uint8)
    return gallery, gif, lay.composite(L), alb, sh


demo = gr.Interface(run,
    [gr.Image(type="numpy"), gr.Checkbox(True, label="ViTMatte edges"), gr.Checkbox(True, label="Albedo/shading (Marigold)")],
    [gr.Gallery(label="Layers near -> far"), gr.Image(label="Parallax"), gr.Image(label="Recomposed"),
     gr.Image(label="Albedo"), gr.Image(label="Shading")],
    title="Layered representations from a single image")

if __name__ == "__main__":
    demo.launch()
