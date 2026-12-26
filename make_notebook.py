"""Generates layered_representation.ipynb (run: python make_notebook.py)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("# Layered Representations from a Single Image\n"
   "End-to-end modular pipeline tailored for a 6 GB GPU (RTX 4050):\n"
   "1. **Panoptic segmentation & semantic grouping** (`Mask2Former Swin-T COCO` -> `people`, `animals`, `vehicles`, `furniture`, `objects`, `background`)\n"
   "2. **Monocular relative depth** (`Depth Anything V2 Small`)\n"
   "3. **Boundary-aware depth ordering & occlusion-connected amodal completion** (`Big-LaMa` structure-preserving inpainting + `ViTMatte` alpha refinement)\n"
   "4. **Per-layer intrinsic decomposition** (`Marigold-IID` albedo & shading split per layer)\n"
   "5. **Recomposition, 2.5D parallax animation & quantitative benchmarks** (COCO val2017, NYUv2 RGB-D Kinect ground truth, synthetic-occlusion amodal benchmark).")

code("""import sys, os, glob, json
sys.path.insert(0, 'src')
import numpy as np, torch, matplotlib.pyplot as plt
from PIL import Image
import segment, depth as depthmod, layers as lay, matting, intrinsics, lama_fill
from run_all import load

print('GPU:', torch.cuda.get_device_name(0))
IMAGES = sorted(glob.glob('data/*.jpg'))
IMG_PATH = IMAGES[0]
print('Sample images:', IMAGES)
img = load(IMG_PATH)
plt.figure(figsize=(6, 4)); plt.imshow(img); plt.axis('off'); plt.title(os.path.basename(IMG_PATH)); plt.show()""")

md("## 1. Semantic & Instance Segmentation (Mask2Former Swin-T)")
code("""segs = segment.segment(img)
overlay = np.array(img).copy()
rng = np.random.RandomState(0)
for s in segs:
    overlay[s['mask']] = (0.5 * overlay[s['mask']] + 0.5 * rng.randint(0, 255, 3)).astype(np.uint8)
plt.figure(figsize=(8, 5)); plt.imshow(overlay); plt.axis('off')
plt.title(', '.join(f"{s['label']}[{s['group']}]" for s in segs)[:140]); plt.show()""")

md("## 2. Monocular Relative Depth (Depth Anything V2 Small; brighter = nearer)")
code("""depth = depthmod.estimate_depth(img)
plt.figure(figsize=(6, 4)); plt.imshow(depth, cmap='magma'); plt.axis('off'); plt.title('Relative depth (near = bright)'); plt.show()""")

md("## 3. Depth-Ordered RGBA Layers (Boundary Ordering + Occlusion-Bridged Hull + Big-LaMa + ViTMatte)")
code("""def show_layers(L, cols=3, field='rgba'):
    n = len(L); rows = (n + cols - 1) // cols
    fig, ax = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.2 * rows))
    ax = np.array(ax).reshape(-1)
    for a in ax: a.axis('off')
    for i, l in enumerate(L):
        arr = l[field]
        bg = np.full(arr.shape[:2] + (3,), 205, np.uint8); bg[::16] = 155
        a = arr[..., 3:4] / 255.0
        ax[i].imshow((arr[..., :3] * a + bg * (1 - a)).astype(np.uint8))
        ax[i].set_title(f"#{i} {l['group']}:{l['label']} (d={l['depth']:.2f})", fontsize=9)
    plt.tight_layout(); plt.show()

layers_full = lay.build_layers(img, segs, depth, matte_fn=matting.matte, use_lama=True)
matting.free()
show_layers(layers_full, cols=3)
print('Amodal pixel growth (visible -> completed):',
      [(l['label'], int(l['mask'].sum()), int(l['amodal_mask'].sum())) for l in layers_full[:-1]])""")

md("## 4. Optional Generative Background Completion (Stable Diffusion 1.5 Inpainting, fp16 CPU Offload)")
code("""from diffusers import StableDiffusionInpaintPipeline
_pipe = None
def sd_inpaint(rgb, hole, prompt='empty clean background surface, natural photo'):
    global _pipe
    if _pipe is None:
        _pipe = StableDiffusionInpaintPipeline.from_pretrained(
            'stable-diffusion-v1-5/stable-diffusion-inpainting', torch_dtype=torch.float16)
        _pipe.enable_model_cpu_offload(); _pipe.enable_attention_slicing()
        _pipe.set_progress_bar_config(disable=True)
    H, W = rgb.shape[:2]
    out = _pipe(prompt=prompt, image=Image.fromarray(rgb).resize((512, 512)),
                mask_image=Image.fromarray((hole * 255).astype(np.uint8)).resize((512, 512)),
                num_inference_steps=25, guidance_scale=6.0,
                generator=torch.Generator().manual_seed(0)).images[0]
    out = np.array(out.resize((W, H), Image.LANCZOS))
    return np.where(hole[..., None], out, rgb).astype(np.uint8)

layers_sd_bg = lay.build_layers(img, segs, depth, inpaint_fn=sd_inpaint, use_lama=True)
_pipe = None; torch.cuda.empty_cache()
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].imshow(layers_full[-1]['rgba'][..., :3]); ax[0].set_title('Big-LaMa Background'); ax[0].axis('off')
ax[1].imshow(layers_sd_bg[-1]['rgba'][..., :3]); ax[1].set_title('SD-1.5 Inpainted Background'); ax[1].axis('off')
plt.tight_layout(); plt.show()""")

md("## 5. Per-Layer Intrinsic Decomposition (Marigold-IID Albedo & Shading)")
code("""alb, shd, method = intrinsics.decompose(img)
print('Intrinsic decomposition method:', method)
layers_full = intrinsics.per_layer(alb, shd, layers_full, use_lama=True)

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].imshow(img); ax[1].imshow(np.clip(alb, 0, 1)); ax[2].imshow(np.clip(shd, 0, 1))
for a_, t in zip(ax, ['Input RGB', 'Marigold Albedo', 'Marigold Shading']):
    a_.set_title(t); a_.axis('off')
plt.tight_layout(); plt.show()

show_layers(layers_full[:3], cols=3, field='albedo_rgba')
show_layers(layers_full[:3], cols=3, field='shading_rgba')""")

md("## 6. Recomposition Verification & 2.5D Parallax Animation")
code("""rec = lay.composite(layers_full)
psnr = 10 * np.log10(255 ** 2 / (np.mean((rec.astype(float) - np.array(img)) ** 2) + 1e-8))
print(f'Recomposition PSNR (with ViTMatte soft alpha): {psnr:.1f} dB')

def parallax_gif(layers, path, max_shift=14, frames=24):
    ds = [l['depth'] for l in layers]; lo, hi = min(ds), max(ds)
    frames_out = []
    for t in range(frames):
        dx = np.sin(2 * np.pi * t / frames)
        out = None
        for l in reversed(layers):
            sh = int(round(dx * max_shift * (l['depth'] - lo) / (hi - lo + 1e-6)))
            r = np.roll(l['rgba'], sh, axis=1).astype(np.float32) / 255.0
            out = r[..., :3] if out is None else r[..., :3] * r[..., 3:4] + out * (1 - r[..., 3:4])
        frames_out.append(Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8)))
    frames_out[0].save(path, save_all=True, append_images=frames_out[1:], duration=60, loop=0)

os.makedirs('out', exist_ok=True)
parallax_gif(layers_full, 'out/parallax.gif')
from IPython.display import Image as IPImage, display
display(IPImage('out/parallax.gif'))""")

md("## 7. Batch Processing Across All Sample Scenes (Saving RGBA + Albedo + Shading Stacks)")
code("""import pandas as pd
rows = []
for p in IMAGES:
    im = load(p); name = os.path.splitext(os.path.basename(p))[0]
    sg = segment.segment(im); dp = depthmod.estimate_depth(im)
    L = lay.build_layers(im, sg, dp, matte_fn=matting.matte, use_lama=True)
    matting.free()
    al_, sh_, _ = intrinsics.decompose(im)
    L = intrinsics.per_layer(al_, sh_, L, use_lama=True)
    lay.save_layers(L, 'out', name)
    r = lay.composite(L)
    ps = 10 * np.log10(255 ** 2 / (np.mean((r.astype(float) - np.array(im)) ** 2) + 1e-8))
    ds = [l['depth'] for l in L[:-1]]
    inversions_fixed = sum(1 for a, b in zip(ds, ds[1:]) if a < b)
    groups = sorted({l['group'] for l in L})
    rows.append((name, len(L), ', '.join(groups), round(ps, 1), inversions_fixed))
pd.DataFrame(rows, columns=['scene', 'layers', 'semantic_groups', 'recomp_PSNR_dB', 'support_inversions_fixed'])""")

md("## 8. Quantitative Benchmarks (COCO val2017, NYUv2 RGB-D Depth Order, Synthetic Occlusion)")
code("""for title, path in [
    ('COCO val2017 Segmentation & Recomposition Ablations', 'out/eval/metrics.json'),
    ('NYUv2 RGB-D Kinect Ground-Truth Depth Ordering', 'out/eval/depth_order_nyuv2.json'),
    ('Synthetic-Occlusion Amodal Mask Completion (Closing vs Hull)', 'out/occlusion/mask_metrics.json'),
    ('Synthetic-Occlusion Appearance Fill Benchmark', 'out/occlusion/metrics.json'),
]:
    if os.path.exists(path):
        d = json.load(open(path))
        print(f'=== {title} ===')
        print(json.dumps(d.get('summary', d), indent=2))""")

md("## 9. Interactive Gradio Demo\nLaunch with `python app/demo.py` to upload any image, inspect depth-ordered RGBA layers, view the 2.5D parallax GIF, and toggle ViTMatte / Marigold-IID intrinsics.")

nb.cells = C
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'layered_representation.ipynb')
print('written')
