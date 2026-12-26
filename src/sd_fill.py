"""Class-aware Stable Diffusion inpainting for amodal object completion (6 GB friendly)."""
import numpy as np, torch
from PIL import Image

_pipe = None


def get_pipe():
    global _pipe
    if _pipe is None:
        from diffusers import StableDiffusionInpaintPipeline
        _pipe = StableDiffusionInpaintPipeline.from_pretrained(
            "stable-diffusion-v1-5/stable-diffusion-inpainting", torch_dtype=torch.float16)
        _pipe.enable_model_cpu_offload(); _pipe.enable_attention_slicing()
        _pipe.set_progress_bar_config(disable=True)
    return _pipe


def sd_object_fill(rgb, hole, label, pad=24, steps=25):
    """Inpaint `hole` (bool HxW) in a crop around it, prompting with the object class. Returns full-size rgb."""
    H, W = hole.shape
    ys, xs = np.where(hole)
    # context crop: hole bbox grown generously so the object body is visible
    h, w = ys.max() - ys.min(), xs.max() - xs.min()
    p = max(pad, int(0.6 * max(h, w)))
    y0, y1 = max(0, ys.min() - p), min(H, ys.max() + p)
    x0, x1 = max(0, xs.min() - p), min(W, xs.max() + p)
    c, hm = rgb[y0:y1, x0:x1], hole[y0:y1, x0:x1]
    out = get_pipe()(prompt=f"a photo of a {label}, same object continued",
                     negative_prompt="text, watermark, extra objects, " + ("" if label == "person" else "person, face"),
                     image=Image.fromarray(c).resize((512, 512)),
                     mask_image=Image.fromarray((hm * 255).astype(np.uint8)).resize((512, 512)),
                     num_inference_steps=steps, guidance_scale=6.0,
                     generator=torch.Generator().manual_seed(0)).images[0]
    out = np.array(out.resize((c.shape[1], c.shape[0]), Image.LANCZOS))
    # diffusers' safety checker returns an all-black image when it (often falsely) flags the output;
    # treat that as a failed fill so the caller falls back to Telea rather than keeping black pixels.
    if out[hm].mean() < 3:
        raise ValueError("SD output blanked by safety checker")
    res = rgb.copy()
    res[y0:y1, x0:x1] = np.where(hm[..., None], out, c)
    return res


def free():
    global _pipe
    _pipe = None
    torch.cuda.empty_cache()
