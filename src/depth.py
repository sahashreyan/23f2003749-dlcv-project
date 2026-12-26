"""Stage 2: monocular relative depth (Depth Anything V2 Small). Returns depth where LARGER = NEARER, in [0,1]."""
import numpy as np, torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


def estimate_depth(img: Image.Image, device="cuda"):
    proc = AutoImageProcessor.from_pretrained(MODEL)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL).to(device).eval()
    inp = proc(images=img, return_tensors="pt").to(device)
    with torch.no_grad():
        d = model(**inp).predicted_depth  # disparity-like: bigger = nearer
    d = torch.nn.functional.interpolate(d[None], size=img.size[::-1], mode="bicubic",
                                        align_corners=False)[0, 0].float().cpu().numpy()
    del model
    torch.cuda.empty_cache()
    d = (d - d.min()) / (d.max() - d.min() + 1e-8)
    return d
