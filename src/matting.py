"""Matting with ViTMatte-small: refine binary masks to soft alpha around boundaries."""
import numpy as np, torch, cv2
from PIL import Image
from transformers import VitMatteImageProcessor, VitMatteForImageMatting

MODEL = "hustvl/vitmatte-small-composition-1k"
_proc = _model = None


def _load(device):
    global _proc, _model
    if _model is None:
        _proc = VitMatteImageProcessor.from_pretrained(MODEL)
        _model = VitMatteForImageMatting.from_pretrained(MODEL).to(device).eval()
    return _proc, _model


def matte(rgb, mask, device="cuda", band=None, pad=16):
    """Return float alpha (H,W) = mask outside the uncertainty band, ViTMatte inside it."""
    H, W = mask.shape
    band = band or max(3, int(0.012 * max(H, W)))
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return mask.astype(np.float32)
    y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad)
    m = mask[y0:y1, x0:x1].astype(np.uint8)
    k = np.ones((2 * band + 1, 2 * band + 1), np.uint8)
    fgm, unk = cv2.erode(m, k), None
    bgm = cv2.dilate(m, k)
    trimap = np.full(m.shape, 0, np.uint8)
    trimap[bgm > 0] = 128
    trimap[fgm > 0] = 255
    proc, model = _load(device)
    inp = proc(images=Image.fromarray(rgb[y0:y1, x0:x1]), trimaps=Image.fromarray(trimap), return_tensors="pt")
    inp = {k_: v.to(device) for k_, v in inp.items()}
    with torch.no_grad():
        a = model(**inp).alphas[0, 0].float().cpu().numpy()
    a = a[: m.shape[0], : m.shape[1]]
    out = mask.astype(np.float32)
    region = out[y0:y1, x0:x1]
    unknown = trimap == 128
    region[unknown] = np.clip(a[unknown], 0, 1)
    out[y0:y1, x0:x1] = region
    return out


def free():
    global _model, _proc
    _model = _proc = None
    torch.cuda.empty_cache()
