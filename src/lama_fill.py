"""Fast structure-preserving inpainting with Big-LaMa (TorchScript JIT, ~205 MB, single forward pass)."""
import os, urllib.request
import numpy as np, cv2, torch
from scipy import ndimage as ndi

LAMA_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
LAMA_PATH = os.path.join(os.path.expanduser("~"), ".cache", "torch", "hub", "checkpoints", "big-lama.pt")
_model = None
_device = None


def get_model(device=None):
    global _model, _device
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if _model is None or _device != device:
        os.makedirs(os.path.dirname(LAMA_PATH), exist_ok=True)
        if not os.path.exists(LAMA_PATH):
            urllib.request.urlretrieve(LAMA_URL, LAMA_PATH)
        _model = torch.jit.load(LAMA_PATH, map_location=device).eval()
        _device = device
    return _model, _device


def lama_inpaint(rgb: np.ndarray, hole: np.ndarray, device=None) -> np.ndarray:
    """Inpaint boolean `hole` (H,W) in uint8 `rgb` (H,W,3) using Big-LaMa."""
    if not hole.any():
        return rgb.copy()
    if hole.mean() > 0.97:
        # Almost nothing visible: smooth mean fallback avoids extreme extrapolation spikes
        vis = rgb[~hole]
        fill_col = vis.mean(0).astype(np.uint8) if len(vis) else np.array([128, 128, 128], np.uint8)
        base = np.where(hole[..., None], fill_col, rgb)
        return cv2.GaussianBlur(base, (0, 0), 9)
    H, W = rgb.shape[:2]
    ph, pw = (8 - H % 8) % 8, (8 - W % 8) % 8
    img_p = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    msk_p = np.pad(hole.astype(np.uint8), ((0, ph), (0, pw)), mode="constant")
    model, dev = get_model(device)
    img_t = torch.from_numpy(img_p).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(dev)
    msk_t = torch.from_numpy(msk_p > 0).unsqueeze(0).unsqueeze(0).float().to(dev)
    with torch.no_grad():
        out = model(img_t, msk_t)[0].permute(1, 2, 0).clamp_(0, 1).mul_(255.0).byte().cpu().numpy()
    out = out[:H, :W]
    return np.where(hole[..., None], out, rgb)


def lama_object_fill(rgb: np.ndarray, hidden: np.ndarray, visible_mask: np.ndarray, device=None) -> np.ndarray:
    """Inpaint `hidden` region of an isolated object layer without bleeding background/occluder colors."""
    # Erode visible mask by 2px near the hidden region to strip dark occluder boundary halos
    near_hid = cv2.dilate(hidden.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    eroded = cv2.erode(visible_mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    clean_vis = np.where(near_hid, eroded, visible_mask)
    if clean_vis.sum() < 25:
        clean_vis = visible_mask
    # Fill exterior with smooth nearest clean-object pixels so LaMa only sees object appearance
    idx = ndi.distance_transform_edt(~clean_vis, return_distances=False, return_indices=True)
    base = rgb[idx[0], idx[1]]
    base = np.where(clean_vis[..., None], rgb, cv2.GaussianBlur(base, (0, 0), 3))
    hole = hidden | (visible_mask & ~clean_vis)
    # Crop around (visible | hidden) for speed and higher effective resolution
    H, W = hidden.shape
    ys, xs = np.where(visible_mask | hidden)
    pad = 24
    y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad + 1)
    filled_crop = lama_inpaint(base[y0:y1, x0:x1], hole[y0:y1, x0:x1], device=device)
    out = rgb.copy()
    out[y0:y1, x0:x1] = np.where(hole[y0:y1, x0:x1, None], filled_crop, rgb[y0:y1, x0:x1])
    return out


def free():
    global _model, _device
    _model = _device = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
