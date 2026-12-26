"""Learned intrinsic decomposition (Marigold-IID lighting) with Retinex fallback; occlusion-aware per-layer split."""
import numpy as np, torch, cv2
from PIL import Image
import lama_fill

MODEL = "prs-eth/marigold-iid-lighting-v1-1"


def retinex(rgb, sigma=15):
    f = rgb.astype(np.float32) / 255. + 1e-3
    lum = f.mean(-1)
    shading = np.clip(cv2.GaussianBlur(lum, (0, 0), sigma), 0.02, 1)
    albedo = np.clip(f / shading[..., None], 0, 1)
    return albedo, np.repeat(shading[..., None], 3, -1)


def marigold(img: Image.Image, steps=4):
    import diffusers
    pipe = diffusers.MarigoldIntrinsicsPipeline.from_pretrained(MODEL, torch_dtype=torch.float16)
    pipe.enable_model_cpu_offload()
    out = pipe(img, num_inference_steps=steps, ensemble_size=1, processing_resolution=512,
               generator=torch.Generator().manual_seed(0))
    names = list(pipe.target_properties["target_names"])
    vis = pipe.image_processor.visualize_intrinsics(out.prediction, pipe.target_properties)[0]
    del pipe
    torch.cuda.empty_cache()
    return names, vis


def decompose(img: Image.Image, use_marigold=True):
    """Returns albedo, shading float arrays (H,W,3) and the method used."""
    rgb = np.array(img.convert("RGB"))
    if use_marigold:
        try:
            names, vis = marigold(img)
            alb = np.array(vis["albedo"] if isinstance(vis, dict) else vis[0]).astype(np.float32)
            sh = np.array(vis["shading"]).astype(np.float32)
            if alb.max() > 1.5:
                alb /= 255.; sh /= 255.
            alb = cv2.resize(alb, img.size, interpolation=cv2.INTER_LINEAR)
            sh = cv2.resize(sh, img.size, interpolation=cv2.INTER_LINEAR)
            if sh.ndim == 2:
                sh = np.repeat(sh[..., None], 3, -1)
            return alb, sh, "marigold-iid-lighting"
        except Exception as e:
            print("Marigold failed -> Retinex fallback:", repr(e)[:300])
    a, s = retinex(rgb)
    return a, s, "retinex"


def per_layer(albedo, shading, layers, use_lama=True):
    """Attach occlusion-completed albedo/shading RGBA images to each layer."""
    alb_u8 = (np.clip(albedo, 0, 1) * 255).astype(np.uint8)
    shd_u8 = (np.clip(shading, 0, 1) * 255).astype(np.uint8)
    occ = np.zeros(alb_u8.shape[:2], bool)
    for L in layers[:-1]:
        al = L["rgba"][..., 3:4]
        vis = L["mask"]
        hid = L["amodal_mask"] & ~vis
        la, ls = alb_u8, shd_u8
        if hid.sum() >= 20 and use_lama:
            la = lama_fill.lama_object_fill(alb_u8, hid, vis)
            ls = lama_fill.lama_object_fill(shd_u8, hid, vis)
        L["albedo_rgba"] = np.concatenate([la, al], -1)
        L["shading_rgba"] = np.concatenate([ls, al], -1)
        occ |= vis
    # Complete background albedo & shading behind removed foreground objects
    bg = layers[-1]
    holes = cv2.dilate(occ.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    bga = lama_fill.lama_inpaint(alb_u8, holes) if use_lama else alb_u8
    bgs = lama_fill.lama_inpaint(shd_u8, holes) if use_lama else shd_u8
    if use_lama:
        lama_fill.free()
    bg["albedo_rgba"] = np.concatenate([bga, bg["rgba"][..., 3:4]], -1)
    bg["shading_rgba"] = np.concatenate([bgs, bg["rgba"][..., 3:4]], -1)
    return layers
