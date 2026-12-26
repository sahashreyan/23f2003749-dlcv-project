"""Layer construction v3: boundary-based depth ordering, occlusion-bridged hull amodal completion, LaMa inpainting, optional ViTMatte."""
import json, os
import numpy as np, cv2
from PIL import Image
from scipy import ndimage as ndi
import lama_fill


def _med(mask, depth):
    return float(np.median(depth[mask])) if mask.any() else 0.0


def boundary_order(masks, depth, band=6, margin=0.02):
    """Return indices ordered near -> far.
    Pairwise: for touching segments i,j compare depth of i's pixels next to j vs j's pixels next to i.
    Edge i->j means i is nearer. Kahn topological sort; ties/cycles broken by median depth."""
    n = len(masks)
    k = np.ones((2 * band + 1, 2 * band + 1), np.uint8)
    dil = [cv2.dilate(m.astype(np.uint8), k).astype(bool) for m in masks]
    med = [_med(m, depth) for m in masks]
    adj = [set() for _ in range(n)]  # adj[i] = segments i is nearer than
    indeg = [0] * n
    for i in range(n):
        for j in range(i + 1, n):
            bi = masks[i] & dil[j]
            bj = masks[j] & dil[i]
            if bi.sum() < 10 or bj.sum() < 10:
                continue
            di, dj = np.median(depth[bi]), np.median(depth[bj])
            if abs(di - dj) < margin:
                continue
            a, b = (i, j) if di > dj else (j, i)
            if b not in adj[a]:
                adj[a].add(b); indeg[b] += 1
    order, remaining = [], set(range(n))
    while remaining:
        ready = [x for x in remaining if indeg[x] == 0]
        pick = max(ready or remaining, key=lambda x: med[x])  # cycle -> break by depth
        order.append(pick); remaining.remove(pick)
        for b in adj[pick]:
            indeg[b] -= 1
    return order


def _telea_object_fill(rgb, hidden, mask):
    near_hid = cv2.dilate(hidden.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    eroded = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    clean = np.where(near_hid, eroded, mask)
    if clean.sum() < 25:
        clean = mask
    idx = ndi.distance_transform_edt(~clean, return_distances=False, return_indices=True)
    base = rgb[idx[0], idx[1]]
    return cv2.inpaint(base, (hidden | (mask & ~clean)).astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)


def amodal_complete(rgb, mask, occluders, close_frac=0.06, mode="hull", fill_fn=None, label="object", use_lama=True):
    """Extend a layer into regions hidden by nearer layers. Returns (rgb_filled, amodal_mask).
    mode='closing': morphological closing (only bridges thin gaps).
    mode='hull'   : convex hull per occlusion-connected component (bridges across occluders without bridging unrelated fragments)."""
    H, W = mask.shape
    if mode == "hull" and mask.any():
        # Fragments can only belong to the same occluded surface if connected through (mask | occluders)
        comp, ncomp = ndi.label(mask | occluders)
        hm = np.zeros((H, W), np.uint8)
        for cid in range(1, ncomp + 1):
            sub = mask & (comp == cid)
            if sub.sum() < 20:
                continue
            pts = cv2.findNonZero(sub.astype(np.uint8))
            hull = cv2.convexHull(pts)
            cv2.fillConvexPoly(hm, hull, 1)
        closed = hm.astype(bool)
    else:
        ks = max(5, int(close_frac * np.hypot(H, W)) | 1)
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
        closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kern).astype(bool)
    hidden = closed & occluders & ~mask
    if hidden.sum() < 20:
        return rgb, mask
    if fill_fn is not None and hidden.sum() <= 0.6 * (mask | hidden).sum():
        try:
            filled = fill_fn(rgb, hidden, label)
        except Exception as e:
            print("fill_fn failed, falling back:", repr(e)[:120])
            filled = _telea_object_fill(rgb, hidden, mask)
    elif use_lama:
        try:
            filled = lama_fill.lama_object_fill(rgb, hidden, mask)
        except Exception as e:
            print("LaMa object fill failed, using Telea:", repr(e)[:120])
            filled = _telea_object_fill(rgb, hidden, mask)
    else:
        filled = _telea_object_fill(rgb, hidden, mask)
    near_hid = cv2.dilate(hidden.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    eroded = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    keep = np.where(near_hid, eroded, mask) if fill_fn is None else mask
    if keep.sum() < 25:
        keep = mask
    out = np.where(keep[..., None], rgb, filled)
    return out, mask | hidden


def _alpha(m, matte=None):
    if matte is not None:
        return matte
    return np.clip(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.0), 0, 1)


def build_layers(img, segments, depth, min_area_frac=0.003, inpaint_fn=None,
                 order="boundary", amodal=True, matte_fn=None, amodal_fill_fn=None, use_lama=True):
    rgb = np.array(img.convert("RGB"))
    H, W = rgb.shape[:2]
    min_area = min_area_frac * H * W
    fg, bg_mask = [], np.zeros((H, W), bool)
    for s in segments:
        if s["mask"].sum() >= min_area and s["group"] != "background":
            fg.append(s)
        else:
            bg_mask |= s["mask"]
    for s in fg:
        s["depth"] = _med(s["mask"], depth)
    if order == "boundary" and len(fg) > 1:
        idx = boundary_order([s["mask"] for s in fg], depth)
    else:
        idx = sorted(range(len(fg)), key=lambda i: -fg[i]["depth"])
    fg = [fg[i] for i in idx]

    layers, occ = [], np.zeros((H, W), bool)
    for k, s in enumerate(fg):
        m = s["mask"]
        nearer = np.zeros((H, W), bool)
        for t in fg[:k]:
            nearer |= t["mask"]
        a_mask, lrgb = m, rgb
        if amodal:
            lrgb, a_mask = amodal_complete(rgb, m, nearer, fill_fn=amodal_fill_fn,
                                           label=s["label"], use_lama=use_lama)
        matte = matte_fn(rgb, m) if matte_fn else None
        alpha = _alpha(a_mask)
        if matte is not None:
            hidden = (a_mask & ~m).astype(np.float32)
            alpha = np.maximum(matte, hidden)
        rgba = np.dstack([lrgb, (alpha * 255).astype(np.uint8)])
        layers.append({"rgba": rgba, "mask": m, "amodal_mask": a_mask, "label": s["label"],
                       "group": s["group"], "depth": s["depth"]})
        occ |= m
    holes = cv2.dilate(occ.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    default_bg = lama_fill.lama_inpaint if use_lama else _cv_inpaint
    bg_rgb = (inpaint_fn or default_bg)(rgb, holes)
    if use_lama and inpaint_fn is None:
        lama_fill.free()
    rgba = np.dstack([bg_rgb, np.full((H, W), 255, np.uint8)])
    layers.append({"rgba": rgba, "mask": np.ones((H, W), bool), "amodal_mask": np.ones((H, W), bool),
                   "label": "background", "group": "background",
                   "depth": float(depth[bg_mask].mean()) if bg_mask.any() else 0.0})
    return layers


def _cv_inpaint(rgb, hole):
    return cv2.inpaint(rgb, hole.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)


def composite(layers):
    out = None
    for L in reversed(layers):
        rgba = L["rgba"].astype(np.float32) / 255.0
        if out is None:
            out = rgba[..., :3]
            continue
        a = rgba[..., 3:4]
        out = rgba[..., :3] * a + out * (1 - a)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def save_layers(layers, out_dir, name):
    d = os.path.join(out_dir, name)
    os.makedirs(d, exist_ok=True)
    meta = []
    for i, L in enumerate(layers):
        fn = f"layer_{i:02d}_{L['group']}_{L['label'].replace(' ', '_')}.png"
        Image.fromarray(L["rgba"], "RGBA").save(os.path.join(d, fn))
        entry = {"index": i, "file": fn, "label": L["label"], "group": L["group"],
                 "depth": L["depth"], "order": "0 = nearest",
                 "visible_area": int(L["mask"].sum()), "amodal_area": int(L["amodal_mask"].sum())}
        if "albedo_rgba" in L and "shading_rgba" in L:
            afn = f"layer_{i:02d}_albedo.png"
            sfn = f"layer_{i:02d}_shading.png"
            Image.fromarray(L["albedo_rgba"], "RGBA").save(os.path.join(d, afn))
            Image.fromarray(L["shading_rgba"], "RGBA").save(os.path.join(d, sfn))
            entry["albedo_file"] = afn
            entry["shading_file"] = sfn
        meta.append(entry)
    with open(os.path.join(d, "layers.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return d
