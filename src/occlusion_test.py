"""Synthetic-occlusion benchmark for amodal completion.
Take a real COCO object (full visible mask M), cover part of it with a synthetic occluder O, hide it from the method,
then ask the method to complete the layer. Ground truth = original pixels/mask under M & O.
Methods compared (RGB fill of hidden region): mean_color, telea (pipeline default), sd (Stable Diffusion inpaint).
Mask completion (morphological closing, same for all) is reported separately."""
import argparse, json, os, sys, random
import numpy as np, cv2, torch
from PIL import Image
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(__file__))
import layers as lay, segment
from run_all import load
from evaluate import gt_masks

OUT = "out/occlusion"


def make_occluder(mask, rng, frac_range=(0.2, 0.45)):
    """Ellipse centred on a random boundary pixel, radius grown until it hides a target fraction of the object."""
    H, W = mask.shape
    edge = mask & ~cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    ys, xs = np.where(edge)
    i = rng.randrange(len(ys)); cy, cx = ys[i], xs[i]
    target = rng.uniform(*frac_range) * mask.sum()
    ar = rng.uniform(0.7, 1.4); ang = rng.uniform(0, 180)
    for r in range(4, max(H, W)):
        occ = np.zeros((H, W), np.uint8)
        cv2.ellipse(occ, (int(cx), int(cy)), (int(r * ar), r), ang, 0, 360, 1, -1)
        occ = occ.astype(bool)
        if (occ & mask).sum() >= target:
            return occ
    return occ


def psnr_region(a, b, region):
    d = (a.astype(float) - b.astype(float))[region]
    return 10 * np.log10(255 ** 2 / (np.mean(d ** 2) + 1e-8)), np.abs(d).mean()


_pipe = None


def sd_fill(rgb, hole, label, crop_box):
    global _pipe
    from diffusers import StableDiffusionInpaintPipeline
    if _pipe is None:
        _pipe = StableDiffusionInpaintPipeline.from_pretrained(
            "stable-diffusion-v1-5/stable-diffusion-inpainting", torch_dtype=torch.float16)
        _pipe.enable_model_cpu_offload(); _pipe.enable_attention_slicing()
        _pipe.set_progress_bar_config(disable=True)
    y0, y1, x0, x1 = crop_box
    c = rgb[y0:y1, x0:x1]; h = hole[y0:y1, x0:x1]
    out = _pipe(prompt=f"a photo of a {label}", image=Image.fromarray(c).resize((512, 512)),
                mask_image=Image.fromarray((h * 255).astype(np.uint8)).resize((512, 512)),
                num_inference_steps=25, guidance_scale=6.0,
                generator=torch.Generator().manual_seed(0)).images[0]
    out = np.array(out.resize((c.shape[1], c.shape[0]), Image.LANCZOS))
    res = rgb.copy()
    res[y0:y1, x0:x1] = np.where(h[..., None], out, c)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--no_sd", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    d = json.load(open("coco/instances_val2017.json"))
    coco = {"cats": {c["id"]: c["name"] for c in d["categories"]}, "anns_by_img": {}}
    for an in d["annotations"]:
        coco["anns_by_img"].setdefault(an["image_id"], []).append(an)
    imgs = [i for i in d["images"] if i["id"] in coco["anns_by_img"]]
    rng = random.Random(1); rng.shuffle(imgs)
    os.makedirs("coco/images", exist_ok=True)
    import requests
    rows, panels = [], []
    methods = ["mean_color", "telea", "lama"] + ([] if a.no_sd else ["sd"])
    for info in imgs:
        if len(rows) >= a.n:
            break
        p = f"coco/images/{info['file_name']}"
        if not os.path.exists(p):
            open(p, "wb").write(requests.get(info["coco_url"]).content)
        im = load(p); rgb = np.array(im); H, W = rgb.shape[:2]
        scale = im.width / info["width"]
        cands = [(n, m) for n, m in gt_masks(coco, info["id"], scale, im.size) if 0.03 * H * W < m.sum() < 0.4 * H * W]
        if not cands:
            continue
        label, M = rng.choice(cands)
        # keep the object's connected main blob only
        lab, nl = ndi.label(M)
        if nl > 1:
            M = lab == (1 + np.argmax(ndi.sum(M, lab, range(1, nl + 1))))
        O = make_occluder(M, rng)
        vis = M & ~O                      # what the pipeline would segment
        hidden_gt = M & O
        if vis.sum() < 0.3 * M.sum() or hidden_gt.sum() < 100:
            continue
        occ_img = rgb.copy(); occ_img[O] = (127, 127, 127)
        # mask completion (pipeline default: convex hull) + RGB fills inside the predicted hidden region
        _, amodal = lay.amodal_complete(occ_img, vis, O)
        pred_hidden = amodal & ~vis & O
        inter = (pred_hidden & hidden_gt).sum()
        r = {"label": label, "hidden_frac": float(hidden_gt.sum() / M.sum()),
             "mask_iou": float(inter / max((pred_hidden | hidden_gt).sum(), 1)),
             "mask_recall": float(inter / hidden_gt.sum())}
        eval_region = pred_hidden & hidden_gt
        if eval_region.sum() < 50:
            continue
        fills = {}
        fills["mean_color"] = np.where(O[..., None], rgb[vis].mean(0).astype(np.uint8), occ_img)
        fills["telea"], _ = lay.amodal_complete(occ_img, vis, O, use_lama=False)
        fills["lama"], _ = lay.amodal_complete(occ_img, vis, O, use_lama=True)
        if "sd" in methods:
            import sd_fill
            fills["sd"], _ = lay.amodal_complete(occ_img, vis, O, fill_fn=sd_fill.sd_object_fill, label=label, use_lama=False)
        for m in methods:
            ps, mae = psnr_region(fills[m], rgb, eval_region)
            r[m] = {"psnr": float(ps), "mae": float(mae)}
        rows.append(r)
        if len(panels) < 6:
            tiles = [rgb, occ_img] + [fills[m] for m in methods]
            panels.append(np.concatenate([cv2.resize(t, (256, 256)) for t in tiles], 1))
        print(f"[{len(rows)}/{a.n}] {label}: mask IoU {r['mask_iou']:.2f}", flush=True)
    summ = {"instances": len(rows), "mean_hidden_fraction": float(np.mean([r["hidden_frac"] for r in rows])),
            "mask_iou": float(np.mean([r["mask_iou"] for r in rows])),
            "mask_recall": float(np.mean([r["mask_recall"] for r in rows]))}
    for m in methods:
        summ[m] = {k: float(np.mean([r[m][k] for r in rows])) for k in ("psnr", "mae")}
    json.dump({"summary": summ, "per_instance": rows}, open(f"{OUT}/metrics.json", "w"), indent=2)
    Image.fromarray(np.concatenate(panels, 0)).save(f"{OUT}/panel.png")
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
