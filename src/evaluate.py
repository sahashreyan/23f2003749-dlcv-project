"""Quantitative evaluation on COCO val2017 subset.
Metrics: instance recall@IoU0.5 + mean matched IoU for thing classes (people/animals/vehicles),
recomposition PSNR/SSIM per variant (ablations), ordering agreement between median-depth and boundary ordering."""
import argparse, json, os, sys, random
import numpy as np, cv2, requests
from PIL import Image
from skimage.metrics import structural_similarity as ssim
sys.path.insert(0, os.path.dirname(__file__))
import segment, layers as lay, matting
from depth import estimate_depth
from run_all import load

THING_CATS = None


def gt_masks(coco, img_id, scale, size):
    W, H = size
    out = []
    for a in coco["anns_by_img"].get(img_id, []):
        if a["iscrowd"] or not isinstance(a["segmentation"], list):
            continue
        cname = coco["cats"][a["category_id"]]
        if segment.group_of(cname) == "background":
            continue
        m = np.zeros((H, W), np.uint8)
        for poly in a["segmentation"]:
            pts = (np.array(poly).reshape(-1, 2) * scale).astype(np.int32)
            cv2.fillPoly(m, [pts], 1)
        m = m.astype(bool)
        if m.sum() > 0.01 * H * W:
            out.append((cname, m))
    return out


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def kendall(o1, o2):
    pos = {x: i for i, x in enumerate(o2)}
    n, conc, tot = len(o1), 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            tot += 1
            conc += pos[o1[i]] < pos[o1[j]]
    return conc / tot if tot else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", default="out/eval")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = json.load(open("coco/instances_val2017.json"))
    coco = {"cats": {c["id"]: c["name"] for c in d["categories"]}, "anns_by_img": {}}
    for an in d["annotations"]:
        coco["anns_by_img"].setdefault(an["image_id"], []).append(an)
    imgs = [i for i in d["images"] if i["id"] in coco["anns_by_img"]]
    random.Random(0).shuffle(imgs)
    imgs = imgs[: a.n]
    os.makedirs("coco/images", exist_ok=True)

    rec_hits, rec_total, ious = 0, 0, []
    res = {k: {"psnr": [], "ssim": []} for k in ["median", "boundary", "boundary+matting"]}
    taus = []
    for k, info in enumerate(imgs):
        p = f"coco/images/{info['file_name']}"
        if not os.path.exists(p):
            open(p, "wb").write(requests.get(info["coco_url"]).content)
        im = load(p)
        scale = im.width / info["width"]
        arr = np.array(im)
        segs = segment.segment(im)
        dp = estimate_depth(im)
        # segmentation vs GT
        preds = [s["mask"] for s in segs if s["group"] != "background"]
        for cname, g in gt_masks(coco, info["id"], scale, im.size):
            rec_total += 1
            best = max([iou(g, pm) for pm in preds], default=0)
            ious.append(best)
            rec_hits += best >= 0.5
        for name, kw in [("median", dict(order="median")), ("boundary", dict(order="boundary")),
                         ("boundary+matting", dict(order="boundary", matte_fn=matting.matte))]:
            L = lay.build_layers(im, [dict(s) for s in segs], dp, amodal=True, **kw)
            r = lay.composite(L)
            res[name]["psnr"].append(10 * np.log10(255 ** 2 / np.mean((r.astype(float) - arr) ** 2 + 1e-8)))
            res[name]["ssim"].append(ssim(arr, r, channel_axis=2))
            if name == "median":
                om = [(l["label"], round(l["depth"], 4)) for l in L[:-1]]
            if name == "boundary":
                ob = [(l["label"], round(l["depth"], 4)) for l in L[:-1]]
        if len(om) > 1:
            taus.append(kendall(list(range(len(om))), [ob.index(x) if x in ob else 0 for x in om]))
        print(f"[{k+1}/{len(imgs)}] {info['file_name']}", flush=True)
    summary = {
        "images": len(imgs), "gt_instances": rec_total,
        "instance_recall@0.5": rec_hits / max(rec_total, 1),
        "mean_matched_IoU": float(np.mean(ious)),
        "recomposition": {k: {m: float(np.mean(v)) for m, v in d_.items()} for k, d_ in res.items()},
        "order_agreement_median_vs_boundary": float(np.mean(taus)) if taus else None,
    }
    json.dump(summary, open(os.path.join(a.out, "metrics.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
