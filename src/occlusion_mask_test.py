"""Mask-completion-only variant of the occlusion benchmark (no SD, fast): closing vs convex hull."""
import json, os, sys, random
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(__file__))
import layers as lay
from run_all import load
from evaluate import gt_masks
from occlusion_test import make_occluder

d = json.load(open("coco/instances_val2017.json"))
coco = {"cats": {c["id"]: c["name"] for c in d["categories"]}, "anns_by_img": {}}
for an in d["annotations"]:
    coco["anns_by_img"].setdefault(an["image_id"], []).append(an)
imgs = [i for i in d["images"] if i["id"] in coco["anns_by_img"] and os.path.exists(f"coco/images/{i['file_name']}")]
rng = random.Random(1); rng.shuffle(imgs)
res = {"closing": [], "hull": []}
n = 0
for info in imgs:
    im = load(f"coco/images/{info['file_name']}"); rgb = np.array(im); H, W = rgb.shape[:2]
    c = [(l, m) for l, m in gt_masks(coco, info["id"], im.width / info["width"], im.size) if 0.03 * H * W < m.sum() < 0.4 * H * W]
    if not c: continue
    _, M = rng.choice(c)
    lab, nl = ndi.label(M)
    if nl > 1: M = lab == (1 + np.argmax(ndi.sum(M, lab, range(1, nl + 1))))
    O = make_occluder(M, rng); vis = M & ~O; hid = M & O
    if vis.sum() < 0.3 * M.sum() or hid.sum() < 100: continue
    for mode in res:
        _, am = lay.amodal_complete(rgb, vis, O, mode=mode)
        ph = am & ~vis & O
        inter = (ph & hid).sum()
        # full amodal mask IoU vs ground-truth full object (includes visible part)
        res[mode].append({"hidden_iou": inter / max((ph | hid).sum(), 1), "hidden_recall": inter / hid.sum(),
                          "hidden_precision": inter / max(ph.sum(), 1), "full_iou": ((am | vis) & M).sum() / max(((am | vis) | M).sum(), 1)})
    n += 1
    if n >= 200: break
out = {m: {k: float(np.mean([r[k] for r in v])) for k in v[0]} for m, v in res.items()}
out["instances"] = n
json.dump(out, open("out/occlusion/mask_metrics.json", "w"), indent=2)
print(json.dumps(out, indent=2))
