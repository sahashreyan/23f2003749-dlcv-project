"""Ground-truth depth-ordering evaluation on NYUv2 RGB-D test set (145 indoor Kinect scenes).
Compares median-depth ordering vs boundary-aware topological ordering against true Kinect 3D metric depth:
  1. Global pairwise depth accuracy: pairs (i, j) with |z_gt(i) - z_gt(j)| > 0.10 m.
  2. Boundary occlusion accuracy: touching pairs (i, j) where |z_gt(boundary_i) - z_gt(boundary_j)| > 0.05 m.
Evaluated both on NYUv2 ground-truth object instances and on Mask2Former predicted foreground layers."""
import argparse, io, json, os, sys, urllib.request
import numpy as np, cv2, pyarrow.parquet as pq
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
import segment, layers as lay
from depth import estimate_depth

NYU_URL = "https://huggingface.co/datasets/jagennath-hari/nyuv2/resolve/main/data/test-00000-of-00001.parquet"
NYU_PATH = os.path.join(os.path.expanduser("~"), ".cache", "nyuv2", "test.parquet")
# NYUv2 40-class background stuff IDs: 1=wall, 2=floor, 22=ceiling (1-indexed in standard NYUv2 40-class mapping)
BG_SEM_IDS = {0, 1, 2, 22}


def _decode(cell):
    return np.array(Image.open(io.BytesIO(cell["bytes"])))


def _eval_masks(masks, pred_depth, gt_meters, band=6):
    """Given list of boolean masks, predicted relative depth (larger=nearer), and Kinect depth in meters (smaller=nearer),
    return counts of correct pairs for median ordering and boundary ordering on (global_pairs, boundary_occlusion_pairs)."""
    n = len(masks)
    if n < 2:
        return None
    order_med = sorted(range(n), key=lambda i: -lay._med(masks[i], pred_depth))
    order_bnd = lay.boundary_order(masks, pred_depth, band=band)
    rank_med = {idx: r for r, idx in enumerate(order_med)}  # smaller rank = predicted nearer
    rank_bnd = {idx: r for r, idx in enumerate(order_bnd)}

    valid = gt_meters > 0.05
    z_med = []
    for m in masks:
        vm = m & valid
        z_med.append(float(np.median(gt_meters[vm])) if vm.sum() >= 20 else np.nan)

    k = np.ones((2 * band + 1, 2 * band + 1), np.uint8)
    dil = [cv2.dilate(m.astype(np.uint8), k).astype(bool) for m in masks]

    stats = {"global_total": 0, "global_med_ok": 0, "global_bnd_ok": 0,
             "touch_total": 0, "touch_med_ok": 0, "touch_bnd_ok": 0,
             "disagree_touch_total": 0, "disagree_touch_med_ok": 0, "disagree_touch_bnd_ok": 0}
    for i in range(n):
        for j in range(i + 1, n):
            if np.isnan(z_med[i]) or np.isnan(z_med[j]):
                continue
            # 1) Global median sensor depth comparison (smaller z_med = physically closer overall)
            if abs(z_med[i] - z_med[j]) > 0.10:
                gt_i_nearer = z_med[i] < z_med[j]
                stats["global_total"] += 1
                stats["global_med_ok"] += int((rank_med[i] < rank_med[j]) == gt_i_nearer)
                stats["global_bnd_ok"] += int((rank_bnd[i] < rank_bnd[j]) == gt_i_nearer)
            # 2) Touching boundary local occlusion comparison (which object is physically in front AT their shared boundary?)
            bi = masks[i] & dil[j] & valid
            bj = masks[j] & dil[i] & valid
            if bi.sum() >= 15 and bj.sum() >= 15:
                zbi, zbj = float(np.median(gt_meters[bi])), float(np.median(gt_meters[bj]))
                if abs(zbi - zbj) > 0.05:
                    gt_i_occludes_j = zbi < zbj
                    m_ok = int((rank_med[i] < rank_med[j]) == gt_i_occludes_j)
                    b_ok = int((rank_bnd[i] < rank_bnd[j]) == gt_i_occludes_j)
                    stats["touch_total"] += 1
                    stats["touch_med_ok"] += m_ok
                    stats["touch_bnd_ok"] += b_ok
                    if (rank_med[i] < rank_med[j]) != (rank_bnd[i] < rank_bnd[j]):
                        stats["disagree_touch_total"] += 1
                        stats["disagree_touch_med_ok"] += m_ok
                        stats["disagree_touch_bnd_ok"] += b_ok
    return stats


def _agg(list_of_stats):
    s = [x for x in list_of_stats if x is not None]
    tot_g = sum(x["global_total"] for x in s)
    tot_t = sum(x["touch_total"] for x in s)
    tot_d = sum(x["disagree_touch_total"] for x in s)
    return {
        "scenes_with_pairs": len(s),
        "global_pairs": tot_g,
        "global_accuracy_median": sum(x["global_med_ok"] for x in s) / max(tot_g, 1),
        "global_accuracy_boundary": sum(x["global_bnd_ok"] for x in s) / max(tot_g, 1),
        "touching_boundary_pairs": tot_t,
        "boundary_occlusion_accuracy_median": sum(x["touch_med_ok"] for x in s) / max(tot_t, 1),
        "boundary_occlusion_accuracy_boundary": sum(x["touch_bnd_ok"] for x in s) / max(tot_t, 1),
        "disagreement_touching_pairs": tot_d,
        "disagreement_accuracy_median": sum(x["disagree_touch_med_ok"] for x in s) / max(tot_d, 1),
        "disagreement_accuracy_boundary": sum(x["disagree_touch_bnd_ok"] for x in s) / max(tot_d, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=145)
    ap.add_argument("--out", default="out/eval")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(NYU_PATH), exist_ok=True)
    if not os.path.exists(NYU_PATH):
        urllib.request.urlretrieve(NYU_URL, NYU_PATH)
    os.makedirs(a.out, exist_ok=True)
    t = pq.read_table(NYU_PATH)
    n_rows = min(a.n, t.num_rows)

    gt_stats, pred_stats = [], []
    for idx in range(n_rows):
        rgb = _decode(t["rgb"][idx].as_py())
        raw_d = _decode(t["depth"][idx].as_py()).astype(np.float32)
        gt_m = raw_d / 1000.0 if raw_d.max() > 50 else raw_d
        sem = _decode(t["semantic"][idx].as_py())
        inst = _decode(t["instance"][idx].as_py())
        if sem.ndim == 3:
            sem = sem[..., 0]
        if inst.ndim == 3:
            inst = inst[..., 0]
        H, W = rgb.shape[:2]
        min_px = int(0.005 * H * W)

        im = Image.fromarray(rgb).convert("RGB")
        pred_d = estimate_depth(im)

        # Protocol A: NYUv2 ground-truth instances ((sem, inst) pairs excluding wall/floor/ceiling)
        gt_masks = []
        pairs = np.unique(np.stack([sem.ravel(), inst.ravel()], 1), axis=0)
        for s_id, i_id in pairs:
            if int(s_id) in BG_SEM_IDS or (int(i_id) == 0 and int(s_id) == 0):
                continue
            m = (sem == s_id) & (inst == i_id)
            if m.sum() >= min_px:
                gt_masks.append(m)
        gt_stats.append(_eval_masks(gt_masks, pred_d, gt_m))

        # Protocol B: End-to-end Mask2Former predicted foreground layers
        segs = segment.segment(im)
        p_masks = [s["mask"] for s in segs if s["group"] != "background" and s["mask"].sum() >= int(0.003 * H * W)]
        pred_stats.append(_eval_masks(p_masks, pred_d, gt_m))
        if (idx + 1) % 25 == 0 or idx + 1 == n_rows:
            print(f"[{idx+1}/{n_rows}] evaluated", flush=True)

    summary = {
        "dataset": "NYUv2 RGB-D test split",
        "num_scenes": n_rows,
        "gt_instances_protocol": _agg(gt_stats),
        "predicted_layers_protocol": _agg(pred_stats),
    }
    out_file = os.path.join(a.out, "depth_order_nyuv2.json")
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
