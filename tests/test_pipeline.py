"""Automated unit tests for the single-image layered representation pipeline."""
import json, os, sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import segment, layers as lay, intrinsics


def test_semantic_grouping_coverage():
    assert segment.group_of("person") == "people"
    assert segment.group_of("cat") == "animals"
    assert segment.group_of("car") == "vehicles"
    assert segment.group_of("couch") == "furniture"
    assert segment.group_of("remote") == "objects"
    assert segment.group_of("skis") == "objects"
    assert segment.group_of("sky-other-merged") == "background"
    assert segment.group_of("wall-brick") == "background"
    total_things_mapped = sum(len(v) for v in segment.GROUPS.values())
    assert total_things_mapped >= 80


def test_boundary_order_resolves_inclined_support_surface():
    # Slanted table/couch spanning y=40..120 with depth increasing toward bottom (0.30 at y=40 -> 0.90 at y=119)
    H, W = 128, 128
    y_grid = np.linspace(0.2, 0.9, H)[:, None] * np.ones((H, W))
    depth = y_grid.astype(np.float32)
    surface = np.zeros((H, W), bool)
    surface[40:120, 10:118] = True
    obj = np.zeros((H, W), bool)
    obj[45:65, 50:78] = True
    surface_vis = surface & ~obj
    # Object sits on far part of surface: locally taller/nearer than surface (0.56 vs ~0.50), while global surface median is ~0.64
    depth[obj] = 0.56
    assert lay._med(surface_vis, depth) > lay._med(obj, depth)
    order = lay.boundary_order([surface_vis, obj], depth)
    assert order == [1, 0], f"Expected object (1) in front of surface (0), got {order}"


def test_amodal_hull_respects_occlusion_connectivity():
    H, W = 120, 160
    rgb = np.full((H, W, 3), 180, np.uint8)
    m = np.zeros((H, W), bool)
    m[30:80, 15:45] = True
    m[30:80, 115:145] = True
    # Case 1: occluder in middle DOES NOT touch the two fragments -> must NOT bridge across open space
    occ_separate = np.zeros((H, W), bool)
    occ_separate[40:70, 65:95] = True
    _, am1 = lay.amodal_complete(rgb, m, occ_separate, mode="hull", use_lama=False)
    assert am1.sum() == m.sum()

    # Case 2: occluder bridges across the two fragments -> hull completes the occluded middle bar
    occ_bridging = np.zeros((H, W), bool)
    occ_bridging[25:85, 45:115] = True
    _, am2 = lay.amodal_complete(rgb, m, occ_bridging, mode="hull", use_lama=False)
    assert am2.sum() > m.sum() + 2000


def test_build_composite_and_schema(tmp_path):
    H, W = 128, 160
    x = np.linspace(40, 220, W, dtype=np.uint8)[None, :]
    rgb = np.broadcast_to(np.stack([x, np.flip(x, 1), np.full_like(x, 120)], -1), (H, W, 3)).copy()
    m1 = np.zeros((H, W), bool); m1[30:90, 40:100] = True
    m2 = np.zeros((H, W), bool); m2[20:105, 25:125] = True; m2 &= ~m1
    bg = ~(m1 | m2)
    rgb[m1] = (220, 60, 60)
    rgb[m2] = (60, 140, 210)
    depth = np.zeros((H, W), np.float32)
    depth[bg] = 0.1; depth[m2] = 0.5; depth[m1] = 0.85
    segs = [
        {"mask": m2, "label": "couch", "group": "furniture", "score": 0.95},
        {"mask": m1, "label": "cat", "group": "animals", "score": 0.98},
        {"mask": bg, "label": "wall-brick", "group": "background", "score": 0.99},
    ]
    im = Image.fromarray(rgb)
    layers = lay.build_layers(im, segs, depth, use_lama=False)
    assert [l["label"] for l in layers] == ["cat", "couch", "background"]
    assert layers[1]["amodal_mask"].sum() > layers[1]["mask"].sum()
    rec = lay.composite(layers)
    psnr = 10 * np.log10(255 ** 2 / (np.mean((rec.astype(float) - rgb.astype(float)) ** 2) + 1e-8))
    assert psnr > 32.0

    alb, shd = intrinsics.retinex(rgb)
    layers = intrinsics.per_layer(alb, shd, layers, use_lama=False)
    out_dir = lay.save_layers(layers, str(tmp_path), "sample")
    meta = json.load(open(os.path.join(out_dir, "layers.json")))
    assert len(meta) == 3
    for idx, item in enumerate(meta):
        assert item["index"] == idx
        assert item["amodal_area"] >= item["visible_area"] > 0
        assert os.path.exists(os.path.join(out_dir, item["file"]))
        assert os.path.exists(os.path.join(out_dir, item["albedo_file"]))
        assert os.path.exists(os.path.join(out_dir, item["shading_file"]))
