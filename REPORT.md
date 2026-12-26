# Technical Report: Layered Representations from a Single Image

## 1. Problem & Motivation
Decomposing a single RGB bitmap into a stack of interpretable, depth-ordered RGBA layers bridges flat pixel rasters and editable scene graphs. With explicit foreground layers, completed hidden regions, soft alpha mattes, and separated intrinsic appearance (`albedo` and `shading`), downstream applications—object removal/rearrangement, 2.5D parallax animation, layer-selective relighting, and compositing—can manipulate individual scene elements without leaving holes or lighting inconsistencies.

This project designs and evaluates a complete single-image layered decomposition system under a practical **6 GB laptop GPU budget** (NVIDIA GeForce RTX 4050, 16 GB system RAM), satisfying all three project deliverables:
1. **Semantic grouping:** Every layer is tagged with both fine-grained panoptic class and coarse semantic group (`people`, `animals`, `vehicles`, `furniture`, `objects`, `background`).
2. **Depth ordering (`near -> far`):** Layers are ordered via a boundary-aware occlusion graph rather than naive global depth medians.
3. **Per-layer intrinsic decomposition (stretch):** Each layer is decomposed into `albedo` and `shading` RGBA maps with occlusion completion behind removed foreground objects.

---

## 2. Method & System Architecture

To fit comfortably within 6 GB VRAM without sacrificing visual quality, models execute sequentially in half precision (`fp16`) or compact TorchScript/ViT variants and release GPU memory (`torch.cuda.empty_cache()`) between stages. Input images are capped at `768 px` on the long side.

### 2.1 Panoptic Segmentation & Full Semantic Grouping (`src/segment.py`)
We run `Mask2Former` with a Swin-Tiny backbone trained on COCO Panoptic (`facebook/mask2former-swin-tiny-coco-panoptic`, 133 classes: 80 foreground `thing` classes + 53 `stuff` classes).
- All 80 countable `thing` classes plus key structural furniture `stuff` classes (`shelf`, `cabinet-merged`, `table-merged`, `counter-merged`, `curtain`, `mirror-stuff`, `rug-merged`, `door-stuff`) are mapped into five foreground semantic groups: `people`, `animals`, `vehicles`, `furniture`, and `objects` (covering tabletop/handheld items such as `remote`, `skis`, `vase`, `book`, `potted plant`, `laptop`).
- Remaining scene `stuff` (`wall-*`, `floor-*`, `sky-*`, `snow`, `grass`, `tree-merged`, `ceiling-*`) forms the unified `background` layer. Small fragments below `0.3%` of image area are merged into the background to prevent layer clutter.

### 2.2 Monocular Depth & Boundary-Aware Topological Ordering (`src/depth.py`, `src/layers.py`)
We estimate dense relative inverse depth $d \in [0, 1]$ (larger = nearer) using `Depth Anything V2 Small` (`depth-anything/Depth-Anything-V2-Small-hf`).

**Why global median depth fails on support surfaces:** When an object (e.g., a cat or TV remote) rests on the far portion of a slanted support surface (a couch, bed, dining table, or floor rug) that extends toward the bottom of the camera frame, the support surface's *global* median depth often exceeds the object's median depth—inverting their compositing order and burying the object underneath the couch or table.

**Boundary-aware ordering (`boundary_order`):**
1. Dilate each foreground mask $M_i$ by a $b=6\text{ px}$ band ($D_i$).
2. For each pair $(i, j)$ with sufficient shared boundary support ($|M_i \cap D_j| \ge 10$ and $|M_j \cap D_i| \ge 10$), compare median depth strictly within the adjacent boundary strips:
   $$\Delta_{ij} = \operatorname{median}(d[M_i \cap D_j]) - \operatorname{median}(d[M_j \cap D_i])$$
3. Add a directed occlusion edge $i \to j$ ($i$ nearer than $j$) whenever $\Delta_{ij} > \tau$ ($\tau = 0.02$).
4. Sort the resulting directed graph via **Kahn's topological sort**, breaking ties and any rare noisy 3-cycles using global median depth.

### 2.3 Occlusion-Connected Amodal Completion & Big-LaMa Inpainting (`src/layers.py`, `src/lama_fill.py`)
For layer $k$ with visible mask $M_k$, let $O_k = \bigcup_{m < k} M_m$ be the union of all nearer foreground layers.
- **Mask completion:** Standard morphological closing only bridges thin slits and recovers `~0%` of large 20–45% occlusions. Conversely, taking a single global convex hull across an entire image falsely bridges disconnected object parts separated by open space. We observe a clean geometric invariant: *two disconnected fragments of $M_k$ can belong to a single occluded body only if they lie in the same connected component of $M_k \cup O_k$*. Computing convex hulls per connected component of $M_k \cup O_k$ and intersecting with $O_k \setminus M_k$ recovers hidden extents across occluders while never bridging across unoccluded room space.
- **Appearance completion (`Big-LaMa`):** Classical OpenCV Telea propagation produces Voronoi streak artifacts and bleeds dark occluder boundary halos into the completed surface. We integrate TorchScript `Big-LaMa` (`lama_fill.py`, single ~40 ms GPU pass):
  - For **object layers**, we erode $M_k$ by `2 px` along its contact border with $O_k$ to strip occluder shadow/fur halos, isolate object texture outside $M_k$ via Euclidean distance-transform nearest clean pixels, and inpaint the cropped hidden hole with `Big-LaMa`.
  - For the **background layer**, we dilate the union of all foreground masks by `7x7` and reconstruct the empty room/landscape with `Big-LaMa` (with optional `Stable Diffusion 1.5 Inpainting` in `fp16` + CPU offload also supported via `inpaint_fn`).

### 2.4 Soft Alpha Matting (`src/matting.py`)
Binary segmentation masks cause dark jagged halos along fur, hair, and anti-aliased edges. For each foreground instance crop, we construct a narrow uncertainty trimap band (`±1.2%` of image size) around the visible mask contour and run `ViTMatte-small` (`hustvl/vitmatte-small-composition-1k`), combining soft visible matte edges with the completed amodal hidden mask.

### 2.5 Per-Layer Intrinsic Appearance Split (`src/intrinsics.py`)
We run `Marigold-IID Lighting v1.1` (`prs-eth/marigold-iid-lighting-v1-1`, 4-step latent diffusion in `fp16` with CPU offload; single-scale Retinex fallback) to decompose the scene into reflectance `albedo` and illumination `shading`. Rather than naively slicing the input image's albedo/shading (which leaves ghost silhouettes of foreground objects baked into occluded layers and the background), `intrinsics.per_layer` inpaints occluded regions of each layer's `albedo` and `shading` maps using `Big-LaMa` before attaching each layer's soft alpha channel.

---

## 3. Quantitative Evaluation & Ablations

### 3.1 Segmentation & Recomposition Ablations on COCO val2017 (`src/evaluate.py`)
Evaluated on 40 randomly sampled `COCO val2017` scenes across **all 80 foreground `thing` classes** (119 ground-truth object instances covering `>1%` image area):

| Metric / Variant | Value | Notes |
|---|---|---|
| **Instance Recall @ IoU 0.5** | **89.9%** (`107 / 119`) | All 80 COCO `thing` classes (`93.2%` on large primary classes) |
| **Mean Matched IoU** | **0.789** | Mask2Former Swin-T (`fp16`) vs COCO polygon GT |
| **Recomposition (`median` order)** | **35.73 dB PSNR / 0.9882 SSIM** | Hard feathered alpha (`sigma=1.0`) |
| **Recomposition (`boundary` order)** | **35.74 dB PSNR / 0.9883 SSIM** | Prevents completed support surfaces from over-drawing foreground objects |
| **Recomposition (`boundary + ViTMatte`)** | **34.87 dB PSNR / 0.9862 SSIM** | Soft fur/hair mattes trade ~0.87 dB pixel PSNR for halo-free edges |
| **Pairwise Order Agreement** | **90.5%** | Boundary ordering overrides global median on **9.5%** of pairs |

### 3.2 Ground-Truth Depth-Ordering Benchmark on NYUv2 RGB-D (`src/depth_order_eval.py`)
Because COCO lacks 3D depth ground truth, we evaluated `median` vs `boundary` ordering on all **145 indoor Kinect RGB-D test scenes** of **NYU Depth Dataset V2** (`out/eval/depth_order_nyuv2.json`), measuring both global pairwise depth order ($|\Delta z_{\text{GT}}| > 10\text{ cm}$) and **local occlusion accuracy at touching object boundaries** ($|\Delta z_{\text{boundary,GT}}| > 5\text{ cm}$—the exact pairs where compositing order determines occlusion):

| Protocol (145 Kinect RGB-D Scenes) | Touching Pairs | Median Order Acc. | Boundary Order Acc. | Disagreement Pairs | Median Acc. on Disagreements | Boundary Acc. on Disagreements |
|---|---:|---:|---:|---:|---:|---:|
| **A. NYUv2 GT Object Instances** | 2,525 | 81.47% | **86.65%** (+5.18%) | 207 | 18.36% | **81.64%** (4.4×) |
| **B. Mask2Former Predicted Layers** | 792 | 82.58% | **88.38%** (+5.81%) | 78 | 20.51% | **79.49%** (3.9×) |

**Key finding:** Non-touching objects across a room are already ordered at `>95.7%` global accuracy by `Depth Anything V2`. However, on **touching/overlapping object pairs**, global median depth makes systematic errors (`~18%` error rate) whenever smaller objects rest on inclined furniture or counters. Whenever `boundary_order` overrides `median` depth on touching objects, **`boundary_order` matches true 3D Kinect occlusion 79.5%–81.6% of the time vs only 18.4%–20.5% for median ordering**.

### 3.3 Synthetic-Occlusion Amodal Completion Benchmark (`src/occlusion_mask_test.py`, `src/occlusion_test.py`)
We synthetically occluded real COCO ground-truth objects by `20%–45%` (`34.0%` mean occluded fraction) using random boundary-centered ellipses and compared mask completion (`110` instances) and hidden-region RGB appearance fills (`30` instances across all 4 methods):

#### A. Amodal Mask Completion (`110` instances)
| Mask Completion Strategy | Hidden-Region IoU | Hidden Recall | Hidden Precision | Full-Object IoU |
|---|---:|---:|---:|---:|
| Morphological Closing (`close_frac=0.06`) | 0.001 | 0.001 | 0.018 | 0.671 |
| **Occlusion-Connected Convex Hull (Ours)** | **0.521** | **0.593** | **0.907** | **0.832** |

#### B. Hidden-Region Appearance Fill (`30` instances, `34.0%` mean occlusion)
| Appearance Fill Method | Hidden-Region PSNR (dB) ↑ | Hidden-Region MAE (0–255) ↓ | Runtime / Object | Qualitative Behavior |
|---|---:|---:|---:|---|
| **Big-LaMa (`lama_object_fill`, Ours)** | **17.19** | **28.00** | **~0.04 s** | Smooth structure & texture continuation, zero halo bleed |
| OpenCV Telea (halo-eroded nearest base) | 16.07 | 33.17 | ~0.01 s | Piecewise radial streaks on textured surfaces |
| Visible Mean Color | 15.05 | 41.52 | <0.01 s | Flat constant patch |
| Stable Diffusion 1.5 Inpainting (`sd_fill.py`) | 12.98 | 52.71 | ~7.50 s | Continues surrounding context / occasional hallucinations |

---

## 4. Qualitative Analysis & Failure Modes
- **Support-surface ordering & clean background removal:** On `cats.jpg` (6 layers, `34.9 dB` recomposition PSNR), boundary ordering places both cats and both TV remotes in front of the couch despite the couch having a larger global median depth than the left cat (`0.472` vs `0.464`). On `people.jpg` (`33.8 dB`), `skis` and `person` are separated cleanly and `Big-LaMa` reconstructs continuous snow tracks and slalom lines behind the skier. On `street.jpg` (12 indoor layers, `31.6 dB`) and `kitchen.jpg` (13 bedroom layers, `29.2 dB`), `Big-LaMa` reconstructs floral wallpaper, painted walls, and hardwood flooring behind removed furniture.
- **ViTMatte fur refinement:** Zooming into cat fur (`out/zoom_matting_cats.png`) confirms that `ViTMatte` eliminates dark background border halos present in Gaussian-feathered binary masks.
- **Limitations:**
  1. *Concave amodal shapes:* While occlusion-connected convex hulls achieve `90.7%` precision on hidden pixels, they under-predict protruding concave limbs, tails, or chair legs (`59.3%` hidden recall). Replacing the geometric hull with a dedicated learned amodal segmentation network (e.g., pix2gestalt / AISFormer) is the primary accuracy upgrade when >6 GB VRAM is available.
  2. *Extreme >95% occlusion:* When foreground objects cover nearly the entire frame (e.g., `cats.jpg`, where couch + cats cover `>97%` of pixels), almost no true background wall/floor is visible to condition background inpainting, so `lama_inpaint` gracefully falls back to a smooth mean backdrop.
  3. *Thin unsegmented accessories:* Very thin structures not represented in COCO classes (e.g., ski poles in `people.jpg`) remain in the background layer rather than attaching to `person`.
