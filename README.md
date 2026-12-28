# Layered Representations from a Single Image

Given a single RGB bitmap image, this pipeline decomposes the scene into a **depth-ordered stack of RGBA layers** with semantic grouping, amodal/background occlusion completion, soft alpha matting, and per-layer intrinsic decomposition (`albedo` & `shading`), engineered to run sequentially on a **6 GB laptop GPU** (NVIDIA RTX 4050).

## Deliverables Covered
- **(a) Semantic grouping:** Maps all 133 COCO panoptic categories (80 `thing` + 53 `stuff` classes) into interpretable groups: `people`, `animals`, `vehicles`, `furniture`, `objects`, and `background`.
- **(b) Depth ordering (`near -> far`):** Boundary-aware topological ordering (`src/layers.py`) compares monocular depth on both sides of shared segment boundaries, resolving inclined support-surface inversions (e.g., cats/remotes on a couch, items on tables/shelves).
- **(c) Per-layer intrinsic split (stretch):** Learned intrinsic decomposition (`Marigold-IID lighting` with single-scale Retinex fallback) completed across occluded regions with `Big-LaMa` to export `layer_XX_albedo.png` and `layer_XX_shading.png` per layer.

## Repository Structure
```text
├── layered_representation.ipynb   # Executed end-to-end Jupyter notebook (all stages + visuals + metrics)
├── make_notebook.py               # Script to regenerate layered_representation.ipynb
├── REPORT.pdf                     # 6-page technical report (methodology, ablations, benchmarks, limitations)
├── requirements.txt               # Python dependencies
├── app/
│   └── demo.py                    # Interactive Gradio UI (RGBA layers, parallax GIF, albedo/shading)
├── src/
│   ├── segment.py                 # Mask2Former Swin-T COCO panoptic segmentation & semantic grouping
│   ├── depth.py                   # Depth Anything V2 Small relative depth estimation
│   ├── layers.py                  # Boundary-aware ordering, occlusion-connected hull completion, RGBA export
│   ├── lama_fill.py               # Big-LaMa TorchScript structure-preserving hole & amodal completion
│   ├── sd_fill.py                 # Optional class-prompted Stable Diffusion 1.5 inpainting
│   ├── matting.py                 # ViTMatte-small trimap-band alpha refinement
│   ├── intrinsics.py              # Marigold-IID per-layer albedo & shading decomposition
│   ├── run_all.py                 # Batch CLI runner
│   ├── evaluate.py                # COCO val2017 segmentation & recomposition ablation benchmark
│   ├── depth_order_eval.py        # NYUv2 RGB-D Kinect ground-truth depth-ordering benchmark
│   ├── occlusion_mask_test.py     # Synthetic-occlusion amodal mask benchmark (closing vs hull)
│   └── occlusion_test.py          # Synthetic-occlusion appearance fill benchmark (Mean, Telea, LaMa, SD)
├── tests/
│   └── test_pipeline.py           # Automated pytest unit tests
├── data/                          # Sample input RGB scenes (cats, kitchen, people, street)
└── out/                           # Generated RGBA layer stacks, JSON metadata, parallax GIF, benchmark JSONs
```

## Quick Start

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```
*(Model checkpoints download automatically to `~/.cache/huggingface` and `~/.cache/torch/hub/checkpoints/big-lama.pt` on first run.)*

### 2. Run the End-to-End Notebook
Open `layered_representation.ipynb` in VS Code / Jupyter Lab, or re-execute from the terminal:
```powershell
python make_notebook.py
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3000 layered_representation.ipynb
```

### 3. Batch CLI
```powershell
python src/run_all.py --data data --out out --matting --intrinsics
```
Each scene writes `out/<scene>/layer_XX_<group>_<label>.png`, `layer_XX_albedo.png`, `layer_XX_shading.png`, `layers.json`, `depth.png`, and `recomposed.png`.

### 4. Interactive Gradio Demo
```powershell
python app/demo.py
```
Opens at `http://127.0.0.1:7860` with layer gallery, 2.5D parallax GIF, recomposition check, and Marigold albedo/shading outputs.

### 5. Quantitative Benchmarks & Unit Tests
```powershell
pytest tests/test_pipeline.py -v
python src/evaluate.py --n 40
python src/depth_order_eval.py --n 145
python src/occlusion_mask_test.py
python src/occlusion_test.py --n 30
```

## Summary of Quantitative Results
- **COCO val2017 (40 scenes, all 80 `thing` classes, 119 instances):** `89.9%` instance recall@IoU0.5, `0.789` mean matched IoU, `35.74 dB` / `0.9883 SSIM` recomposition (`34.87 dB` / `0.9862 SSIM` with ViTMatte feathered edges).
- **NYUv2 RGB-D Kinect Depth Ordering (145 indoor test scenes):** Boundary-aware ordering improves local occlusion accuracy over global median depth on touching object pairs from `81.5% -> 86.7%` (ground-truth instances, 2,525 pairs) and `82.6% -> 88.4%` (predicted layers, 792 pairs), winning **`79.5%–81.6%`** of disagreement cases.
- **Synthetic-Occlusion Amodal Completion:** Occlusion-connected hull raises hidden-region mask IoU from `0.001` (morphological closing) to **`0.521`** (`90.7%` precision, `0.832` full-object IoU across 110 objects); `Big-LaMa` achieves the highest hidden-region appearance fidelity (**`17.19 dB` PSNR / `28.00` MAE**) ahead of Telea (`16.07 dB`), Mean Color (`15.05 dB`), and SD-1.5 (`12.98 dB`).
