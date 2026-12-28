"""Builds REPORT.docx and REPORT.pdf (strictly <= 8 pages) with embedded architecture, benchmark, and qualitative figures."""
import os
import subprocess
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "out")


def make_architecture_figure(path):
    fig, ax = plt.subplots(figsize=(10.5, 2.75), dpi=300)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(-0.08, 2.72)
    ax.axis("off")

    boxes = [
        (0.15, 0.90, 1.35, 0.95, "#E8EEF5", "#1B365D", "Input RGB\n(≤ 768 px)"),
        (1.85, 1.50, 2.05, 0.92, "#DCEBFA", "#1F5A96", "1. Panoptic Seg.\nMask2Former Swin-T\n(6 Semantic Groups)"),
        (1.85, 0.30, 2.05, 0.92, "#FCE8D5", "#B85D19", "2. Monocular Depth\nDepth Anything V2\n(Relative Disparity)"),
        (4.25, 0.90, 1.95, 0.95, "#E3F2E1", "#2F855A", "3. Boundary Order\nLocal Strip Graph +\nKahn Topological Sort"),
        (6.55, 1.50, 1.90, 0.92, "#F3E5F5", "#6B3FA0", "4. Amodal + Matting\nOcc-Connected Hull,\nBig-LaMa + ViTMatte"),
        (6.55, 0.30, 1.90, 0.92, "#FFF3CD", "#9C6500", "5. Per-Layer Intrinsics\nMarigold-IID Lighting\n+ LaMa Albedo/Shading"),
        (8.80, 0.90, 1.55, 0.95, "#1B365D", "#1B365D", "RGBA Stack +\nAlbedo/Shading\n& Parallax GIF"),
    ]

    for x, y, w, h, fc, ec, txt in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                               facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=3)
        ax.add_patch(patch)
        tc = "white" if fc == "#1B365D" else "#1A202C"
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center",
                fontsize=8.3, fontweight="bold", color=tc, family="sans-serif", zorder=4)

    arrows = [
        ((1.54, 1.52), (1.81, 1.88), 0.0),
        ((1.54, 1.22), (1.81, 0.80), 0.0),
        ((3.94, 1.88), (4.21, 1.52), 0.0),
        ((3.94, 0.80), (4.21, 1.22), 0.0),
        ((6.24, 1.52), (6.51, 1.88), 0.0),
        ((6.24, 1.22), (6.51, 0.80), 0.0),
        ((8.49, 1.88), (8.76, 1.52), 0.0),
        ((8.49, 0.80), (8.76, 1.22), 0.0),
    ]
    for (x0, y0), (x1, y1), rad in arrows:
        arr = FancyArrowPatch((x0, y0), (x1, y1),
                              connectionstyle=f"arc3,rad={rad}",
                              arrowstyle="-|>,head_length=5,head_width=3",
                              linewidth=1.35, color="#4A5568", zorder=2)
        ax.add_patch(arr)

    # Clean bottom bypass path from Input RGB to Stage 5 (Intrinsics) below all boxes
    ax.plot([0.82, 0.82, 7.50], [0.86, 0.05, 0.05], color="#718096", linewidth=1.15, linestyle="--", zorder=1)
    bypass_tip = FancyArrowPatch((7.50, 0.05), (7.50, 0.26), arrowstyle="-|>,head_length=4.5,head_width=2.8",
                                 linewidth=1.15, color="#718096", zorder=2)
    ax.add_patch(bypass_tip)
    ax.text(4.15, -0.04, "Input RGB routed directly to Marigold-IID", ha="center", va="top",
            fontsize=7.3, style="italic", color="#4A5568")

    ax.text(5.25, 2.58, "Sequential Execution on 6 GB VRAM (Models Loaded & Freed Stage-by-Stage in fp16 / TorchScript)",
            ha="center", va="center", fontsize=8.5, style="italic", color="#2D3748")
    plt.tight_layout(pad=0.05)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_benchmark_figure(path):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.80), dpi=300)
    navy, teal, coral = "#1B365D", "#2B8CBE", "#D95F02"

    # Panel A: NYUv2 Kinect Occlusion Ordering
    ax = axes[0]
    cats = ["GT Touching\n(2,525 pairs)", "Pred. Touching\n(792 pairs)", "GT Disagree\n(207 pairs)", "Pred. Disagree\n(78 pairs)"]
    med = [81.47, 82.58, 18.36, 20.51]
    bnd = [86.65, 88.38, 81.64, 79.49]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(x - w / 2, med, w, label="Global Median", color="#A0AEC0")
    b2 = ax.bar(x + w / 2, bnd, w, label="Boundary (Ours)", color=navy)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)", fontsize=8.5)
    ax.set_title("(a) NYUv2 RGB-D Occlusion Order", fontsize=9, fontweight="bold", color=navy)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.0)
    ax.legend(fontsize=7.2, frameon=False, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=6.6)

    # Panel B: Amodal Mask Completion
    ax = axes[1]
    mcats = ["Hidden IoU", "Hidden Recall", "Hidden Prec.", "Full-Obj IoU"]
    clos = [0.001, 0.001, 0.018, 0.671]
    hull = [0.521, 0.593, 0.907, 0.832]
    x2 = np.arange(len(mcats))
    ax.bar(x2 - w / 2, clos, w, label="Morph. Closing", color="#CBD5E0")
    b2 = ax.bar(x2 + w / 2, hull, w, label="Occ-Hull (Ours)", color=teal)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score (0–1)", fontsize=8.5)
    ax.set_title("(b) Amodal Mask Completion (N=110)", fontsize=9, fontweight="bold", color=navy)
    ax.set_xticks(x2)
    ax.set_xticklabels(mcats, fontsize=7.2)
    ax.legend(fontsize=7.2, frameon=False, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")

    # Panel C: Hidden-Region Appearance Fill PSNR
    ax = axes[2]
    methods = ["SD-1.5\nInpaint", "Mean\nColor", "OpenCV\nTelea", "Big-LaMa\n(Ours)"]
    psnrs = [12.98, 15.05, 16.07, 17.19]
    cols = ["#E2E8F0", "#A0AEC0", "#63B3ED", coral]
    b3 = ax.bar(np.arange(4), psnrs, 0.52, color=cols, edgecolor="#2D3748", linewidth=0.6)
    ax.set_ylim(10, 19.2)
    ax.set_ylabel("Hidden-Region PSNR (dB)", fontsize=8.5)
    ax.set_title("(c) Hidden Appearance Fill (N=30)", fontsize=9, fontweight="bold", color=navy)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(methods, fontsize=7.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar in b3:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.18,
                f"{bar.get_height():.2f} dB", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    for a in axes:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)

    plt.tight_layout(pad=0.6)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_occlusion_crop(src_panel, dst_path):
    im = Image.open(src_panel)
    arr = np.array(im)
    h_tile = arr.shape[0] // 6
    picks = np.concatenate([arr[0:h_tile], arr[2 * h_tile:3 * h_tile], arr[4 * h_tile:5 * h_tile]], axis=0)
    bar_h = 34
    canvas = np.full((picks.shape[0] + bar_h, picks.shape[1], 3), 27, dtype=np.uint8)
    canvas[:, :, 0], canvas[:, :, 1], canvas[:, :, 2] = 27, 54, 93
    canvas[bar_h:] = picks
    fig, ax = plt.subplots(figsize=(10.2, 5.2), dpi=260)
    ax.imshow(canvas)
    ax.axis("off")
    labels = ["Original GT", "Synthetic Occluder", "Mean Color", "OpenCV Telea", "Big-LaMa (Ours)", "SD-1.5 Inpaint"]
    w_tile = picks.shape[1] / 6.0
    for i, lb in enumerate(labels):
        ax.text((i + 0.5) * w_tile, bar_h * 0.55, lb, color="white", ha="center", va="center",
                fontsize=9.5, fontweight="bold")
    plt.tight_layout(pad=0)
    fig.savefig(dst_path, dpi=260, bbox_inches="tight")
    plt.close(fig)


def _set_cell_bg(cell, hex_color):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top=52, bottom=52, left=85, right=85):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r0 = p.add_run("Layered Representations from a Single Image  |  Page ")
    r0.font.size = Pt(8.5)
    r0.font.color.rgb = RGBColor(110, 120, 135)

    for fld_text in ["PAGE", None, "NUMPAGES"]:
        if fld_text is None:
            rm = p.add_run(" of ")
            rm.font.size = Pt(8.5)
            rm.font.color.rgb = RGBColor(110, 120, 135)
            continue
        run = p.add_run()
        run.font.size = Pt(8.5)
        run.font.color.rgb = RGBColor(110, 120, 135)
        fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
        instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> %s </w:instrText>' % (nsdecls("w"), fld_text))
        fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
        fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
        run._r.append(fldChar1)
        run._r.append(instrText)
        run._r.append(fldChar2)
        run._r.append(fldChar3)


def _add_heading_border(paragraph, hex_color="1B365D"):
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="8" w:space="2" w:color="{hex_color}"/></w:pBdr>')
    pPr.append(pBdr)


def build_docx(docx_path, fig_arch, fig_bench, fig_occ):
    doc = docx.Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11.0)
    sec.top_margin = Inches(0.60)
    sec.bottom_margin = Inches(0.60)
    sec.left_margin = Inches(0.68)
    sec.right_margin = Inches(0.68)
    _add_page_number_footer(sec)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.0)
    normal.font.color.rgb = RGBColor(30, 36, 48)
    normal.paragraph_format.space_after = Pt(4.2)
    normal.paragraph_format.line_spacing = 1.12

    NAVY = RGBColor(27, 54, 93)
    TEAL = RGBColor(31, 90, 150)
    MUTED = RGBColor(90, 102, 118)

    def h1(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(8.0)
        p.paragraph_format.space_after = Pt(3.2)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        r.bold = True
        r.font.size = Pt(12.4)
        r.font.color.rgb = NAVY
        _add_heading_border(p)
        return p

    def h2(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(5.2)
        p.paragraph_format.space_after = Pt(1.8)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        r.bold = True
        r.font.size = Pt(10.5)
        r.font.color.rgb = TEAL
        return p

    def body(parts):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        for item in (parts if isinstance(parts, list) else [(parts, False, False)]):
            txt, b, it = item
            r = p.add_run(txt)
            r.bold = b
            r.italic = it
        return p

    def bullet(lead, rest, size=None):
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(2.2)
        p.paragraph_format.line_spacing = 1.09
        r1 = p.add_run(lead)
        r1.bold = True
        r2 = p.add_run(rest)
        if size:
            r1.font.size = Pt(size)
            r2.font.size = Pt(size)
        return p

    def add_fig(img_path, width_in, caption):
        if not os.path.exists(img_path):
            return
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(3.0)
        p.paragraph_format.space_after = Pt(1.5)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(img_path, width=Inches(width_in))
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.paragraph_format.space_after = Pt(4.5)
        cr = cp.add_run(caption)
        cr.italic = True
        cr.font.size = Pt(8.8)
        cr.font.color.rgb = MUTED

    def add_table(headers, rows, col_widths, caption=None):
        if caption:
            cp = doc.add_paragraph()
            cp.paragraph_format.space_before = Pt(3.5)
            cp.paragraph_format.space_after = Pt(1.8)
            cp.paragraph_format.keep_with_next = True
            cr = cp.add_run(caption)
            cr.bold = True
            cr.font.size = Pt(9.2)
            cr.font.color.rgb = NAVY

        tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        tblBorders = parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="single" w:sz="6" w:space="0" w:color="1B365D"/>'
            '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1B365D"/>'
            '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E0"/>'
            '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
            '</w:tblBorders>'
        )
        tbl._tbl.tblPr.append(tblBorders)

        hdr_cells = tbl.rows[0].cells
        trPr = tbl.rows[0]._tr.get_or_add_trPr()
        trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
        trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        for j, htxt in enumerate(headers):
            c = hdr_cells[j]
            c.width = Inches(col_widths[j])
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_bg(c, "1B365D")
            _set_cell_margins(c, top=55, bottom=55, left=75, right=75)
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(htxt)
            r.bold = True
            r.font.size = Pt(8.8)
            r.font.color.rgb = RGBColor(255, 255, 255)

        for i, rdata in enumerate(rows):
            row_cells = tbl.rows[i + 1].cells
            rtrPr = tbl.rows[i + 1]._tr.get_or_add_trPr()
            rtrPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
            bg = "F4F7FA" if i % 2 == 1 else "FFFFFF"
            is_bold_row = any(str(x).startswith("*") for x in rdata)
            for j, val in enumerate(rdata):
                c = row_cells[j]
                c.width = Inches(col_widths[j])
                c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                _set_cell_bg(c, "EBF3FA" if is_bold_row else bg)
                _set_cell_margins(c, top=45, bottom=45, left=75, right=75)
                p = c.paragraphs[0]
                p.paragraph_format.space_after = Pt(0)
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
                sval = str(val).lstrip("*")
                r = p.add_run(sval)
                r.bold = is_bold_row
                r.font.size = Pt(8.8)

        sp = doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(2.0)

    # ---- TITLE BANNER ----
    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_after = Pt(2.0)
    tr = tp.add_run("Layered Representations from a Single Image")
    tr.bold = True
    tr.font.size = Pt(17.5)
    tr.font.color.rgb = NAVY

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.paragraph_format.space_after = Pt(2.5)
    sr = sub.add_run("Depth-Ordered Semantic RGBA Decomposition, Amodal Completion, and Per-Layer Intrinsic Split on a 6 GB GPU")
    sr.italic = True
    sr.font.size = Pt(10.2)
    sr.font.color.rgb = TEAL

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta.paragraph_format.space_after = Pt(5.5)
    mr = meta.add_run("Shreyan Saha (23F2003749)  |  Deep Learning for Computer Vision Project  |  Repository: github.com/sahashreyan/23f2003749-dlcv-project")
    mr.font.size = Pt(8.8)
    mr.font.color.rgb = MUTED

    # ---- 1. PROBLEM & MOTIVATION ----
    h1("1. Problem Statement & Motivation")
    body([
        ("Decomposing a single RGB bitmap into a stack of interpretable, re-composable RGBA layers bridges flat pixel rasters and structured 2.5D scene representations. Explicit foreground object layers with completed occluded geometry, soft alpha mattes, and separated intrinsic reflectance (", False, False),
        ("albedo", False, True),
        (") and illumination (", False, False),
        ("shading", False, True),
        (") directly enable object removal and rearrangement, depth-driven parallax animation, and layer-selective relighting without leaving disocclusion holes or lighting seams.", False, False),
    ])
    body("We engineer and benchmark a complete single-image layered representation pipeline constrained to a laptop NVIDIA GeForce RTX 4050 GPU (6 GB VRAM, 16 GB RAM), addressing all three project deliverables:")
    bullet("(a) Full Semantic Grouping: ", "All 133 COCO panoptic categories (80 countable thing classes and 53 stuff classes) are mapped into six interpretable semantic groups: people, animals, vehicles, furniture, objects, and background.")
    bullet("(b) Boundary-Aware Depth Ordering (near → far): ", "A local boundary-strip occlusion graph resolved via Kahn's topological sort orders layers near-to-far, eliminating global median-depth inversions on slanted support surfaces.")
    bullet("(c) Per-Layer Intrinsic Split (Stretch Deliverable): ", "Learned latent-diffusion intrinsic decomposition (Marigold-IID Lighting v1.1) paired with Big-LaMa occlusion inpainting exports ghost-free albedo and shading RGBA layers.")

    add_fig(fig_arch, 7.05, "Figure 1: End-to-end modular pipeline. Models execute sequentially in fp16 / TorchScript and release GPU memory between stages to stay under 4.2 GB peak VRAM on a 6 GB RTX 4050.")

    # ---- 2. METHODOLOGY ----
    h1("2. System Architecture & Methodology")

    h2("2.1 Panoptic Segmentation & Complete 80-Thing Semantic Grouping (src/segment.py)")
    body([
        ("We run ", False, False),
        ("Mask2Former Swin-Tiny", True, False),
        (" trained on COCO Panoptic (133 classes) in half precision (fp16) on inputs capped at 768 px on the long side. A critical finding during visual verification was that mapping only primary categories (people, animals, vehicles, furniture) caused smaller foreground thing classes—such as TV remotes resting on a couch, skis under a skier, vases on a table, or books on a shelf—to default to the background layer behind their supporting furniture, inverting physical occlusion. Mapping all 80 foreground thing classes plus structural furniture stuff into five foreground groups (", False, False),
        ("people, animals, vehicles, furniture, objects", False, True),
        (") and merging remaining environmental stuff (walls, floor, sky, snow, grass, ceiling) and tiny fragments (<0.3% image area) into a single ", False, False),
        ("background", False, True),
        (" layer eliminates these inversions (+6.1 dB recomposition PSNR on cats.jpg).", False, False),
    ])

    h2("2.2 Monocular Depth & Boundary-Aware Topological Ordering (src/depth.py, src/layers.py)")
    body([
        ("Dense relative inverse depth d ∈ [0, 1] (larger = nearer) is predicted with ", False, False),
        ("Depth Anything V2 Small", True, False),
        (". Ordering layers solely by global mask median depth fails whenever a smaller object rests on the far side of an inclined support surface (e.g., a couch, bed, or dining table extending toward the lower camera frame), because the support surface's global median depth exceeds that of the object resting on top of it.", False, False),
    ])
    body([
        ("To resolve local occlusion accurately, ", False, False),
        ("boundary_order", True, False),
        (" dilates each foreground mask Mᵢ by a b = 6 px band Dᵢ. For every touching pair (i, j) with shared boundary support |Mᵢ ∩ Dⱼ| ≥ 10 and |Mⱼ ∩ Dᵢ| ≥ 10, we compute the local boundary depth contrast Δᵢⱼ = median(d[Mᵢ ∩ Dⱼ]) − median(d[Mⱼ ∩ Dᵢ]). Whenever |Δᵢⱼ| ≥ 0.02, we insert a directed edge i → j (nearer → farther) into an occlusion graph and sort layers via ", False, False),
        ("Kahn's topological sort", True, False),
        (", using global median depth only to break ties among non-touching objects or rare noisy 3-cycles.", False, False),
    ])

    h2("2.3 Occlusion-Connected Amodal Completion & Big-LaMa Inpainting (src/layers.py, src/lama_fill.py)")
    body([
        ("For foreground layer k with visible mask Mₖ, let Oₖ = ⋃ₘ<ₖ Mₘ denote all nearer occluding layers. Morphological closing recovers ~0% of moderate 20–45% occlusions, whereas a single image-wide convex hull falsely bridges disconnected fragments across unoccluded room space. We enforce a geometric invariant: ", False, False),
        ("two disconnected fragments of Mₖ can belong to the same occluded body only if they lie in the same connected component of Mₖ ∪ Oₖ.", True, True),
        (" Computing convex hulls per connected component of (Mₖ ∪ Oₖ) and intersecting with (Oₖ \\ Mₖ) recovers hidden regions across occluders with 90.7% precision without false room-spanning bridges.", False, False),
    ])
    body([
        ("For RGB appearance completion, classical OpenCV Telea inpainting produces radial Voronoi streaks and bleeds dark occluder shadow/fur halos across the completed layer. We integrate TorchScript ", False, False),
        ("Big-LaMa", True, False),
        (" (~40 ms single GPU pass): for object layers, we erode Mₖ by 2 px along its contact border with Oₖ to strip occluder boundary halos, isolate clean object texture outside Mₖ via Euclidean distance-transform nearest pixels, and inpaint the cropped hidden hole; for the background layer, we dilate the union of all foreground masks by 7×7 and reconstruct the clean background scene with Big-LaMa (with optional fp16 Stable Diffusion 1.5 inpainting also supported).", False, False),
    ])

    h2("2.4 Soft Alpha Matting & Per-Layer Intrinsic Split (src/matting.py, src/intrinsics.py)")
    body([
        ("Around each foreground contour, we build a narrow trimap uncertainty band (±1.2% of image size) and run ", False, False),
        ("ViTMatte-Small", True, False),
        (" to replace jagged binary boundaries with soft hair/fur alpha mattes while preserving opaque amodal hidden extensions. For the stretch deliverable, ", False, False),
        ("Marigold-IID Lighting v1.1", True, False),
        (" (4-step latent diffusion in fp16 with CPU offload; single-scale Retinex fallback) decomposes the image into reflectance albedo and illumination shading. To prevent ghost silhouettes of removed foreground objects from appearing in underlying layers, intrinsics.per_layer completes occluded regions of each layer's albedo and shading maps using Big-LaMa before attaching the layer's alpha channel.", False, False),
    ])

    add_table(
        ["Pipeline Stage", "Model / Algorithm", "Precision & Memory Strategy", "Latency / Image"],
        [
            ["1. Panoptic Segmentation", "Mask2Former Swin-Tiny (COCO 133-class)", "fp16, freed after inference (~0.6 GB)", "~0.35 s"],
            ["2. Monocular Depth", "Depth Anything V2 Small", "fp32 compact ViT-S, freed (~0.3 GB)", "~0.12 s"],
            ["3. Occlusion Ordering", "6-px Boundary Graph + Kahn Topo-Sort", "CPU NumPy / OpenCV morphological ops", "<0.02 s"],
            ["4. Amodal & BG Fill", "Occ-Connected Hull + Big-LaMa JIT", "TorchScript GPU crop pass, freed (~0.8 GB)", "~0.15 s"],
            ["5. Edge Matting", "ViTMatte-Small (Trimap Band Crop)", "Cropped ROI inference, freed (~0.5 GB)", "~0.45 s"],
            ["6. Intrinsic Split", "Marigold-IID Lighting v1.1 (4 steps)", "fp16 + diffusers CPU offload (~3.8 GB)", "~2.40 s"],
        ],
        [1.55, 2.25, 2.25, 1.05],
        caption="Table 1: Stage-by-stage model configuration and resource profile on NVIDIA RTX 4050 Laptop GPU (6 GB VRAM)."
    )

    # ---- 3. QUANTITATIVE EVALUATION ----
    h1("3. Quantitative Evaluation & Ablation Studies")

    h2("3.1 COCO val2017 Segmentation & Recomposition Ablations (src/evaluate.py)")
    body("On 40 randomly sampled COCO val2017 scenes spanning all 80 foreground thing classes (119 ground-truth object instances covering >1% image area), our pipeline recovers 89.9% of instances at IoU ≥ 0.50 (93.2% on primary large classes) with 0.789 mean matched IoU. Alpha-compositing layers far-to-near achieves 35.74 dB PSNR and 0.9883 SSIM. ViTMatte soft edges trade 0.87 dB pixel-exact PSNR for halo-free fur/hair transitions when layers are shifted during parallax animation.")

    add_table(
        ["Pipeline Variant (40 COCO val2017 Scenes, 119 GT Objects)", "Recall @ IoU 0.5", "Mean Matched IoU", "Recomp. PSNR (dB)", "Recomp. SSIM"],
        [
            ["Global Median Depth Order + Hard Feathered Alpha", "89.9% (107/119)", "0.789", "35.73", "0.9882"],
            ["*Boundary Topological Order + Big-LaMa Amodal Fill", "89.9% (107/119)", "0.789", "35.74", "0.9883"],
            ["Boundary Topological Order + Big-LaMa + ViTMatte", "89.9% (107/119)", "0.789", "34.87", "0.9862"],
        ],
        [3.15, 1.05, 1.05, 0.95, 0.90],
        caption="Table 2: End-to-end segmentation accuracy and recomposition ablations across all 80 COCO foreground thing classes."
    )

    h2("3.2 Ground-Truth Depth-Ordering Benchmark on NYUv2 RGB-D (src/depth_order_eval.py)")
    body([
        ("Because COCO lacks 3D depth ground truth, global median and boundary ordering agree on 90.5% of pairs without revealing which method is right on the remaining 9.5%. We therefore evaluated both methods on all ", False, False),
        ("145 indoor Kinect RGB-D test scenes of NYU Depth Dataset V2", True, False),
        (" against true metric sensor depth. While non-touching objects across a room are ordered at >95.7% global accuracy, compositing correctness depends on ", False, False),
        ("touching object boundaries", True, False),
        (" (|Δz_boundary,GT| > 5 cm). Across both ground-truth NYUv2 instances (2,525 touching pairs) and end-to-end Mask2Former predicted layers (792 touching pairs), boundary ordering improves local occlusion accuracy by +5.2 to +5.8 percentage points—and wins ", False, False),
        ("79.5%–81.6% of all touching pairs where the two methods disagree", True, False),
        (" (nearly 4× more accurate than global median depth).", False, False),
    ])

    add_table(
        ["NYUv2 RGB-D Protocol (145 Kinect Scenes)", "Touching Pairs", "Median Acc.", "Boundary Acc.", "Disagree Pairs", "Median on Disagree", "Boundary on Disagree"],
        [
            ["*A. NYUv2 Ground-Truth Object Instances", "2,525", "81.47%", "86.65% (+5.2%)", "207", "18.36%", "81.64% (4.4×)"],
            ["*B. End-to-End Mask2Former Predicted Layers", "792", "82.58%", "88.38% (+5.8%)", "78", "20.51%", "79.49% (3.9×)"],
        ],
        [2.25, 0.80, 0.80, 0.95, 0.75, 0.75, 0.80],
        caption="Table 3: Ground-truth 3D Kinect occlusion-ordering accuracy at shared object boundaries on NYUv2 test set."
    )

    h2("3.3 Synthetic-Occlusion Amodal Mask & Appearance Benchmark (src/occlusion_test.py)")
    body("To evaluate hidden-region completion objectively against known ground truth, we occluded real COCO object masks by 20%–45% (34.0% mean hidden area) using random boundary-centered ellipses. On 110 instances, our occlusion-connected convex hull raises hidden-region mask IoU from 0.001 (morphological closing) to 0.521 with 90.7% precision (0.832 full-object IoU). Across 30 instances comparing four RGB fill methods inside the predicted hidden region, Big-LaMa achieves the highest fidelity (17.19 dB PSNR, 28.00 MAE in ~40 ms), outperforming OpenCV Telea (+1.12 dB, −15.6% MAE), visible Mean Color (+2.14 dB), and crop-prompted Stable Diffusion 1.5 (+4.21 dB, which frequently continues surrounding context across small hull wedges).")

    add_table(
        ["Amodal Evaluation Dimension / Method", "Hidden IoU / PSNR", "Recall / MAE", "Precision / Latency", "Key Observation"],
        [
            ["Mask: Morphological Closing (close_frac=0.06)", "0.001 IoU", "0.001 Rec.", "1.8% Prec.", "Fails on >5% object cutouts"],
            ["*Mask: Occlusion-Connected Convex Hull (Ours)", "0.521 IoU", "0.593 Rec.", "90.7% Prec.", "0.832 full-object IoU (N=110)"],
            ["RGB Fill: Stable Diffusion 1.5 Inpainting", "12.98 dB", "52.71 MAE", "~7.50 s/obj", "Context bleed & hallucinations"],
            ["RGB Fill: Visible Mean Color Baseline", "15.05 dB", "41.52 MAE", "<0.01 s/obj", "Flat untextured patch"],
            ["RGB Fill: OpenCV Telea (Halo-Eroded Base)", "16.07 dB", "33.17 MAE", "~0.01 s/obj", "Radial piecewise streaks"],
            ["*RGB Fill: Big-LaMa Object Fill (Ours)", "17.19 dB", "28.00 MAE", "~0.04 s/obj", "Best structure & texture continuity"],
        ],
        [2.35, 1.05, 0.95, 1.05, 1.70],
        caption="Table 4: Synthetic-occlusion amodal mask completion (N=110) and hidden-region RGB appearance fill (N=30, 34% mean occlusion)."
    )

    add_fig(fig_bench, 7.05, "Figure 2: Summary of quantitative benchmarks: (a) NYUv2 Kinect 3D occlusion ordering, (b) amodal mask completion, and (c) hidden-region appearance PSNR.")

    # ---- 4. QUALITATIVE RESULTS & LIMITATIONS ----
    h1("4. Qualitative Analysis & Failure Modes")
    body([
        ("Across diverse indoor and outdoor scenes (Figures 3–4), the pipeline produces clean, directly editable RGBA stacks. On ", False, False),
        ("cats.jpg", False, True),
        (" (6 layers, 34.9 dB PSNR), boundary ordering places both cats and both TV remotes in front of the couch even though the couch has higher global median depth than the left cat (0.472 vs 0.464), and Big-LaMa fills continuous pink fabric beneath the cats. On ", False, False),
        ("people.jpg", False, True),
        (" (3 layers, 33.8 dB), skis and skier are separated into distinct layers while Big-LaMa reconstructs seamless snow tracks and slalom gate lines behind the removed skier. On ", False, False),
        ("street.jpg", False, True),
        (" (12 indoor living-room layers, 31.6 dB) and ", False, False),
        ("kitchen.jpg", False, True),
        (" (13 bedroom layers, 29.2 dB), foreground furniture, books, plants, and people are cleanly lifted off continuous painted walls, floral wallpaper, and hardwood flooring, while Marigold-IID separates directional window sunlight into shading and flat surface colors into albedo.", False, False),
    ])

    add_fig(os.path.join(OUT, "sheet_people_v2.png"), 6.65,
            "Figure 3a (people.jpg): Top: RGB, Depth Anything V2, Marigold Albedo, Marigold Shading. Bottom: Skis layer, Person layer, and Big-LaMa completed snow slope.")
    add_fig(os.path.join(OUT, "sheet_street_v2.png"), 6.65,
            "Figure 3b (street.jpg indoor scene): Top: RGB, Depth, Albedo, Shading. Bottom: Foreground vase, rug/table, TV, and Big-LaMa empty room background.")
    add_fig(os.path.join(OUT, "sheet_cats_v2.png"), 6.65,
            "Figure 3c (cats.jpg): Top: RGB, Depth, Albedo, Shading. Bottom: Right cat, Left cat, TV remote (extracted via 80-thing grouping), and backdrop.")

    add_fig(os.path.join(OUT, "zoom_matting_cats.png"), 4.55,
            "Figure 4a: Edge zoom on cat fur. Left: Gaussian-feathered binary mask (dark border halo). Right: ViTMatte-Small soft alpha.")
    add_fig(fig_occ, 6.45,
            "Figure 4b: Synthetic-occlusion qualitative panel. Big-LaMa extends object appearance cleanly inside the predicted hull wedge without Telea's global streaks or SD-1.5's grey-occluder continuation.")

    h2("Limitations & Future Work")
    bullet("1. Concave Amodal Geometry: ", "While occlusion-connected convex hulls achieve 90.7% precision with zero training cost, convex hulls under-predict concave hidden limbs, tails, or chair legs (59.3% recall). Integrating a dedicated learned amodal mask predictor (e.g., pix2gestalt or AISFormer) is the primary upgrade when >8 GB VRAM is available.")
    bullet("2. Extreme (>95%) Scene Coverage: ", "When foreground surfaces cover >97% of the camera frame (e.g., close-up couch + cats in cats.jpg), too few background pixels remain visible to infer room geometry, so lama_inpaint falls back to a smooth mean-color backdrop.")
    bullet("3. Thin Unannotated Accessories: ", "Sub-pixel or unannotated COCO accessories (e.g., thin ski poles in people.jpg) remain in the background layer; open-vocabulary segmentation (Grounded-SAM2) can capture arbitrary user-prompted parts.")

    # ---- 5. APPLICATIONS, REPRODUCIBILITY & REFERENCES ----
    h1("5. Interactive Applications, Reproducibility & References")
    body([
        ("The completed RGBA stacks directly power two downstream applications included in our repository: (1) ", False, False),
        ("2.5D Parallax Animation", True, False),
        (" (out/parallax.gif), which shifts layers horizontally in proportion to normalized relative depth while completed background and amodal regions prevent disocclusion gaps; and (2) an interactive ", False, False),
        ("Gradio Web Application", True, False),
        (" (app/demo.py), allowing users to upload arbitrary photographs, toggle ViTMatte edge refinement and Marigold-IID intrinsic decomposition, inspect individual depth-ordered layers on a checkerboard backdrop, and preview parallax motion.", False, False),
    ])
    body("All stages, automated unit tests (pytest tests/test_pipeline.py, 4/4 passing), benchmark scripts (COCO val2017, NYUv2 RGB-D, synthetic occlusion), and the fully executed Jupyter notebook (layered_representation.ipynb) are reproducible on a single 6 GB GPU via the repository README.")

    h2("References")
    refs = [
        ("[1] Cheng et al., ", '"Masked-attention Mask Transformer for Universal Image Segmentation (Mask2Former)," CVPR, 2022.'),
        ("[2] Yang et al., ", '"Depth Anything V2," NeurIPS, 2024.'),
        ("[3] Suvorov et al., ", '"Resolution-robust Large Mask Inpainting with Fourier Convolutions (LaMa)," WACV, 2022.'),
        ("[4] Yao et al., ", '"ViTMatte: Boosting Image Matting with Pretrained Plain Vision Transformers," Information Fusion, 2024.'),
        ("[5] Ke et al. / Kocsis et al., ", '"Marigold: Repurposing Diffusion-Based Image Generators for Monocular Depth and Intrinsic Image Decomposition," CVPR, 2024.'),
        ("[6] Silberman, Hoiem, Kohli, and Fergus, ", '"Indoor Segmentation and Support Inference from RGBD Images (NYU Depth V2)," ECCV, 2012.'),
        ("[7] Lin et al., ", '"Microsoft COCO: Common Objects in Context," ECCV, 2014.'),
    ]
    for lead, rest in refs:
        bullet(lead, rest, size=9.0)

    doc.save(docx_path)
    print("Saved DOCX:", docx_path)


def export_docx_to_pdf_word(docx_path, pdf_path):
    ps = (
        "$ErrorActionPreference='Stop'; "
        "$w = New-Object -ComObject Word.Application; "
        "$w.Visible = $false; $w.DisplayAlerts = 0; "
        f"$d = $w.Documents.Open('{docx_path}', $false, $true); "
        f"$d.SaveAs([ref]'{pdf_path}', [ref]17); "
        "$d.Close($false); $w.Quit()"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, timeout=60)
    print("Exported PDF via Microsoft Word:", pdf_path)


def main():
    fig_arch = os.path.join(OUT, "fig_architecture.png")
    fig_bench = os.path.join(OUT, "fig_benchmarks.png")
    fig_occ = os.path.join(OUT, "fig_occlusion_compact.png")
    make_architecture_figure(fig_arch)
    make_benchmark_figure(fig_bench)
    make_occlusion_crop(os.path.join(OUT, "occlusion", "panel.png"), fig_occ)

    docx_path = os.path.join(ROOT, "REPORT.docx")
    pdf_path = os.path.join(ROOT, "REPORT.pdf")
    build_docx(docx_path, fig_arch, fig_bench, fig_occ)
    export_docx_to_pdf_word(docx_path, pdf_path)

    import pypdf
    reader = pypdf.PdfReader(pdf_path)
    print("PDF page count:", len(reader.pages))


if __name__ == "__main__":
    main()
