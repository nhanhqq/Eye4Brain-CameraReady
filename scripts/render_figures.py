#!/usr/bin/env python3
"""Render publication-grade confusion matrices, ablation, and per-subject figures.

Reads structured JSON tables from results/ and produces crisp vector PDF + 300-DPI PNG
figures in assets/figures/ matching the Eye4Brain journal visual palette.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

# Journal-grade color palette harmonized with assets/architecture.png
NAVY_DARK = "#12263F"
SLATE_TEXT = "#334155"
MUTED_TEXT = "#64748B"
BORDER_COLOR = "#CBD5E1"
GRID_COLOR = "#E2E8F0"
BG_WHITE = "#FFFFFF"

# Sequential academic colormap (white -> soft ice blue -> steel blue -> deep navy)
CM_STOPS = [
    (0.00, (248, 250, 253)),
    (0.18, (223, 236, 248)),
    (0.45, (148, 190, 224)),
    (0.75, (53, 114, 168)),
    (1.00, (20, 52, 92)),
]

# Teal sequential colormap for Subject-Dependent panels to distinguish protocols cleanly
CM_STOPS_TEAL = [
    (0.00, (247, 252, 251)),
    (0.18, (217, 240, 235)),
    (0.45, (130, 198, 186)),
    (0.75, (38, 134, 122)),
    (1.00, (16, 74, 69)),
]


def _interp_color(val: float, stops: list[tuple[float, tuple[int, int, int]]]) -> tuple[int, int, int]:
    v = max(0.0, min(1.0, val))
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t0 <= v <= t1:
            u = (v - t0) / max(t1 - t0, 1e-9)
            return tuple(int(round(c0[k] + u * (c1[k] - c0[k]))) for k in range(3))
    return stops[-1][1]


def _rgb_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _luminance(rgb: tuple[int, int, int]) -> float:
    return (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255.0


def _esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def _save_svg_as_pdf_and_png(svg_text: str, out_stem: Path, dpi: int = 300) -> None:
    """Convert vector SVG to both vector PDF and high-DPI PNG via PyMuPDF (fitz)."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    svg_bytes = svg_text.encode("utf-8")
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(stream=svg_bytes, filetype="svg")
        pdf_bytes = doc.convert_to_pdf()
        pdf_path = out_stem.with_suffix(".pdf")
        pdf_path.write_bytes(pdf_bytes)

        pdf_doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        page = pdf_doc[0]
        zoom = dpi / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        pix.save(str(out_stem.with_suffix(".png")))
        doc.close()
        pdf_doc.close()
    except ImportError:
        svg_path = out_stem.with_suffix(".svg")
        svg_path.write_text(svg_text, encoding="utf-8")
        raise RuntimeError(
            "PyMuPDF (fitz) is required to rasterize SVG to PDF/PNG. "
            f"Saved raw vector SVG to {svg_path}."
        )


def _draw_cm_group(
    bench: dict[str, Any],
    ox: float,
    oy: float,
    grid_size: float,
    panel_tag: str | None = None,
    use_teal: bool = False,
    show_colorbar: bool = True,
) -> list[str]:
    """Return SVG elements for one confusion matrix panel positioned at (ox, oy)."""
    els: list[str] = []
    names: list[str] = bench["class_names"]
    counts: list[list[int]] = bench["confusion_matrix_counts"]
    pcts: list[list[float]] = bench["confusion_matrix_row_pct"]
    k = len(names)
    cell = grid_size / k
    stops = CM_STOPS_TEAL if use_teal else CM_STOPS
    grad_id = f"cb_{bench['dataset_key']}_{bench['protocol']}_{int(ox)}_{int(oy)}"

    m = bench["metrics"]
    proto_label = "Cross-Subject (LOSO)" if bench["protocol"] == "cross_subject" else "Subject-Dependent"
    title_prefix = f"{panel_tag}  " if panel_tag else ""
    title = f"{title_prefix}{bench['dataset']} — {proto_label}"
    subtitle = (
        f"Acc {m['accuracy']['mean']:.2f} ± {m['accuracy']['sd']:.2f}%   ·   "
        f"Macro-F1 {m['macro_f1']['mean']:.2f} ± {m['macro_f1']['sd']:.2f}%   ·   "
        f"AUC {m['roc_auc_macro_ovr']['mean']:.2f}%   ·   N = {bench['total_evaluated_sequences']:,}"
    )

    # Panel title & metric subtitle
    if panel_tag:
        els.append(
            f'<text x="{ox - 46:.1f}" y="{oy - 36:.1f}" font-family="Helvetica, Arial, sans-serif" '
            f'font-size="16" font-weight="700" fill="{NAVY_DARK}">{_esc(panel_tag)}</text>'
        )
        els.append(
            f'<text x="{ox - 24:.1f}" y="{oy - 36:.1f}" font-family="Helvetica, Arial, sans-serif" '
            f'font-size="14.5" font-weight="700" fill="{NAVY_DARK}">{_esc(bench["dataset"] + " — " + proto_label)}</text>'
        )
    else:
        els.append(
            f'<text x="{ox + grid_size / 2:.1f}" y="{oy - 38:.1f}" text-anchor="middle" '
            f'font-family="Helvetica, Arial, sans-serif" font-size="15.5" font-weight="700" fill="{NAVY_DARK}">'
            f'{_esc(title)}</text>'
        )

    sub_x = ox - 24.0 if panel_tag else ox + grid_size / 2
    sub_anchor = "start" if panel_tag else "middle"
    els.append(
        f'<text x="{sub_x:.1f}" y="{oy - 16:.1f}" text-anchor="{sub_anchor}" '
        f'font-family="Helvetica, Arial, sans-serif" font-size="10.5" fill="{MUTED_TEXT}">'
        f'{_esc(subtitle)}</text>'
    )

    # Matrix cells
    pct_font = 13.5 if k == 4 else 11.8
    cnt_font = 9.5 if k == 4 else 8.8
    for r in range(k):
        for c in range(k):
            pct = pcts[r][c]
            cnt = counts[r][c]
            rgb = _interp_color(pct / 100.0, stops)
            fill = _rgb_hex(rgb)
            is_dark = _luminance(rgb) < 0.56
            fg_main = "#FFFFFF" if is_dark else NAVY_DARK
            fg_sub = "#DCE9F7" if is_dark else MUTED_TEXT

            cx = ox + c * cell
            cy = oy + r * cell
            els.append(
                f'<rect x="{cx:.2f}" y="{cy:.2f}" width="{cell:.2f}" height="{cell:.2f}" '
                f'fill="{fill}" stroke="#FFFFFF" stroke-width="1.6"/>'
            )
            if r == c:
                # Subtle crisp inner highlight on diagonal cells
                els.append(
                    f'<rect x="{cx + 2.0:.2f}" y="{cy + 2.0:.2f}" width="{cell - 4.0:.2f}" '
                    f'height="{cell - 4.0:.2f}" fill="none" stroke="#FFFFFF" stroke-opacity="0.45" stroke-width="1.2"/>'
                )
            fw = "700" if r == c else "600"
            els.append(
                f'<text x="{cx + cell / 2:.2f}" y="{cy + cell * 0.48:.2f}" text-anchor="middle" '
                f'font-family="Helvetica, Arial, sans-serif" font-size="{pct_font}" font-weight="{fw}" '
                f'fill="{fg_main}">{pct:.1f}%</text>'
            )
            els.append(
                f'<text x="{cx + cell / 2:.2f}" y="{cy + cell * 0.72:.2f}" text-anchor="middle" '
                f'font-family="Helvetica, Arial, sans-serif" font-size="{cnt_font}" fill="{fg_sub}">'
                f'({cnt:,})</text>'
            )

    # Crisp outer border
    els.append(
        f'<rect x="{ox:.2f}" y="{oy:.2f}" width="{grid_size:.2f}" height="{grid_size:.2f}" '
        f'fill="none" stroke="{NAVY_DARK}" stroke-width="1.2"/>'
    )

    # Y-axis (True Emotion) labels
    for r, cname in enumerate(names):
        y_mid = oy + (r + 0.5) * cell + 4.0
        els.append(
            f'<text x="{ox - 10:.1f}" y="{y_mid:.1f}" text-anchor="end" '
            f'font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="600" '
            f'fill="{SLATE_TEXT}">{_esc(cname)}</text>'
        )

    # X-axis (Predicted Emotion) labels
    for c, cname in enumerate(names):
        x_mid = ox + (c + 0.5) * cell
        els.append(
            f'<text x="{x_mid:.1f}" y="{oy + grid_size + 18:.1f}" text-anchor="middle" '
            f'font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="600" '
            f'fill="{SLATE_TEXT}">{_esc(cname)}</text>'
        )

    # Axis titles
    els.append(
        f'<text x="{ox + grid_size / 2:.1f}" y="{oy + grid_size + 39:.1f}" text-anchor="middle" '
        f'font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="700" '
        f'fill="{NAVY_DARK}">Predicted Label</text>'
    )
    y_axis_x = ox - 68.0
    y_axis_y = oy + grid_size / 2
    els.append(
        f'<text x="{y_axis_x:.1f}" y="{y_axis_y:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 {y_axis_x:.1f} {y_axis_y:.1f})" '
        f'font-family="Helvetica, Arial, sans-serif" font-size="11.5" font-weight="700" '
        f'fill="{NAVY_DARK}">True Label</text>'
    )

    # Colorbar (rendered as 100 discrete vector bands for 100% viewer/PDF compatibility)
    if show_colorbar:
        cb_x = ox + grid_size + 16.0
        cb_w = 13.0
        n_steps = 100
        step_h = grid_size / n_steps
        for s_i in range(n_steps):
            val = 1.0 - (s_i + 0.5) / n_steps
            fill_c = _rgb_hex(_interp_color(val, stops))
            sy_pos = oy + s_i * step_h
            els.append(
                f'<rect x="{cb_x:.2f}" y="{sy_pos:.2f}" width="{cb_w:.2f}" '
                f'height="{step_h + 0.35:.2f}" fill="{fill_c}" stroke="none"/>'
            )
        els.append(
            f'<rect x="{cb_x:.1f}" y="{oy:.1f}" width="{cb_w:.1f}" height="{grid_size:.1f}" '
            f'fill="none" stroke="{BORDER_COLOR}" stroke-width="0.9"/>'
        )
        for tick in (0, 25, 50, 75, 100):
            ty = oy + grid_size * (1.0 - tick / 100.0)
            els.append(
                f'<line x1="{cb_x + cb_w:.1f}" y1="{ty:.1f}" x2="{cb_x + cb_w + 4:.1f}" y2="{ty:.1f}" '
                f'stroke="{SLATE_TEXT}" stroke-width="0.9"/>'
            )
            els.append(
                f'<text x="{cb_x + cb_w + 7:.1f}" y="{ty + 3.5:.1f}" font-family="Helvetica, Arial, sans-serif" '
                f'font-size="9.5" fill="{MUTED_TEXT}">{tick}%</text>'
            )
        cb_lbl_x = cb_x + cb_w + 42.0
        cb_lbl_y = oy + grid_size / 2
        els.append(
            f'<text x="{cb_lbl_x:.1f}" y="{cb_lbl_y:.1f}" text-anchor="middle" '
            f'transform="rotate(90 {cb_lbl_x:.1f} {cb_lbl_y:.1f})" '
            f'font-family="Helvetica, Arial, sans-serif" font-size="9.5" fill="{MUTED_TEXT}">Row Recall (%)</text>'
        )

    return els


def render_confusion_matrices(summary: dict[str, Any], fig_dir: Path, dpi: int) -> None:
    benchmarks = {(b["dataset_key"], b["protocol"]): b for b in summary["benchmarks"]}

    # 1. Individual figures (4)
    specs = [
        ("SEEDIV", "cross_subject", "cm_seed_iv_cross_subject", False),
        ("SEEDIV", "subject_dependent", "cm_seed_iv_subject_dependent", True),
        ("SEEDV", "cross_subject", "cm_seed_v_cross_subject", False),
        ("SEEDV", "subject_dependent", "cm_seed_v_subject_dependent", True),
    ]
    for ds_key, proto, stem, teal in specs:
        b = benchmarks[(ds_key, proto)]
        grid_size = 300.0 if ds_key == "SEEDIV" else 330.0
        width = grid_size + 195.0
        height = grid_size + 125.0
        ox, oy = 95.0, 68.0
        els = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
            f'viewBox="0 0 {width:.0f} {height:.0f}">',
            f'<rect width="100%" height="100%" fill="{BG_WHITE}"/>',
        ]
        els.extend(_draw_cm_group(b, ox=ox, oy=oy, grid_size=grid_size, panel_tag=None, use_teal=teal, show_colorbar=True))
        els.append("</svg>")
        _save_svg_as_pdf_and_png("\n".join(els), fig_dir / stem, dpi=dpi)

    # 2. Combined 2x2 publication figure
    grid_size = 310.0
    width = 1040.0
    height = 945.0
    els = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
        f'viewBox="0 0 {width:.0f} {height:.0f}">',
        f'<rect width="100%" height="100%" fill="{BG_WHITE}"/>',
        # Main figure title
        f'<text x="42" y="34" font-family="Helvetica, Arial, sans-serif" font-size="18.5" font-weight="700" '
        f'fill="{NAVY_DARK}">Eye4Brain — Aggregated Confusion Matrices on SEED-IV and SEED-V</text>',
        f'<text x="42" y="54" font-family="Helvetica, Arial, sans-serif" font-size="11.2" fill="{MUTED_TEXT}">'
        f'Row-normalized recall (%) and pooled sequence counts aggregated across all cross-validation folds and seeds (7, 42).</text>',
        f'<line x1="42" y1="66" x2="{width - 42:.0f}" y2="66" stroke="{GRID_COLOR}" stroke-width="1.2"/>',
    ]

    placements = [
        ("SEEDIV", "cross_subject", "a", 104.0, 132.0, False),
        ("SEEDIV", "subject_dependent", "b", 602.0, 132.0, True),
        ("SEEDV", "cross_subject", "c", 104.0, 566.0, False),
        ("SEEDV", "subject_dependent", "d", 602.0, 566.0, True),
    ]
    for ds_key, proto, tag, ox, oy, teal in placements:
        els.extend(
            _draw_cm_group(
                benchmarks[(ds_key, proto)],
                ox=ox,
                oy=oy,
                grid_size=grid_size,
                panel_tag=tag,
                use_teal=teal,
                show_colorbar=True,
            )
        )

    els.append("</svg>")
    _save_svg_as_pdf_and_png("\n".join(els), fig_dir / "confusion_matrices_2x2", dpi=dpi)


def render_ablation_figure(ablation: dict[str, Any], fig_dir: Path, dpi: int) -> None:
    """Render 2-panel paired accuracy-drop ablation chart (Architectural P01-P14 & Modality P15-P16)."""
    catalog = [c for c in ablation["catalog"] if c["variant_id"] != "P00"]
    lookup = {(r["dataset"], r["protocol"], r["variant_id"]): r for r in ablation["results"]}

    arch_ids = [c["variant_id"] for c in catalog if c["variant_id"] not in ("P15", "P16")]
    mod_ids = ["P15", "P16"]
    name_map = {c["variant_id"]: f"{c['variant_id']}  {c['name']}" for c in catalog}

    series = [
        ("SEED-IV", "cross_subject", "SEED-IV Cross-Subject", "#2563EB"),
        ("SEED-IV", "subject_dependent", "SEED-IV Subject-Dependent", "#0D9488"),
        ("SEED-V", "cross_subject", "SEED-V Cross-Subject", "#7C3AED"),
        ("SEED-V", "subject_dependent", "SEED-V Subject-Dependent", "#D97706"),
    ]

    width = 1060.0
    row_h = 35.0
    top_y = 112.0
    arch_h = len(arch_ids) * row_h
    gap_y = 58.0
    mod_top_y = top_y + arch_h + gap_y
    mod_h = len(mod_ids) * (row_h + 6.0)
    height = mod_top_y + mod_h + 62.0

    label_x = 264.0
    plot_x0 = 280.0
    plot_x1 = 1015.0
    plot_w = plot_x1 - plot_x0

    els = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
        f'viewBox="0 0 {width:.0f} {height:.0f}">',
        f'<rect width="100%" height="100%" fill="{BG_WHITE}"/>',
        f'<text x="36" y="34" font-family="Helvetica, Arial, sans-serif" font-size="18" font-weight="700" '
        f'fill="{NAVY_DARK}">Eye4Brain — Leave-One-Component-Out Ablation Impact</text>',
        f'<text x="36" y="54" font-family="Helvetica, Arial, sans-serif" font-size="11" fill="{MUTED_TEXT}">'
        f'Paired subject-level accuracy drop ΔAcc = Full Eye4Brain − Ablation (percentage points) with 95% bootstrap CIs (10,000 resamples; matched 150-epoch protocol).</text>',
    ]

    # Legend strip
    leg_x = 36.0
    leg_y = 78.0
    for _, _, lbl, color in series:
        els.append(f'<circle cx="{leg_x + 6:.1f}" cy="{leg_y - 4:.1f}" r="4.5" fill="{color}"/>')
        els.append(
            f'<line x1="{leg_x - 2:.1f}" y1="{leg_y - 4:.1f}" x2="{leg_x + 14:.1f}" y2="{leg_y - 4:.1f}" '
            f'stroke="{color}" stroke-width="2"/>'
        )
        els.append(
            f'<text x="{leg_x + 20:.1f}" y="{leg_y:.1f}" font-family="Helvetica, Arial, sans-serif" '
            f'font-size="10.8" font-weight="600" fill="{SLATE_TEXT}">{_esc(lbl)}</text>'
        )
        leg_x += 235.0

    def draw_section(
        ids: list[str],
        sec_title: str,
        y_start: float,
        r_height: float,
        x_min: float,
        x_max: float,
        ticks: list[float],
    ) -> None:
        sec_h = len(ids) * r_height
        els.append(
            f'<text x="36" y="{y_start - 10:.1f}" font-family="Helvetica, Arial, sans-serif" '
            f'font-size="12.5" font-weight="700" fill="{NAVY_DARK}">{_esc(sec_title)}</text>'
        )

        def sx(val: float) -> float:
            return plot_x0 + (val - x_min) / (x_max - x_min) * plot_w

        # Alternating row shading
        for idx, vid in enumerate(ids):
            ry = y_start + idx * r_height
            if idx % 2 == 0:
                els.append(
                    f'<rect x="30" y="{ry:.1f}" width="{plot_x1 - 30:.1f}" height="{r_height:.1f}" '
                    f'fill="#F8FAFC"/>'
                )
            els.append(
                f'<text x="{label_x:.1f}" y="{ry + r_height / 2 + 4:.1f}" text-anchor="end" '
                f'font-family="Helvetica, Arial, sans-serif" font-size="11" font-weight="600" '
                f'fill="{SLATE_TEXT}">{_esc(name_map[vid])}</text>'
            )

        # Vertical gridlines & zero reference
        for t in ticks:
            tx = sx(t)
            is_zero = abs(t) < 1e-9
            stroke = NAVY_DARK if is_zero else GRID_COLOR
            sw = "1.3" if is_zero else "0.9"
            dash = ' stroke-dasharray="4,3"' if is_zero else ""
            els.append(
                f'<line x1="{tx:.1f}" y1="{y_start:.1f}" x2="{tx:.1f}" y2="{y_start + sec_h:.1f}" '
                f'stroke="{stroke}" stroke-width="{sw}"{dash}/>'
            )
            els.append(
                f'<text x="{tx:.1f}" y="{y_start + sec_h + 16:.1f}" text-anchor="middle" '
                f'font-family="Helvetica, Arial, sans-serif" font-size="10" fill="{MUTED_TEXT}">'
                f'{("+" + str(int(t)) if t > 0 else str(int(t)))} pp</text>'
            )

        # Plot CI error bars and markers
        offsets = [-9.0, -3.0, 3.0, 9.0]
        for idx, vid in enumerate(ids):
            cy_base = y_start + (idx + 0.5) * r_height
            for s_idx, (ds, proto, _, color) in enumerate(series):
                rec = lookup[(ds, proto, vid)]
                d = rec["delta_acc_pp"]
                if d is None:
                    continue
                cy = cy_base + offsets[s_idx]
                x_pt = sx(d["delta"])
                x_lo = sx(max(x_min, d["ci_low"]))
                x_hi = sx(min(x_max, d["ci_high"]))
                els.append(
                    f'<line x1="{x_lo:.1f}" y1="{cy:.1f}" x2="{x_hi:.1f}" y2="{cy:.1f}" '
                    f'stroke="{color}" stroke-width="1.8" stroke-opacity="0.85"/>'
                )
                els.append(
                    f'<circle cx="{x_pt:.1f}" cy="{cy:.1f}" r="3.4" fill="{color}" '
                    f'stroke="#FFFFFF" stroke-width="0.7"/>'
                )

        # Border
        els.append(
            f'<rect x="{plot_x0:.1f}" y="{y_start:.1f}" width="{plot_w:.1f}" height="{sec_h:.1f}" '
            f'fill="none" stroke="{BORDER_COLOR}" stroke-width="1.0"/>'
        )

    draw_section(
        arch_ids,
        "a   Architectural Component Ablations (P01–P14)",
        top_y,
        row_h,
        x_min=-1.0,
        x_max=7.0,
        ticks=[-1, 0, 1, 2, 3, 4, 5, 6, 7],
    )
    draw_section(
        mod_ids,
        "b   Single-Modality Controls (P15–P16)",
        mod_top_y,
        row_h + 6.0,
        x_min=0.0,
        x_max=28.0,
        ticks=[0, 5, 10, 15, 20, 25],
    )

    els.append(
        f'<text x="{(plot_x0 + plot_x1) / 2:.1f}" y="{height - 14:.1f}" text-anchor="middle" '
        f'font-family="Helvetica, Arial, sans-serif" font-size="11.2" font-weight="700" fill="{NAVY_DARK}">'
        f'Accuracy Drop When Component Is Removed (ΔAcc, percentage points; higher = greater contribution)</text>'
    )
    els.append("</svg>")
    _save_svg_as_pdf_and_png("\n".join(els), fig_dir / "ablation_summary", dpi=dpi)


def render_per_subject_figure(summary: dict[str, Any], fig_dir: Path, dpi: int) -> None:
    """Render side-by-side per-subject accuracy bars (Cross-Subject vs Subject-Dependent)."""
    benchmarks = {(b["dataset_key"], b["protocol"]): b for b in summary["benchmarks"]}
    width = 1040.0
    height = 420.0

    els = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
        f'viewBox="0 0 {width:.0f} {height:.0f}">',
        f'<rect width="100%" height="100%" fill="{BG_WHITE}"/>',
        f'<text x="40" y="32" font-family="Helvetica, Arial, sans-serif" font-size="17.5" font-weight="700" '
        f'fill="{NAVY_DARK}">Eye4Brain — Per-Subject Recognition Accuracy</text>',
        f'<text x="40" y="51" font-family="Helvetica, Arial, sans-serif" font-size="11" fill="{MUTED_TEXT}">'
        f'Seed-averaged accuracy per subject comparing Cross-Subject (LOSO) and Subject-Dependent protocols (dashed lines denote cohort means).</text>',
    ]

    # Legend top-right
    els.append('<rect x="690" y="21" width="12" height="12" rx="2" fill="#2B6CB0"/>')
    els.append(f'<text x="708" y="31" font-family="Helvetica, Arial, sans-serif" font-size="11" font-weight="600" fill="{SLATE_TEXT}">Cross-Subject (LOSO)</text>')
    els.append('<rect x="858" y="21" width="12" height="12" rx="2" fill="#0F766E"/>')
    els.append(f'<text x="876" y="31" font-family="Helvetica, Arial, sans-serif" font-size="11" font-weight="600" fill="{SLATE_TEXT}">Subject-Dependent</text>')

    panels = [
        ("SEEDIV", "a  SEED-IV (15 Subjects, 4 Classes)", 64.0, 488.0),
        ("SEEDV", "b  SEED-V (16 Subjects, 5 Classes)", 566.0, 1004.0),
    ]
    y_top, y_bot = 114.0, 356.0
    y_min, y_max = 55.0, 100.0

    def sy(val: float) -> float:
        return y_bot - (val - y_min) / (y_max - y_min) * (y_bot - y_top)

    for ds_key, title, x0, x1 in panels:
        cs = benchmarks[(ds_key, "cross_subject")]
        sd = benchmarks[(ds_key, "subject_dependent")]
        n_subj = len(cs["per_subject"])
        pw = x1 - x0
        cs_mean = cs["metrics"]["accuracy"]["mean"]
        sd_mean = sd["metrics"]["accuracy"]["mean"]

        els.append(
            f'<text x="{x0:.1f}" y="{y_top - 26:.1f}" font-family="Helvetica, Arial, sans-serif" '
            f'font-size="13.2" font-weight="700" fill="{NAVY_DARK}">{_esc(title)}</text>'
        )
        els.append(
            f'<text x="{x0:.1f}" y="{y_top - 9:.1f}" font-family="Helvetica, Arial, sans-serif" '
            f'font-size="10.2" font-weight="600" fill="#1E40AF">'
            f'Cross-Subject: {cs_mean:.2f} ± {cs["metrics"]["accuracy"]["sd"]:.2f}%</text>'
        )
        els.append(
            f'<text x="{x0 + 188:.1f}" y="{y_top - 9:.1f}" font-family="Helvetica, Arial, sans-serif" '
            f'font-size="10.2" font-weight="600" fill="#0F766E">'
            f'Subject-Dependent: {sd_mean:.2f} ± {sd["metrics"]["accuracy"]["sd"]:.2f}%</text>'
        )

        # Horizontal gridlines
        for tick in (60, 70, 80, 90, 100):
            ty = sy(float(tick))
            els.append(
                f'<line x1="{x0:.1f}" y1="{ty:.1f}" x2="{x1:.1f}" y2="{ty:.1f}" '
                f'stroke="{GRID_COLOR}" stroke-width="0.9"/>'
            )
            els.append(
                f'<text x="{x0 - 8:.1f}" y="{ty + 3.5:.1f}" text-anchor="end" '
                f'font-family="Helvetica, Arial, sans-serif" font-size="10" fill="{MUTED_TEXT}">{tick}%</text>'
            )

        # Bars
        slot_w = pw / n_subj
        bar_w = slot_w * 0.36
        for i in range(n_subj):
            subj_id = cs["per_subject"][i]["subject"]
            cs_acc = cs["per_subject"][i]["accuracy_mean"]
            sd_acc = sd["per_subject"][i]["accuracy_mean"]
            xc = x0 + (i + 0.5) * slot_w

            y_cs = sy(cs_acc)
            els.append(
                f'<rect x="{xc - bar_w - 0.8:.2f}" y="{y_cs:.2f}" width="{bar_w:.2f}" '
                f'height="{y_bot - y_cs:.2f}" rx="1.5" fill="#2B6CB0" fill-opacity="0.88"/>'
            )
            y_sd = sy(sd_acc)
            els.append(
                f'<rect x="{xc + 0.8:.2f}" y="{y_sd:.2f}" width="{bar_w:.2f}" '
                f'height="{y_bot - y_sd:.2f}" rx="1.5" fill="#0F766E" fill-opacity="0.88"/>'
            )
            els.append(
                f'<text x="{xc:.1f}" y="{y_bot + 16:.1f}" text-anchor="middle" '
                f'font-family="Helvetica, Arial, sans-serif" font-size="9.8" fill="{SLATE_TEXT}">S{subj_id}</text>'
            )

        # Mean reference lines (explicitly dashed as crisp short vector segments)
        y_csm = sy(cs_mean)
        y_sdm = sy(sd_mean)
        dash_len, gap_len = 6.0, 4.0
        pos = x0
        while pos < x1:
            seg_end = min(pos + dash_len, x1)
            els.append(
                f'<line x1="{pos:.1f}" y1="{y_csm:.1f}" x2="{seg_end:.1f}" y2="{y_csm:.1f}" '
                f'stroke="#1E40AF" stroke-width="1.6"/>'
            )
            els.append(
                f'<line x1="{pos:.1f}" y1="{y_sdm:.1f}" x2="{seg_end:.1f}" y2="{y_sdm:.1f}" '
                f'stroke="#0F766E" stroke-width="1.6"/>'
            )
            pos += dash_len + gap_len

        # Frame & axis title
        els.append(
            f'<rect x="{x0:.1f}" y="{y_top:.1f}" width="{pw:.1f}" height="{y_bot - y_top:.1f}" '
            f'fill="none" stroke="{BORDER_COLOR}" stroke-width="1.0"/>'
        )
        els.append(
            f'<text x="{(x0 + x1) / 2:.1f}" y="{y_bot + 36:.1f}" text-anchor="middle" '
            f'font-family="Helvetica, Arial, sans-serif" font-size="11" font-weight="700" fill="{NAVY_DARK}">Subject ID</text>'
        )

    els.append(
        f'<text x="20" y="{(y_top + y_bot) / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 20 {(y_top + y_bot) / 2:.1f})" '
        f'font-family="Helvetica, Arial, sans-serif" font-size="11.2" font-weight="700" fill="{NAVY_DARK}">Accuracy (%)</text>'
    )
    els.append("</svg>")
    _save_svg_as_pdf_and_png("\n".join(els), fig_dir / "per_subject_accuracy", dpi=dpi)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render publication-grade Eye4Brain figures.")
    parser.add_argument("--results-dir", default="results", help="Directory with summary_metrics.json & ablation_results.json")
    parser.add_argument("--out-dir", default="assets/figures", help="Output directory for PNG and PDF figures")
    parser.add_argument("--dpi", type=int, default=300, help="Raster DPI for PNG figures")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    fig_dir = Path(args.out_dir)
    summary = json.loads((res_dir / "summary_metrics.json").read_text(encoding="utf-8"))
    ablation = json.loads((res_dir / "ablation_results.json").read_text(encoding="utf-8"))

    render_confusion_matrices(summary, fig_dir, dpi=args.dpi)
    render_ablation_figure(ablation, fig_dir, dpi=args.dpi)
    render_per_subject_figure(summary, fig_dir, dpi=args.dpi)
    print(f"Rendered confusion matrices, ablation plot, and per-subject plot to {fig_dir}/ (PDF + {args.dpi} DPI PNG).")


if __name__ == "__main__":
    main()
