"""Generator Figur Publikasi (300 DPI) & Laporan Akhir UAS Format IEEE 2-Kolom (.docx).

Proyek : Distributed 3D Ray Tracing & Fractal Render Farm (Tema 3 — Matriks 4096x4096)
Mata Kuliah : Komputasi Paralel dan Terdistribusi (3 SKS) — Universitas Siliwangi

Cara Pakai:
  1. Sesuaikan daftar anggota kelompok pada konstanta `AUTHORS` di bawah ini.
  2. Jalankan dari direktori proyek `KPT-UAS`:
       python docs/build_ieee_report_docx.py
  3. Output:
       - docs/figures/architecture_diagram.png
       - docs/figures/showcase_4k_composite.png
       - docs/LAPORAN_UAS_IEEE.docx
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Mm, Pt, RGBColor

# ==============================================================================
# KONFIGURASI IDENTITAS PENULIS (Silakan ubah sesuai data kelompok Anda)
# ==============================================================================
AUTHORS = [
    {
        "name": "[Nama Anggota 1]",
        "nim": "[NIM Anggota 1]",
        "affiliation": "Program Studi Informatika\nFakultas Teknik, Universitas Siliwangi\nTasikmalaya, Indonesia",
        "email": "[email1]@student.unsil.ac.id",
    },
    {
        "name": "[Nama Anggota 2]",
        "nim": "[NIM Anggota 2]",
        "affiliation": "Program Studi Informatika\nFakultas Teknik, Universitas Siliwangi\nTasikmalaya, Indonesia",
        "email": "[email2]@student.unsil.ac.id",
    },
    {
        "name": "[Nama Anggota 3]",
        "nim": "[NIM Anggota 3]",
        "affiliation": "Program Studi Informatika\nFakultas Teknik, Universitas Siliwangi\nTasikmalaya, Indonesia",
        "email": "[email3]@student.unsil.ac.id",
    },
]

COURSE_META = (
    "Mata Kuliah Komputasi Paralel dan Terdistribusi (3 SKS) — "
    "Dosen Pengampu: Ir. Randi Rizal, Ph.D. | Semester Ganjil 2026/2027"
)

# ==============================================================================
# PATH PROYEK
# ==============================================================================
DOCS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DOCS_DIR.parent
FIGURES_DIR = DOCS_DIR / "figures"
CHARTS_DIR = PROJECT_ROOT / "results" / "charts"
OUTPUTS_DIR = PROJECT_ROOT / "storage" / "outputs"
BENCHMARK_JSON = PROJECT_ROOT / "results" / "benchmark_results.json"
OUTPUT_DOCX = DOCS_DIR / "LAPORAN_UAS_IEEE.docx"

# Dimensi A4 (210 mm x 297 mm) dengan margin IEEE
PAGE_WIDTH_IN = 210.0 / 25.4  # ~8.2677 in
MARGIN_TOP_MM = 19.0
MARGIN_BOTTOM_MM = 25.4
MARGIN_LEFT_MM = 15.9
MARGIN_RIGHT_MM = 15.9
BODY_WIDTH_IN = (210.0 - MARGIN_LEFT_MM - MARGIN_RIGHT_MM) / 25.4  # ~7.0157 in
COL_SPACE_IN = 0.25
COL_WIDTH_IN = (BODY_WIDTH_IN - COL_SPACE_IN) / 2.0  # ~3.3829 in


# ==============================================================================
# BAGIAN 1: GENERATOR GAMBAR PUBLIKASI (300 DPI)
# ==============================================================================
def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str],
    facecolor: str,
    edgecolor: str,
    title_color: str = "#0F172A",
    body_color: str = "#1E293B",
    header_fill: str | None = None,
    title_size: float = 9.0,
    body_size: float = 7.4,
    linewidth: float = 1.4,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.3,rounding_size=1.0",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        zorder=2,
    )
    ax.add_patch(box)

    if header_fill:
        hdr_h = min(2.9, h * 0.34)
        hdr = FancyBboxPatch(
            (x, y + h - hdr_h),
            w,
            hdr_h,
            boxstyle="round,pad=0.3,rounding_size=0.8",
            facecolor=header_fill,
            edgecolor=edgecolor,
            linewidth=linewidth * 0.8,
            zorder=3,
        )
        ax.add_patch(hdr)
        ax.text(
            x + w / 2.0,
            y + h - hdr_h / 2.0,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color="#FFFFFF",
            family="DejaVu Sans",
            zorder=4,
        )
        body_y = y + (h - hdr_h) / 2.0
    else:
        ax.text(
            x + w / 2.0,
            y + h - 1.6,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            family="DejaVu Sans",
            zorder=4,
        )
        body_y = y + (h - 2.4) / 2.0

    if lines:
        ax.text(
            x + w / 2.0,
            body_y,
            "\n".join(lines),
            ha="center",
            va="center",
            fontsize=body_size,
            color=body_color,
            linespacing=1.32,
            family="DejaVu Sans",
            zorder=4,
        )


def _draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = "#334155",
    bidirectional: bool = False,
    label: str | None = None,
    label_pos: tuple[float, float] | None = None,
    linestyle: str = "-",
    lw: float = 1.4,
) -> None:
    style = "<|-|>" if bidirectional else "-|>"
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=11,
        linewidth=lw,
        linestyle=linestyle,
        color=color,
        zorder=5,
    )
    ax.add_patch(arr)
    if label and label_pos:
        ax.text(
            label_pos[0],
            label_pos[1],
            label,
            ha="center",
            va="center",
            fontsize=7.0,
            fontweight="bold",
            color=color,
            family="DejaVu Sans",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.7),
            zorder=6,
        )


def generate_architecture_diagram(out_path: Path) -> None:
    """Bangun diagram blok arsitektur hibrida 5 komponen wajib bergaya publikasi IEEE."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.0, 6.6), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 64)
    ax.axis("off")

    # Judul internal halus di kanvas atas
    ax.text(
        50,
        62.4,
        "Arsitektur Hibrida 5 Komponen — Distributed 3D Ray Tracing & Fractal Render Farm",
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
        family="DejaVu Sans",
    )

    # Baris 1: Web Dashboard (kiri) & 5. Monitoring Module (kanan)
    _draw_box(
        ax,
        x=4,
        y=50.5,
        w=42,
        h=9.2,
        title="Antarmuka Web Interaktif (src/web/)",
        lines=[
            "Live 4K Bucket Canvas (60 FPS Overlay)  |  Compare 1 vs N",
            "Chaos Kill Trigger  |  Live Chart.js Telemetry Dashboard",
        ],
        facecolor="#F8FAFC",
        edgecolor="#1E3A5F",
        header_fill="#1E3A5F",
        title_size=8.6,
        body_size=7.3,
    )

    _draw_box(
        ax,
        x=52,
        y=50.5,
        w=42,
        h=9.2,
        title="5. Monitoring Module — Bonus +5% (docker/)",
        lines=[
            "Prometheus (:9090) Scrape /metrics (2 s)  |  Grafana (:3000)",
            "cAdvisor (:8080) Container Telemetry  |  OpenMetrics Counter/Hist",
        ],
        facecolor="#FFFBEB",
        edgecolor="#B45309",
        header_fill="#B45309",
        title_size=8.6,
        body_size=7.3,
    )

    # Baris 2: 1. Master / Coordinator Node
    _draw_box(
        ax,
        x=12,
        y=35.0,
        w=74,
        h=10.6,
        title="1. Master / Coordinator Node  (src/cluster/master.py  &  MPI Rank 0)",
        lines=[
            "Dynamic Spiral Center-Outward Queue (1.024 tiles @ 128×128 px)  |  Static Block Baseline",
            "Task Leasing & Heartbeat Monitor (1,0 s interval, 3,0 s timeout)  |  Priority Re-queue",
            "4K RGB Canvas Assembler + Verifikasi Integritas SHA-256  |  Prometheus /metrics Exporter",
        ],
        facecolor="#EFF6FF",
        edgecolor="#1D4ED8",
        header_fill="#1D4ED8",
        title_size=9.0,
        body_size=7.4,
    )

    # Panah Dashboard <-> Master & Monitoring -> Master
    _draw_arrow(
        ax,
        (25.0, 50.2),
        (25.0, 45.9),
        color="#1E3A5F",
        bidirectional=True,
        label="WebSocket (/ws) + REST API",
        label_pos=(25.0, 48.05),
    )
    _draw_arrow(
        ax,
        (73.0, 50.2),
        (73.0, 45.9),
        color="#B45309",
        bidirectional=False,
        label="Scrape /metrics",
        label_pos=(73.0, 48.05),
    )

    # Baris 3: 3. Dual Communication Layer (container panel + 2 mode)
    comm_outer = FancyBboxPatch(
        (4, 21.5),
        90,
        9.4,
        boxstyle="round,pad=0.3,rounding_size=1.0",
        facecolor="#F8FAFC",
        edgecolor="#475569",
        linewidth=1.2,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(comm_outer)
    ax.text(
        49,
        29.85,
        "3. Dual Communication Layer (Arsitektur Hibrida)",
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color="#334155",
        family="DejaVu Sans",
        bbox=dict(boxstyle="square,pad=0.15", facecolor="#FFFFFF", edgecolor="none"),
        zorder=3,
    )

    _draw_box(
        ax,
        x=6,
        y=22.4,
        w=41,
        h=6.1,
        title="Mode 1: HPC Benchmark (mpi4py + MS-MPI/OpenMPI)",
        lines=[
            "comm.bcast Scene JSON  |  Zero-Copy P2P Send/Recv uint8 (< 0,1 ms/tile)",
        ],
        facecolor="#F0FDFA",
        edgecolor="#0F766E",
        title_color="#0F766E",
        title_size=8.0,
        body_size=7.1,
        linewidth=1.2,
    )

    _draw_box(
        ax,
        x=51,
        y=22.4,
        w=41,
        h=6.1,
        title="Mode 2: Live Fault-Tolerant Cluster (FastAPI REST + WS)",
        lines=[
            "POST /register, /heartbeat, /tasks/pull & /submit (PNG+B64), /crash",
        ],
        facecolor="#EFF6FF",
        edgecolor="#2563EB",
        title_color="#1D4ED8",
        title_size=8.0,
        body_size=7.1,
        linewidth=1.2,
    )

    _draw_arrow(ax, (28.5, 34.7), (28.5, 29.0), color="#0F766E", bidirectional=True)
    _draw_arrow(ax, (69.5, 34.7), (69.5, 29.0), color="#1D4ED8", bidirectional=True)

    # Baris 4: 2. Worker Nodes (P = 2..16)
    worker_specs = [
        (4, "2. Worker Node 1", ["Numba @njit(parallel=True)", "4×4 Matrix Ray Tracer / Fractal", "psutil Heartbeat + /crash"]),
        (34.5, "2. Worker Node 2", ["Numba @njit(parallel=True)", "2-px Halo Matrix Convolution", "Chaos Test Target (SIGKILL)"]),
        (68, "2. Worker Node N (2..16)", ["Numba @njit(parallel=True)", "Opsi A & B Compute Kernels", "Otomatis Ambil Alih Re-queue"]),
    ]
    for wx, wtitle, wlines in worker_specs:
        _draw_box(
            ax,
            x=wx,
            y=10.3,
            w=26,
            h=7.9,
            title=wtitle,
            lines=wlines,
            facecolor="#F0FDF4",
            edgecolor="#15803D",
            header_fill="#15803D",
            title_size=8.1,
            body_size=6.9,
        )
        # Panah Comm Layer <-> Worker
        _draw_arrow(ax, (wx + 13.0, 21.2), (wx + 13.0, 18.5), color="#334155", bidirectional=True)
        # Panah Worker -> Shared Storage
        _draw_arrow(
            ax,
            (wx + 13.0, 10.0),
            (wx + 13.0, 7.2),
            color="#475569",
            bidirectional=False,
            label="Write .npy" if wx == 4 else None,
            label_pos=(wx + 13.0, 8.6) if wx == 4 else None,
        )

    ax.text(64.2, 14.2, "...", ha="center", va="center", fontsize=14, fontweight="bold", color="#15803D")

    # Baris 5: 4. Shared / Distributed Storage
    _draw_box(
        ax,
        x=4,
        y=0.9,
        w=90,
        h=6.0,
        title="4. Shared / Distributed Storage  (src/common/storage.py  |  Docker Volume renderfarm_shared:/app/storage)",
        lines=[
            "Scene JSON (scenes/*.json)   |   Atomic Tile Checkpoints (storage/checkpoints/<job_id>/tile_*.npy)   |   4K PNG Outputs & SHA-256",
        ],
        facecolor="#F1F5F9",
        edgecolor="#334155",
        title_color="#0F172A",
        title_size=8.3,
        body_size=7.2,
        linewidth=1.4,
    )

    # Jalur samping kanan bersih: Master <-> Shared Storage (tidak memotong kotak lain)
    ax.plot([86.3, 97.2, 97.2], [40.0, 40.0, 3.9], color="#334155", linewidth=1.4, zorder=4)
    _draw_arrow(ax, (97.2, 3.9), (94.3, 3.9), color="#334155", bidirectional=True)
    ax.text(
        97.2,
        22.0,
        "Scene & 4K Assembly",
        rotation=90,
        ha="center",
        va="center",
        fontsize=7.1,
        fontweight="bold",
        color="#334155",
        family="DejaVu Sans",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.7),
        zorder=6,
    )

    plt.tight_layout(pad=0.35)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def generate_showcase_composite(out_path: Path) -> None:
    """Gabungkan 3 citra pratinjau 4K menjadi satu figur komposit 1x3 beresolusi 300 DPI."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    items = [
        (
            OUTPUTS_DIR / "showcase_raytrace_studio_4096x4096_preview.png",
            "(a) 3D Ray Tracing Studio (2 SPP)\n4,920 s | 3,41 Mpx/s | 100% SHA-256",
        ),
        (
            OUTPUTS_DIR / "showcase_mandelbulb_3d_4096x4096_preview.png",
            "(b) 3D Mandelbulb + Konvolusi Halo\n16,277 s | 1,03 Mpx/s | Zero-Seam",
        ),
        (
            OUTPUTS_DIR / "showcase_mandelbrot_cosmic_4096x4096_preview.png",
            "(c) Cosmic Mandelbrot + Konvolusi\n1,687 s | 9,94 Mpx/s | Zero-Seam",
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    for ax, (img_path, subtitle) in zip(axes, items):
        img = Image.open(img_path).convert("RGB")
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#CBD5E1")
            spine.set_linewidth(0.9)
        ax.set_xlabel(subtitle, fontsize=8.5, fontweight="bold", color="#0F172A", labelpad=6, family="DejaVu Sans")

    plt.tight_layout(pad=0.6, w_pad=1.0)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


# ==============================================================================
# BAGIAN 2: HELPER OOXML & OMML UNTUK FORMAT IEEE DUA-KOLOM
# ==============================================================================
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _set_cell_margins(cell, top: int = 55, bottom: int = 55, left: int = 85, right: int = 85) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        tcMar.append(el)
    tcPr.append(tcMar)


def _set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def _set_cell_borders(
    cell,
    top: tuple[str, int, str] | None = None,
    bottom: tuple[str, int, str] | None = None,
    left: tuple[str, int, str] | None = None,
    right: tuple[str, int, str] | None = None,
) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for side, spec in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        el = OxmlElement(f"w:{side}")
        if spec is None:
            el.set(qn("w:val"), "none")
        else:
            val, sz, color = spec
            el.set(qn("w:val"), val)
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)
        tcBorders.append(el)
    tcPr.append(tcBorders)


def _set_table_zero_borders(table) -> None:
    tblPr = table._tbl.tblPr
    tblBorders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
        '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(tblBorders)


def _set_section_columns(section, num_cols: int, space_twips: int = 360) -> None:
    sectPr = section._sectPr
    cols = sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sectPr.append(cols)
    cols.set(qn("w:num"), str(num_cols))
    if num_cols > 1:
        cols.set(qn("w:space"), str(space_twips))
        cols.set(qn("w:equalWidth"), "1")
    elif qn("w:space") in cols.attrib:
        del cols.attrib[qn("w:space")]


def _configure_a4_section(section, num_cols: int = 2) -> None:
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    section.top_margin = Mm(MARGIN_TOP_MM)
    section.bottom_margin = Mm(MARGIN_BOTTOM_MM)
    section.left_margin = Mm(MARGIN_LEFT_MM)
    section.right_margin = Mm(MARGIN_RIGHT_MM)
    section.header_distance = Mm(10.0)
    section.footer_distance = Mm(12.0)
    _set_section_columns(section, num_cols=num_cols)


def _switch_layout(doc: Document, num_cols: int):
    sec = doc.add_section(WD_SECTION.CONTINUOUS)
    _configure_a4_section(sec, num_cols=num_cols)
    sec.header.is_linked_to_previous = True
    sec.footer.is_linked_to_previous = True
    return sec


def _add_page_number_field(run) -> None:
    fldChar1 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>')
    instrText = parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> PAGE </w:instrText>')
    fldChar2 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>')
    fldChar3 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>')
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def _setup_headers_and_footers(section) -> None:
    section.different_first_page_header_footer = True
    # Running header untuk halaman 2+
    hdr = section.header
    hp = hdr.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hp.paragraph_format.space_after = Pt(2)
    hrun = hp.add_run(
        "Laporan Akhir UAS — Komputasi Paralel dan Terdistribusi, Prodi Informatika Universitas Siliwangi (2026/2027)"
    )
    hrun.font.name = "Times New Roman"
    hrun.font.size = Pt(8)
    hrun.font.italic = True
    hrun.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    # Footer nomor halaman halaman 1
    fp1 = section.first_page_footer.paragraphs[0]
    fp1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr1 = fp1.add_run()
    fr1.font.name = "Times New Roman"
    fr1.font.size = Pt(9)
    _add_page_number_field(fr1)

    # Footer nomor halaman halaman 2+
    fp = section.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr = fp.add_run()
    fr.font.name = "Times New Roman"
    fr.font.size = Pt(9)
    _add_page_number_field(fr)


# --- Builder XML OMML untuk Persamaan Native Word ---
def _m(tag: str) -> OxmlElement:
    return OxmlElement(f"m:{tag}")


def _mr(text: str, sty: str | None = None, sz_half_pt: int = 20) -> OxmlElement:
    r = _m("r")
    if sty is not None:
        mrPr = _m("rPr")
        ms = _m("sty")
        ms.set(qn("m:val"), sty)
        mrPr.append(ms)
        r.append(mrPr)
    wrPr = OxmlElement("w:rPr")
    rFonts = OxmlElement("w:rFonts")
    rFonts.set(qn("w:ascii"), "Cambria Math")
    rFonts.set(qn("w:hAnsi"), "Cambria Math")
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), str(sz_half_pt))
    wrPr.append(rFonts)
    wrPr.append(sz)
    r.append(wrPr)
    mt = _m("t")
    if text.startswith(" ") or text.endswith(" "):
        mt.set(qn("xml:space"), "preserve")
    mt.text = text
    r.append(mt)
    return r


def _m_wrap(nodes: Iterable[OxmlElement]) -> list[OxmlElement]:
    return list(nodes)


def _m_sub(base_nodes: list[OxmlElement], sub_nodes: list[OxmlElement]) -> OxmlElement:
    el = _m("sSub")
    e = _m("e")
    for n in base_nodes:
        e.append(n)
    s = _m("sub")
    for n in sub_nodes:
        s.append(n)
    el.append(e)
    el.append(s)
    return el


def _m_sup(base_nodes: list[OxmlElement], sup_nodes: list[OxmlElement]) -> OxmlElement:
    el = _m("sSup")
    e = _m("e")
    for n in base_nodes:
        e.append(n)
    sp = _m("sup")
    for n in sup_nodes:
        sp.append(n)
    el.append(e)
    el.append(sp)
    return el


def _m_frac(num_nodes: list[OxmlElement], den_nodes: list[OxmlElement]) -> OxmlElement:
    el = _m("f")
    fPr = _m("fPr")
    tp = _m("type")
    tp.set(qn("m:val"), "bar")
    fPr.append(tp)
    num = _m("num")
    for n in num_nodes:
        num.append(n)
    den = _m("den")
    for n in den_nodes:
        den.append(n)
    el.append(fPr)
    el.append(num)
    el.append(den)
    return el


def _m_delim(inner_nodes: list[OxmlElement], beg: str = "(", end: str = ")") -> OxmlElement:
    el = _m("d")
    dPr = _m("dPr")
    bc = _m("begChr")
    bc.set(qn("m:val"), beg)
    ec = _m("endChr")
    ec.set(qn("m:val"), end)
    dPr.append(bc)
    dPr.append(ec)
    e = _m("e")
    for n in inner_nodes:
        e.append(n)
    el.append(dPr)
    el.append(e)
    return el


def _m_vec(char_text: str, sz: int = 20) -> OxmlElement:
    el = _m("acc")
    accPr = _m("accPr")
    chr_el = _m("chr")
    chr_el.set(qn("m:val"), "\u20D7")
    accPr.append(chr_el)
    e = _m("e")
    e.append(_mr(char_text, sz_half_pt=sz))
    el.append(accPr)
    el.append(e)
    return el


def _m_matrix(rows: list[list[list[OxmlElement]]]) -> OxmlElement:
    mat = _m("m")
    mPr = _m("mPr")
    plc = _m("plcHide")
    plc.set(qn("m:val"), "1")
    mPr.append(plc)
    mat.append(mPr)
    for row in rows:
        mr = _m("mr")
        for cell_nodes in row:
            e = _m("e")
            for n in cell_nodes:
                e.append(n)
            mr.append(e)
        mat.append(mr)
    return _m_delim([mat], beg="[", end="]")


def _make_omath(children: list[OxmlElement]) -> OxmlElement:
    omath = _m("oMath")
    for c in children:
        omath.append(c)
    return omath


def _add_equation_block(
    doc: Document,
    omath_lines: list[list[OxmlElement]],
    eq_num: str,
    col_width_in: float = COL_WIDTH_IN,
) -> None:
    """Tambahkan persamaan OMML terpusat dengan nomor rata kanan (1)..(6)."""
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_zero_borders(tbl)

    num_w = 0.44
    eq_w = col_width_in - num_w
    c_eq, c_num = tbl.rows[0].cells
    c_eq.width = Inches(eq_w)
    c_num.width = Inches(num_w)
    c_eq.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    c_num.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    _set_cell_margins(c_eq, top=40, bottom=40, left=20, right=20)
    _set_cell_margins(c_num, top=40, bottom=40, left=10, right=10)

    # Cegah pemotongan baris
    trPr = tbl.rows[0]._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))

    for idx, line_nodes in enumerate(omath_lines):
        p = c_eq.paragraphs[0] if idx == 0 else c_eq.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        p._p.append(_make_omath(line_nodes))

    p_num = c_num.paragraphs[0]
    p_num.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_num.paragraph_format.space_before = Pt(0)
    p_num.paragraph_format.space_after = Pt(0)
    rn = p_num.add_run(eq_num)
    rn.font.name = "Times New Roman"
    rn.font.size = Pt(9.5)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)


# --- Helper Format Teks Kaya & Gaya IEEE ---
def _add_formatted_runs(p, segments: list[tuple[str, str]], base_size: float = 10.0) -> None:
    """Tambahkan run teks dengan tag gaya: 'n', 'b', 'i', 'bi', 'code'."""
    for text, kind in segments:
        r = p.add_run(text)
        if kind == "code":
            r.font.name = "Consolas"
            r.font.size = Pt(max(7.5, base_size - 1.2))
            r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
        else:
            r.font.name = "Times New Roman"
            r.font.size = Pt(base_size)
            if "b" in kind:
                r.font.bold = True
            if "i" in kind:
                r.font.italic = True


def add_body_p(
    doc: Document,
    segments: list[tuple[str, str]] | str,
    indent: bool = True,
    space_after: float = 4.5,
) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.06
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    if indent:
        p.paragraph_format.first_line_indent = Inches(0.18)
    if isinstance(segments, str):
        _add_formatted_runs(p, [(segments, "n")], base_size=10.0)
    else:
        _add_formatted_runs(p, segments, base_size=10.0)


def add_bullet_p(doc: Document, prefix: str, segments: list[tuple[str, str]], space_after: float = 3.0) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.05
    p.paragraph_format.left_indent = Inches(0.22)
    p.paragraph_format.first_line_indent = Inches(-0.14)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    _add_formatted_runs(p, [(prefix, "b")] + segments, base_size=9.5)


def add_h1(doc: Document, title: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    r.font.name = "Times New Roman"
    r.font.size = Pt(10.5)
    r.font.bold = True
    r.font.small_caps = True
    r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)


def add_h2(doc: Document, title: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(7)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    r.font.name = "Times New Roman"
    r.font.size = Pt(10.0)
    r.font.italic = True
    r.font.bold = True
    r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)


def add_ieee_figure(
    doc: Document,
    img_path: Path,
    width_in: float,
    caption_label: str,
    caption_text: str,
) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(5)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(1)
    p_cap.paragraph_format.space_after = Pt(6)
    r1 = p_cap.add_run(caption_label + " ")
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(8.5)
    r1.font.bold = True
    r2 = p_cap.add_run(caption_text)
    r2.font.name = "Times New Roman"
    r2.font.size = Pt(8.5)


def add_ieee_table(
    doc: Document,
    table_label: str,
    table_title: str,
    headers: list[str],
    rows: list[list[str]],
    col_widths_in: list[float],
    alignments: list[WD_ALIGN_PARAGRAPH],
    highlight_rows: set[int] | None = None,
) -> None:
    p_lbl = doc.add_paragraph()
    p_lbl.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_lbl.paragraph_format.space_before = Pt(6)
    p_lbl.paragraph_format.space_after = Pt(1)
    p_lbl.paragraph_format.keep_with_next = True
    rl = p_lbl.add_run(table_label)
    rl.font.name = "Times New Roman"
    rl.font.size = Pt(8.5)
    rl.font.bold = True
    rl.font.small_caps = True

    p_ttl = doc.add_paragraph()
    p_ttl.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_ttl.paragraph_format.space_before = Pt(0)
    p_ttl.paragraph_format.space_after = Pt(3)
    p_ttl.paragraph_format.keep_with_next = True
    rt = p_ttl.add_run(table_title)
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(8.5)
    rt.font.italic = True

    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_zero_borders(tbl)

    # Baris header
    hdr_row = tbl.rows[0]
    trPr_h = hdr_row._tr.get_or_add_trPr()
    trPr_h.append(OxmlElement("w:tblHeader"))
    trPr_h.append(OxmlElement("w:cantSplit"))

    for c_idx, h_text in enumerate(headers):
        cell = hdr_row.cells[c_idx]
        cell.width = Inches(col_widths_in[c_idx])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_margins(cell, top=55, bottom=55, left=70, right=70)
        _set_cell_shading(cell, "EEF2F7")
        _set_cell_borders(
            cell,
            top=("single", 12, "0F172A"),
            bottom=("single", 8, "334155"),
        )
        p = cell.paragraphs[0]
        p.alignment = alignments[c_idx]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h_text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(8.5)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    # Baris data
    n_rows = len(rows)
    for r_idx, row_vals in enumerate(rows):
        row = tbl.rows[r_idx + 1]
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        is_last = r_idx == n_rows - 1
        is_hl = highlight_rows is not None and r_idx in highlight_rows

        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            cell.width = Inches(col_widths_in[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_margins(cell, top=42, bottom=42, left=70, right=70)
            if is_hl:
                _set_cell_shading(cell, "F8FAFC")
            _set_cell_borders(
                cell,
                bottom=("single", 12, "0F172A") if is_last else ("single", 4, "E2E8F0"),
            )
            p = cell.paragraphs[0]
            p.alignment = alignments[c_idx]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(val)
            r.font.name = "Times New Roman"
            r.font.size = Pt(8.3)
            if is_hl:
                r.font.bold = True

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(5)


# ==============================================================================
# BAGIAN 3: PENYUSUNAN LAPORAN LENGKAP IEEE FORMAT (.DOCX)
# ==============================================================================
def build_ieee_docx(output_path: Path) -> None:
    with BENCHMARK_JSON.open("r", encoding="utf-8") as fh:
        bm = json.load(fh)

    doc = Document()

    # Konfigurasi halaman & style dasar
    sec0 = doc.sections[0]
    _configure_a4_section(sec0, num_cols=1)
    _setup_headers_and_footers(sec0)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(10)

    # ------------------------------------------------------------------
    # JUDUL & BLOK PENULIS (Section 0 — 1 Kolom Penuh)
    # ------------------------------------------------------------------
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(8)
    r_title = p_title.add_run(
        "Perancangan dan Evaluasi Performansi Distributed 3D Ray Tracing & Fractal Render Farm "
        "Berbasis Hybrid MPI-Numba dan Orkestrasi Fault-Tolerant pada Matriks 4096×4096"
    )
    r_title.font.name = "Times New Roman"
    r_title.font.size = Pt(18)
    r_title.font.bold = True
    r_title.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    # Blok penulis 3 kolom borderless
    n_auth = len(AUTHORS)
    auth_tbl = doc.add_table(rows=1, cols=n_auth)
    auth_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    auth_tbl.autofit = False
    _set_table_zero_borders(auth_tbl)
    col_w = BODY_WIDTH_IN / n_auth

    for idx, auth in enumerate(AUTHORS):
        c = auth_tbl.rows[0].cells[idx]
        c.width = Inches(col_w)
        _set_cell_margins(c, top=20, bottom=20, left=40, right=40)
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.05

        rn = p.add_run(auth["name"] + "\n")
        rn.font.name = "Times New Roman"
        rn.font.size = Pt(10.5)
        rn.font.bold = True

        rnim = p.add_run(f"NIM: {auth['nim']}\n")
        rnim.font.name = "Times New Roman"
        rnim.font.size = Pt(9.0)

        raff = p.add_run(auth["affiliation"] + "\n")
        raff.font.name = "Times New Roman"
        raff.font.size = Pt(8.5)
        raff.font.italic = True

        rem = p.add_run(auth["email"])
        rem.font.name = "Consolas"
        rem.font.size = Pt(8.0)

    p_meta = doc.add_paragraph()
    p_meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_meta.paragraph_format.space_before = Pt(5)
    p_meta.paragraph_format.space_after = Pt(6)
    rm = p_meta.add_run(COURSE_META)
    rm.font.name = "Times New Roman"
    rm.font.size = Pt(8.8)
    rm.font.italic = True
    rm.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

    # Garis pemisah horizontal tipis di bawah header judul
    p_rule = doc.add_paragraph()
    p_rule.paragraph_format.space_before = Pt(0)
    p_rule.paragraph_format.space_after = Pt(6)
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="8" w:space="1" w:color="334155"/></w:pBdr>'
    )
    p_rule._p.get_or_add_pPr().append(pBdr)

    # ------------------------------------------------------------------
    # MULAI BADAN ARTIKEL 2 KOLOM (Section 1)
    # ------------------------------------------------------------------
    _switch_layout(doc, num_cols=2)

    # ABSTRAK & KATA KUNCI (9 pt IEEE)
    p_abs = doc.add_paragraph()
    p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_abs.paragraph_format.line_spacing = 1.05
    p_abs.paragraph_format.space_before = Pt(2)
    p_abs.paragraph_format.space_after = Pt(4)
    _add_formatted_runs(
        p_abs,
        [
            ("Abstrak—", "bi"),
            (
                "Perhitungan matriks berdimensi besar seperti 4096×4096 (16.777.216 elemen) merupakan beban "
                "komputasi intensif yang mendasari bidang High-Performance Computing (HPC) maupun grafika komputer "
                "ilmiah. Tugas besar ini mentransformasi komputasi matriks 4096×4096 pada Tema 3 menjadi sistem ",
                "b",
            ),
            ("Distributed 3D Ray Tracing & Fractal Render Farm", "bi"),
            (
                " yang mengeksekusi transformasi matriks kamera 4×4, aljabar vektor 3D, pantulan/refraksi Fresnel, "
                "serta iterasi fraktal 3D Mandelbulb dan konvolusi matriks (3×3 Sharpen dan 5×5 Bloom) secara paralel "
                "terdistribusi. Sistem dibangun dengan arsitektur Hybrid Dual Communication Layer: Mode 1 memanfaatkan "
                "MPI (mpi4py) + Numba LLVM (@njit) untuk pengukuran performa HPC murni berlatensi rendah, sementara "
                "Mode 2 memanfaatkan FastAPI REST + WebSocket + Docker Compose + Prometheus/Grafana guna menghadirkan "
                "visualisasi live bucket rendering dan ketahanan terhadap kegagalan node (fault tolerance). Pengujian "
                "pada prosesor Intel Core i7-13620H (10 core fisik / 16 thread logis) membuktikan speedup empiris hingga "
                "6,65× pada 8 worker (efisiensi 83,1%) dan 7,36× pada 16 worker (waktu turun dari 16,147 detik menjadi "
                "2,194 detik, throughput 466,6 tiles/detik). Penjadwalan Dynamic Master-Worker menekan ketidakseimbangan "
                "beban sebesar 56× dibandingkan partisi statis (dari 17,48% menjadi 0,31%). Pada uji fault tolerance "
                "melalui pemutusan paksa 1 dari 4 worker pada progres 40,62%, Master mendeteksi kegagalan dalam 2,694 "
                "detik, melakukan priority re-queue dalam 1 ms, dan merampungkan citra 4096×4096 dengan integritas "
                "piksel 100,0% yang identik bit-for-bit menggunakan hash kriptografi SHA-256.",
                "b",
            ),
        ],
        base_size=9.0,
    )

    p_kw = doc.add_paragraph()
    p_kw.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_kw.paragraph_format.line_spacing = 1.05
    p_kw.paragraph_format.space_before = Pt(0)
    p_kw.paragraph_format.space_after = Pt(6)
    _add_formatted_runs(
        p_kw,
        [
            ("Kata Kunci—", "bi"),
            (
                "High-Performance Computing, Distributed Ray Tracing, Mandelbulb Fractal, Matrix Convolution, "
                "MPI (mpi4py), Numba, Dynamic Scheduling, Fault Tolerance, Strong/Weak Scaling.",
                "i",
            ),
        ],
        base_size=9.0,
    )

    # ------------------------------------------------------------------
    # I. PENDAHULUAN
    # ------------------------------------------------------------------
    add_h1(doc, "I. PENDAHULUAN")

    add_h2(doc, "A. Latar Belakang")
    add_body_p(
        doc,
        [
            (
                "Perkembangan aplikasi komputasi ilmiah modern—mulai dari simulasi fisika, pengolahan citra satelit, "
                "hingga sintesis citra 3D fotorealistis (",
                "n",
            ),
            ("ray tracing", "i"),
            (
                ") dan visualisasi fraktal beresolusi ultra-tinggi (4K)—menuntut pengolahan jutaan operasi matriks dan "
                "vektor secara simultan [6], [7]. Pada skala matriks ",
                "n",
            ),
            ("4096×4096", "code"),
            (
                " yang memuat 16.777.216 elemen piksel, eksekusi sekuensial pada satu inti prosesor menimbulkan "
                "waktu tunggu yang tinggi dan tidak efisien.",
                "n",
            ),
        ],
    )
    add_body_p(
        doc,
        [
            ("Secara teoretis, ", "n"),
            ("pixel-level rendering", "i"),
            (" tergolong permasalahan ", "n"),
            ("embarrassingly parallel", "i"),
            (
                " karena setiap piksel dapat dievaluasi secara independen [3]. Namun dalam praktiknya, beban "
                "komputasi antar wilayah citra sangat tidak seragam (",
                "n",
            ),
            ("non-uniform workload", "i"),
            (
                "). Wilayah latar belakang langit hanya mengeksekusi satu sinar primer, sedangkan area yang memuat "
                "bola kaca refraktif, logam reflektif berlapis, bayangan ganda, atau batas fraktal rapat memicu "
                "percabangan sinar dan iterasi berlipat ganda. Jika pembagian kerja memakai partisi baris statis, "
                "sebagian pekerja selesai lebih awal dan menganggur, sehingga efisiensi paralel merosot.",
                "n",
            ),
        ],
    )
    add_body_p(
        doc,
        [
            (
                "Di sisi lain, implementasi standar Message Passing Interface (MPI/OpenMPI) bersifat ",
                "n",
            ),
            ("fail-stop", "i"),
            (
                ": matinya satu proses pekerja akan menghentikan seluruh komunikator global [4]. Oleh sebab itu, "
                "diperlukan rancangan arsitektur hibrida yang memadukan efisiensi komunikasi biner MPI untuk evaluasi "
                "skalabilitas HPC murni [1], [2] dengan orkestrasi Master-Worker modern berbasis FastAPI [8], Docker "
                "[10], serta pemantauan metrik Prometheus/Grafana [9] yang mendukung ",
                "n",
            ),
            ("heartbeat monitoring", "i"),
            (", ", "n"),
            ("task leasing", "i"),
            (", dan ", "n"),
            ("automatic re-queuing", "i"),
            (".", "n"),
        ],
    )

    add_h2(doc, "B. Rumusan Masalah")
    add_bullet_p(
        doc,
        "1) ",
        [
            ("Bagaimana mentransformasikan komputasi matriks ", "n"),
            ("4096×4096", "code"),
            (
                " menjadi sistem Distributed 3D Ray Tracing & Fractal Render Farm yang mengeksekusi matriks "
                "transformasi kamera 4×4 serta konvolusi matriks 2D secara paralel?",
                "n",
            ),
        ],
    )
    add_bullet_p(
        doc,
        "2) ",
        [
            ("Bagaimana merancang penjadwalan dinamis (", "n"),
            ("Dynamic Master-Worker Scheduling", "i"),
            (") dan memilih ukuran ", "n"),
            ("tile", "i"),
            (" optimal guna meredam ", "n"),
            ("non-uniform workload", "i"),
            (" sekaligus meminimalkan ", "n"),
            ("communication bottleneck", "i"),
            ("?", "n"),
        ],
    )
    add_bullet_p(
        doc,
        "3) ",
        [
            ("Bagaimana mekanisme ", "n"),
            ("fault tolerance", "i"),
            (" (", "n"),
            ("task leasing", "i"),
            (", ", "n"),
            ("heartbeat timeout", "i"),
            (", ", "n"),
            ("priority re-queuing", "i"),
            (
                ", dan checkpoint bersama) menjamin integritas piksel 100% saat satu pekerja dimatikan paksa di "
                "tengah eksekusi?",
                "n",
            ),
        ],
    )
    add_bullet_p(
        doc,
        "4) ",
        [
            ("Bagaimana karakteristik ", "n"),
            ("speedup", "i"),
            (", efisiensi, ", "n"),
            ("throughput", "i"),
            (", latensi komunikasi, serta ", "n"),
            ("strong/weak scaling", "i"),
            (" sistem pada 2, 4, 8, hingga 16 node terhadap prediksi teoretis Hukum Amdahl dan Gustafson?", "n"),
        ],
    )

    add_h2(doc, "C. Tujuan")
    add_bullet_p(
        doc,
        "1) ",
        [
            (
                "Membangun sistem render farm terdistribusi dengan 5 komponen arsitektur wajib: Master/Coordinator, "
                "Worker Nodes, Dual Communication Layer, Shared Storage, dan Monitoring Module.",
                "n",
            )
        ],
    )
    add_bullet_p(
        doc,
        "2) ",
        [
            ("Mengimplementasikan dua mesin komputasi terakselerasi Numba LLVM (", "n"),
            ("@njit", "code"),
            (") [5]: 3D Ray Tracing berbasis matriks 4×4 dan 3D Mandelbulb/Mandelbrot + konvolusi matriks bebas sambungan.", "n"),
        ],
    )
    add_bullet_p(
        doc,
        "3) ",
        [
            (
                "Mengevaluasi 6 parameter performa wajib UAS (Speedup, Efficiency, Throughput, Latency, Fault Tolerance, "
                "Scalability 2–16 node), analisis granularitas tile (32, 128, 512), serta komparasi protokol MPI vs REST.",
                "n",
            )
        ],
    )
    add_bullet_p(
        doc,
        "4) ",
        [
            (
                "Menyediakan antarmuka web visualisasi progresif (Live Bucket Canvas, tombol Kill Node, komparasi 1 vs N "
                "Node) serta paket Docker Compose dengan Prometheus, Grafana, dan cAdvisor.",
                "n",
            )
        ],
    )

    # ------------------------------------------------------------------
    # II. KAJIAN TEORI
    # ------------------------------------------------------------------
    add_h1(doc, "II. KAJIAN TEORI")

    add_h2(doc, "A. Hukum Amdahl dan Hukum Gustafson")
    add_body_p(
        doc,
        [
            ("Evaluasi performa paralel mengukur percepatan (", "n"),
            ("Speedup Ratio", "i"),
            (") ", "n"),
            ("S(P)", "i"),
            (" dan efisiensi paralel ", "n"),
            ("E(P)", "i"),
            (" pada ", "n"),
            ("P", "i"),
            (" unit pemroses sebagai perbandingan waktu sekuensial terhadap waktu paralel [7]:", "n"),
        ],
    )
    _add_equation_block(
        doc,
        [
            [
                _mr("S"),
                _m_delim([_mr("P")]),
                _mr(" = "),
                _m_frac([_m_sub([_mr("T")], [_mr("seq", sty="p")])], [_m_sub([_mr("T")], [_mr("par", sty="p")]), _m_delim([_mr("P")])]),
                _mr(" ,   "),
                _mr("E"),
                _m_delim([_mr("P")]),
                _mr(" = "),
                _m_frac([_mr("S"), _m_delim([_mr("P")])], [_mr("P")]),
                _mr(" × 100%", sty="p"),
            ]
        ],
        "(1)",
    )

    add_body_p(
        doc,
        [
            ("Menurut Hukum Amdahl (", "n"),
            ("strong scaling", "i"),
            (" — ukuran matriks tetap ", "n"),
            ("4096×4096", "code"),
            (" ketika ", "n"),
            ("P", "i"),
            (" bertambah), batas atas percepatan dikendalikan oleh fraksi serial efektif ", "n"),
            ("f", "i"),
            (" (inisialisasi, manajemen antrean Master, perakitan citra, serta kontensi sumber daya) [1]:", "n"),
        ],
    )
    _add_equation_block(
        doc,
        [
            [
                _m_sub([_mr("S")], [_mr("Amdahl", sty="p")]),
                _m_delim([_mr("P")]),
                _mr(" = "),
                _m_frac(
                    [_mr("1", sty="p")],
                    [_mr("f + "), _m_frac([_mr("1", sty="p"), _mr(" − "), _mr("f")], [_mr("P")])],
                ),
            ]
        ],
        "(2)",
    )

    add_body_p(
        doc,
        [
            ("Sebaliknya, Hukum Gustafson (", "n"),
            ("weak scaling", "i"),
            (" — beban piksel per worker konstan ", "n"),
            ("1024×1024", "code"),
            (" sehingga resolusi total bertambah linear terhadap ", "n"),
            ("P", "i"),
            (") menyatakan percepatan terskala ", "n"),
            ("S", "i"),
            (" terus meningkat selama waktu eksekusi relatif stabil dengan fraksi serial ", "n"),
            ("α", "i"),
            (" [2]:", "n"),
        ],
    )
    _add_equation_block(
        doc,
        [
            [
                _m_sub([_mr("S")], [_mr("Gustafson", sty="p")]),
                _m_delim([_mr("P")]),
                _mr(" = "),
                _mr("P − α"),
                _m_delim([_mr("P − 1")]),
            ]
        ],
        "(3)",
    )

    add_h2(doc, "B. Operasi Matriks 4×4 pada Ray Tracing dan Konvolusi Fraktal")
    add_body_p(
        doc,
        [
            ("Pada 3D Ray Tracing [3], [6], tiap piksel ", "n"),
            ("(x, y)", "i"),
            (" dipetakan ke ", "n"),
            ("Normalized Device Coordinates", "i"),
            (" ", "n"),
            ("(u, v) ∈ [−1, 1]²", "n"),
            (". Arah sinar primer di ruang dunia dibentuk dari perkalian matriks homogen 4×4 ", "n"),
            ("Camera-to-World", "i"),
            (" dan ", "n"),
            ("Inverse Perspective Projection", "i"),
            (":", "n"),
        ],
    )
    _add_equation_block(
        doc,
        [
            [
                _m_sub([_mr("M", sty="b")], [_mr("ray", sty="p")]),
                _mr(" = "),
                _m_sub([_mr("M", sty="b")], [_mr("c2w", sty="p")]),
                _mr(" · "),
                _m_sub([_mr("M", sty="b")], [_mr("proj", sty="p")]),
                _m_sup([_mr("")], [_mr("−1")]),
            ],
            [
                _m_sub([_m_vec("d")], [_mr("world", sty="p")]),
                _mr(" = normalize", sty="p"),
                _m_delim(
                    [
                        _m_sub([_mr("M", sty="b")], [_mr("ray", sty="p")]),
                        _mr(" · "),
                        _m_delim([_mr("u, v, 1, 0")], beg="[", end="]"),
                        _m_sup([_mr("")], [_mr("T")]),
                    ]
                ),
            ],
        ],
        "(4)",
    )

    add_body_p(
        doc,
        [
            (
                "Interseksi sinar terhadap bola dan lantai memadukan produk titik vektor, sinar bayangan, refleksi "
                "spekular, serta pembiasan dielektrik Hukum Snell dengan aproksimasi Fresnel Schlick [6]:",
                "n",
            )
        ],
    )
    _add_equation_block(
        doc,
        [
            [
                _mr("R"),
                _m_delim([_mr("θ")]),
                _mr(" = "),
                _m_sub([_mr("R")], [_mr("0", sty="p")]),
                _mr(" + "),
                _m_delim([_mr("1", sty="p"), _mr(" − "), _m_sub([_mr("R")], [_mr("0", sty="p")])]),
                _m_sup([_m_delim([_mr("1", sty="p"), _mr(" − cos θ")])], [_mr("5", sty="p")]),
            ],
            [
                _m_sub([_mr("R")], [_mr("0", sty="p")]),
                _mr(" = "),
                _m_sup(
                    [
                        _m_delim(
                            [
                                _m_frac(
                                    [_mr("1", sty="p"), _mr(" − "), _m_sub([_mr("n")], [_mr("ior", sty="p")])],
                                    [_mr("1", sty="p"), _mr(" + "), _m_sub([_mr("n")], [_mr("ior", sty="p")])],
                                )
                            ]
                        )
                    ],
                    [_mr("2", sty="p")],
                ),
            ],
        ],
        "(5)",
    )

    add_body_p(
        doc,
        [
            (
                "Sementara itu, pada mesin fraktal 3D Mandelbulb pangkat-8 dan Deep Mandelbrot, citra HDR diproses "
                "dengan dua konvolusi matriks stensil: ",
                "n",
            ),
            ("3×3 Sharpen", "code"),
            (" untuk penajaman filamen serta ", "n"),
            ("5×5 Binomial Gaussian Bloom", "code"),
            (" untuk efek pendaran kosmik:", "n"),
        ],
    )
    _add_equation_block(
        doc,
        [
            [
                _m_sub([_mr("K", sty="b", sz_half_pt=18)], [_mr("sharpen", sty="p", sz_half_pt=16)]),
                _mr(" = ", sz_half_pt=18),
                _m_matrix(
                    [
                        [[_mr("0", sty="p", sz_half_pt=16)], [_mr("−s", sz_half_pt=16)], [_mr("0", sty="p", sz_half_pt=16)]],
                        [[_mr("−s", sz_half_pt=16)], [_mr("1+4s", sz_half_pt=16)], [_mr("−s", sz_half_pt=16)]],
                        [[_mr("0", sty="p", sz_half_pt=16)], [_mr("−s", sz_half_pt=16)], [_mr("0", sty="p", sz_half_pt=16)]],
                    ]
                ),
            ],
            [
                _m_sub([_mr("K", sty="b", sz_half_pt=18)], [_mr("bloom", sty="p", sz_half_pt=16)]),
                _mr(" = ", sz_half_pt=18),
                _m_frac([_mr("1", sty="p", sz_half_pt=16)], [_mr("256", sty="p", sz_half_pt=16)]),
                _m_matrix(
                    [
                        [[_mr("1", sty="p", sz_half_pt=15)], [_mr("4", sty="p", sz_half_pt=15)], [_mr("6", sty="p", sz_half_pt=15)], [_mr("4", sty="p", sz_half_pt=15)], [_mr("1", sty="p", sz_half_pt=15)]],
                        [[_mr("4", sty="p", sz_half_pt=15)], [_mr("16", sty="p", sz_half_pt=15)], [_mr("24", sty="p", sz_half_pt=15)], [_mr("16", sty="p", sz_half_pt=15)], [_mr("4", sty="p", sz_half_pt=15)]],
                        [[_mr("6", sty="p", sz_half_pt=15)], [_mr("24", sty="p", sz_half_pt=15)], [_mr("36", sty="p", sz_half_pt=15)], [_mr("24", sty="p", sz_half_pt=15)], [_mr("6", sty="p", sz_half_pt=15)]],
                        [[_mr("4", sty="p", sz_half_pt=15)], [_mr("16", sty="p", sz_half_pt=15)], [_mr("24", sty="p", sz_half_pt=15)], [_mr("16", sty="p", sz_half_pt=15)], [_mr("4", sty="p", sz_half_pt=15)]],
                        [[_mr("1", sty="p", sz_half_pt=15)], [_mr("4", sty="p", sz_half_pt=15)], [_mr("6", sty="p", sz_half_pt=15)], [_mr("4", sty="p", sz_half_pt=15)], [_mr("1", sty="p", sz_half_pt=15)]],
                    ]
                ),
            ],
        ],
        "(6)",
    )

    add_h2(doc, "C. Dynamic Master-Worker Scheduling & Protokol Fault Recovery")
    add_body_p(
        doc,
        [
            ("Untuk meratakan beban komputasi yang tidak seragam, matriks ", "n"),
            ("4096×4096", "code"),
            (" dibagi menjadi ", "n"),
            ("N", "i"),
            (" blok independen (", "n"),
            ("tiles", "i"),
            (
                "). Pola Dynamic Work Queue hanya menyerahkan tugas baru ketika worker menyelesaikan tugas sebelumnya "
                "sehingga efek ",
                "n",
            ),
            ("straggler", "i"),
            (" terminimalkan [7]. Pengurutan ", "n"),
            ("spiral center-outward", "i"),
            (" menempatkan area objek berat di awal antrean (heuristik ", "n"),
            ("Longest Processing Time First", "i"),
            (
                "). Guna menghadapi kegagalan mendadak, Master menerapkan Task Leasing dan pemantauan Heartbeat berkala: "
                "apabila worker melampaui ambang batas timeout, seluruh tile berstatus ",
                "n",
            ),
            ("IN_PROGRESS", "code"),
            (" miliknya dikembalikan ke kepala antrean (", "n"),
            ("priority re-queue", "i"),
            (") untuk dieksekusi pekerja lain.", "n"),
        ],
    )

    # ------------------------------------------------------------------
    # III. METODOLOGI & ARSITEKTUR SISTEM
    # ------------------------------------------------------------------
    add_h1(doc, "III. METODOLOGI & ARSITEKTUR SISTEM")

    add_h2(doc, "A. Arsitektur Hibrida 5 Komponen Wajib")
    add_body_p(
        doc,
        [
            (
                "Sistem dirancang secara modular untuk memenuhi lima komponen arsitektur minimal pada ketentuan "
                "proyek UAS. Pemetaan lengkap setiap komponen ke implementasi kode proyek ditunjukkan pada Tabel I, "
                "sedangkan alur koneksi antar komponen divisualisasikan pada Gambar 1.",
                "n",
            )
        ],
    )

    # Full-width block untuk Gambar 1 & Tabel I
    _switch_layout(doc, num_cols=1)

    add_ieee_figure(
        doc,
        FIGURES_DIR / "architecture_diagram.png",
        width_in=6.85,
        caption_label="Gambar 1.",
        caption_text=(
            "Diagram arsitektur hibrida 5 komponen wajib: Master/Coordinator, Worker Nodes (Numba), "
            "Dual Communication Layer (Mode 1 MPI & Mode 2 FastAPI REST/WebSocket), Shared Storage, dan Monitoring Stack."
        ),
    )

    add_ieee_table(
        doc,
        "TABEL I",
        "Pemetaan Lima Komponen Wajib Arsitektur UAS ke Implementasi Kode Proyek",
        headers=["No", "Komponen Wajib UAS", "Implementasi Teknis di Proyek", "Lokasi Modul Kode"],
        rows=[
            [
                "1",
                "Master / Coordinator Node",
                "Dynamic Spiral Tile Queue (1.024 tiles), Task Leasing, Heartbeat Monitor (0,5 s check), Priority Re-queue, 4K Assembler + SHA-256",
                "src/cluster/master.py & Rank 0 src/mpi_engine/mpi_render.py",
            ],
            [
                "2",
                "Worker Node",
                "Multi-core Numba @njit(parallel=True) untuk 3D Ray Tracing & Mandelbulb/Mandelbrot Halo Convolution, psutil telemetry, POST /crash",
                "src/cluster/worker.py, src/kernel/*.py, Ranks 1..P",
            ],
            [
                "3",
                "Communication Layer",
                "Dual Layer: Mode 1 MPI biner (bcast + zero-copy Send/Recv) & Mode 2 FastAPI REST + WebSocket push real-time",
                "src/mpi_engine/mpi_render.py, src/cluster/master.py",
            ],
            [
                "4",
                "Shared / Distributed Storage",
                "Scene JSON, atomic .npy tile checkpoints (tmp+replace), assembler citra 4K PNG, Docker volume renderfarm_shared:/app/storage",
                "src/common/storage.py, scenes/, storage/, docker-compose.yml",
            ],
            [
                "5",
                "Monitoring Module (+5%)",
                "Exporter Prometheus /metrics (Gauge/Counter/Histogram), Grafana provisioning & dashboard, cAdvisor, serta Chart.js di Web UI",
                "docker/prometheus.yml, docker/grafana/, src/web/",
            ],
        ],
        col_widths_in=[0.35, 1.55, 3.22, 1.88],
        alignments=[
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
        ],
    )

    _switch_layout(doc, num_cols=2)

    add_h2(doc, "B. Alur Kerja Dual Communication Layer")
    add_body_p(
        doc,
        [
            ("Pemisahan dua mode komunikasi didasari analisis sifat protokol. Pada ", "n"),
            ("Mode 1 (HPC Benchmark)", "b"),
            (", Rank 0 melakukan ", "n"),
            ("comm.bcast", "code"),
            (
                " konfigurasi scene, membangkitkan daftar tile spiral, lalu menyebar indeks tugas satu per satu ke Rank "
                "1..P menggunakan komunikasi ",
                "n",
            ),
            ("point-to-point", "i"),
            (" (", "n"),
            ("TAG_TASK", "code"),
            ("). Tiap pekerja mengirim balik buffer kontigu ", "n"),
            ("uint8", "code"),
            (" lewat ", "n"),
            ("comm.Send([buf, MPI.UNSIGNED_CHAR])", "code"),
            (" sehingga nyaris bebas overhead serialisasi [4].", "n"),
        ],
    )
    add_body_p(
        doc,
        [
            ("Pada ", "n"),
            ("Mode 2 (Fault-Tolerant Live Cluster)", "b"),
            (", worker mendaftar via ", "n"),
            ("POST /api/workers/register", "code"),
            (", mengirim heartbeat tiap 1,0 detik ke ", "n"),
            ("/api/workers/heartbeat", "code"),
            (", menarik tugas lewat ", "n"),
            ("/api/tasks/pull", "code"),
            (", menulis checkpoint atomik ", "n"),
            (".npy", "code"),
            (" ke shared storage, lalu mengunggah tile PNG+Base64 ke ", "n"),
            ("/api/tasks/submit", "code"),
            (
                ". Master meneruskan bingkai tile dan telemetri melalui WebSocket ke dashboard browser serta mengekspos "
                "metrik OpenMetrics pada endpoint ",
                "n",
            ),
            ("/metrics", "code"),
            (".", "n"),
        ],
    )

    add_h2(doc, "C. Protokol Eksperimen & Spesifikasi Perangkat Uji")
    add_body_p(
        doc,
        [
            ("Seluruh eksperimen diotomasi melalui ", "n"),
            ("benchmarks/run_benchmarks.py", "code"),
            (
                " dan grafiknya dibangkitkan pada resolusi cetak 300 DPI oleh ",
                "n",
            ),
            ("benchmarks/generate_charts.py", "code"),
            (". Sebelum pewaktuan barrier (", "n"),
            ("MPI.Wtime()", "code"),
            ("), setiap rank melakukan JIT warm-up pada tile 8×8 agar waktu kompilasi LLVM awal tidak mencemari data uji. Pada pengujian skalabilitas 1 hingga 16 node, variabel lingkungan ", "n"),
            ("NUMBA_NUM_THREADS=1", "code"),
            (" dikunci guna mencegah ", "n"),
            ("thread oversubscription", "i"),
            (". Spesifikasi perangkat uji tercantum pada Tabel II.", "n"),
        ],
    )

    _switch_layout(doc, num_cols=1)

    add_ieee_table(
        doc,
        "TABEL II",
        "Spesifikasi Lingkungan Perangkat Keras dan Perangkat Lunak Pengujian",
        headers=["Komponen Lingkungan", "Spesifikasi Terukur & Versi Runtime", "Keterangan Pengujian"],
        rows=[
            [
                "Prosesor (CPU)",
                "Intel Core i7-13620H (10 Core Fisik: 6 P-Core + 4 E-Core, 16 Thread Logis)",
                "Pengujian single-host multi-process",
            ],
            [
                "Memori (RAM)",
                f"{bm['system_info']['ram_gb']} GB DDR5",
                "Menampung buffer kanvas 4K (48–50 MB) & N worker",
            ],
            [
                "Sistem Operasi",
                "Windows 11 64-bit (10.0.26200)",
                "Host uji lokal & PowerShell automation",
            ],
            [
                "Runtime Python & Kompilator",
                f"Python {bm['system_info']['python_version']}, Numba 0.68.1 (LLVM), NumPy 2.5.5",
                "NUMBA_NUM_THREADS=1 (Mode 1); 2 threads (Mode 2 demo)",
            ],
            [
                "Layer Komunikasi & Web",
                "Microsoft MPI 10.1 + mpi4py 4.1.2, FastAPI 0.165.0, Uvicorn 0.54.0",
                "Dual Communication Layer + Prometheus Client 0.26.0",
            ],
        ],
        col_widths_in=[1.65, 3.25, 2.10],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
    )

    _switch_layout(doc, num_cols=2)

    # ------------------------------------------------------------------
    # IV. IMPLEMENTASI SISTEM
    # ------------------------------------------------------------------
    add_h1(doc, "IV. IMPLEMENTASI SISTEM")

    add_h2(doc, "A. Mesin Komputasi Numba LLVM & Halo Convolution")
    add_body_p(
        doc,
        [
            ("Tiga modul inti menyusun mesin komputasi (", "n"),
            ("src/kernel/", "code"),
            ("). Pertama, ", "n"),
            ("math4x4.py", "code"),
            (" menyediakan konstruksi matriks kamera 4×4 (", "n"),
            ("build_camera_matrices", "code"),
            ("), perkalian matriks-vektor, operasi dot/cross product, dan ", "n"),
            ("ACES Filmic Tone Mapping", "i"),
            (". Kedua, ", "n"),
            ("raytracer.py", "code"),
            (
                " mengganti rekursi sinar dengan tumpukan iteratif berkapasitas 24 slot di memori lokal agar kompatibel "
                "penuh dengan kompilator ",
                "n",
            ),
            ("@njit", "code"),
            (" [5] serta mendukung pemecahan sinar refleksi Fresnel dan refraksi Snell dengan Total Internal Reflection.", "n"),
        ],
    )
    add_body_p(
        doc,
        [
            ("Ketiga, ", "n"),
            ("fractal.py", "code"),
            (
                " mengeksekusi ray marching 3D Mandelbulb dan iterasi kompleks Mandelbrot. Ketika konvolusi stensil 5×5 "
                "dan 3×3 diterapkan terpisah pada tiap tile, batas piksel tepi biasanya memicu artefak sambungan (",
                "n",
            ),
            ("tile seam", "i"),
            ("). Masalah ini diatasi dengan merender buffer HDR ber-padding ", "n"),
            ("pad = 2", "code"),
            (
                " piksel halo di keempat sisi setiap tile, menjalankan kedua kernel konvolusi, lalu memotong kembali "
                "area interior eksak ",
                "n",
            ),
            ("(w, h)", "code"),
            (".", "n"),
        ],
    )

    add_h2(doc, "B. Hasil Visual Citra 4K (4096×4096)")
    add_body_p(
        doc,
        [
            (
                "Sistem berhasil memproduksi citra beresolusi penuh 4096×4096 pada tiga scene uji utama menggunakan "
                "Mode 1 MPI Dynamic dengan 8 worker. Rangkuman metrik hasil render tercantum pada Tabel III dan "
                "perbandingan visualnya tampak pada Gambar 2.",
                "n",
            )
        ],
    )

    _switch_layout(doc, num_cols=1)

    add_ieee_figure(
        doc,
        FIGURES_DIR / "showcase_4k_composite.png",
        width_in=6.85,
        caption_label="Gambar 2.",
        caption_text=(
            "Komposit hasil render 4K (4096×4096, 16.777.216 piksel) oleh klaster P = 8 worker MPI: "
            "(a) 3D Ray Tracing Studio, (b) 3D Mandelbulb + Konvolusi Halo, dan (c) Cosmic Mandelbrot + Konvolusi Halo."
        ),
    )

    sc_list = bm["showcase_4k"]
    add_ieee_table(
        doc,
        "TABEL III",
        "Ringkasan Hasil Render Showcase 4K (4096×4096, 1.024 Tile, P = 8 Worker MPI Dynamic)",
        headers=["Scene & Mesin Komputasi", "SPP", "Waktu (s)", "Throughput", "Load Imbalance", "Integritas & Prefix SHA-256"],
        rows=[
            [
                f"{r['scene_id']} ({r['engine']})",
                str(r["samples_per_pixel"]),
                f"{r['total_time_sec']:.3f}".replace(".", ","),
                f"{r['throughput_tiles_per_sec']:.2f} t/s ({r['throughput_mpixels_per_sec']:.2f} Mpx/s)".replace(".", ","),
                f"{r['load_imbalance_pct']:.2f}%".replace(".", ","),
                f"100,0% ({r['saved_image']['sha256'][:16]}...)",
            ]
            for r in sc_list
        ],
        col_widths_in=[1.85, 0.42, 0.72, 1.55, 0.90, 1.56],
        alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.LEFT,
        ],
    )

    _switch_layout(doc, num_cols=2)

    add_h2(doc, "C. Antarmuka Web Interaktif & Paket Kontainerisasi")
    add_body_p(
        doc,
        [
            ("Antarmuka web (", "n"),
            ("src/web/", "code"),
            (") memakai arsitektur kanvas HTML5 dua lapis (", "n"),
            ("primaryPixels", "code"),
            (" untuk lukisan blok piksel progresif dan ", "n"),
            ("primaryOverlay", "code"),
            (
                " pada 60 FPS untuk bingkai warna per ID worker beserta sorotan kedip merah RE-QUEUE!). Terdapat tiga tab "
                "fungsional: Live Viewport, Compare 1 vs N, dan Telemetry. Paket kontainerisasi (",
                "n",
            ),
            ("docker/docker-compose.yml", "code"),
            (") memadukan layanan ", "n"),
            ("master", "code"),
            (", ", "n"),
            ("worker", "code"),
            (" dengan penskalaan ", "n"),
            ("replicas", "code"),
            (" [10], Prometheus [9], cAdvisor, dan Grafana siap pakai.", "n"),
        ],
    )

    # ------------------------------------------------------------------
    # V. PENGUJIAN DAN ANALISIS PERFORMANSI
    # ------------------------------------------------------------------
    add_h1(doc, "V. PENGUJIAN DAN ANALISIS PERFORMANSI")

    add_body_p(
        doc,
        [
            (
                "Seluruh enam parameter pengujian wajib UAS telah dijalankan pada perangkat uji dengan skrip terotomasi "
                "(total durasi suite 131,82 detik). Sebelum analisis komparatif, profil beban pada P = 1 mengonfirmasi "
                "karakter non-seragam pada scene ",
                "n",
            ),
            ("raytrace_studio", "code"),
            (
                ": waktu komputasi tile bervariasi dari minimum 9,92 ms (area langit) hingga maksimum 37,52 ms (area "
                "bola kristal tengah — 3,78× lebih berat), dengan rata-rata 15,77 ms dan simpangan baku 4,87 ms.",
                "n",
            ),
        ],
    )

    add_h2(doc, "A. Strong Scaling, Speedup, Efisiensi, dan Throughput")
    add_body_p(
        doc,
        [
            ("Pengujian ", "n"),
            ("strong scaling", "i"),
            (" mempertahankan ukuran matriks tetap ", "n"),
            ("4096×4096", "code"),
            (" (1.024 tile ukuran ", "n"),
            ("128×128", "code"),
            (", 1 SPP) pada ", "n"),
            ("P = 1, 2, 4, 8, dan 16", "code"),
            (" worker Mode 1 MPI. Data empiris dirangkum pada Tabel IV serta divisualisasikan pada Gambar 3–5.", "n"),
        ],
    )

    _switch_layout(doc, num_cols=1)

    strong_rows = []
    for r in bm["strong_scaling"]:
        p_lbl = f"{r['worker_nodes']} (Seq)" if r["worker_nodes"] == 1 else str(r["worker_nodes"])
        strong_rows.append(
            [
                p_lbl,
                f"{r['total_time_sec']:.3f}".replace(".", ","),
                f"{r['speedup']:.2f}×".replace(".", ","),
                f"{r['amdahl_predicted_speedup']:.2f}×".replace(".", ","),
                f"{r['efficiency_pct']:.1f}%".replace(".", ","),
                f"{r['throughput_tiles_per_sec']:.1f}".replace(".", ","),
                f"{r['throughput_mpixels_per_sec']:.2f}".replace(".", ","),
                f"{r['avg_comm_latency_ms']:.3f}".replace(".", ","),
                f"{r['p95_comm_latency_ms']:.3f}".replace(".", ","),
                f"{r['load_imbalance_pct']:.2f}%".replace(".", ","),
            ]
        )

    add_ieee_table(
        doc,
        "TABEL IV",
        f"Hasil Pengujian Strong Scaling pada Matriks 4096×4096 (Mode 1 MPI, f Amdahl = {bm['amdahl_fitted_serial_fraction']*100:.2f}%)".replace(".", ","),
        headers=["Worker (P)", "Waktu (s)", "Speedup", "Amdahl", "Efisiensi", "Tput (t/s)", "Mpx/s", "Avg Lat (ms)", "P95 Lat (ms)", "Imbalance"],
        rows=strong_rows,
        col_widths_in=[0.74, 0.64, 0.64, 0.62, 0.68, 0.72, 0.60, 0.80, 0.80, 0.76],
        alignments=[WD_ALIGN_PARAGRAPH.CENTER] + [WD_ALIGN_PARAGRAPH.RIGHT] * 9,
        highlight_rows={3, 4},
    )

    _switch_layout(doc, num_cols=2)

    add_ieee_figure(
        doc,
        CHARTS_DIR / "01_execution_time_vs_processors.png",
        width_in=3.30,
        caption_label="Gambar 3.",
        caption_text="Waktu eksekusi total (detik) dan throughput agregat (tiles/s) terhadap jumlah worker P = 1..16.",
    )
    add_ieee_figure(
        doc,
        CHARTS_DIR / "02_speedup_amdahl_comparison.png",
        width_in=3.30,
        caption_label="Gambar 4.",
        caption_text="Perbandingan kurva speedup empiris terhadap garis ideal linear dan model Hukum Amdahl (f = 6,70%).",
    )
    add_ieee_figure(
        doc,
        CHARTS_DIR / "03_efficiency_vs_processors.png",
        width_in=3.30,
        caption_label="Gambar 5.",
        caption_text="Tren efisiensi paralel (%) terhadap peningkatan jumlah worker dengan batas 10 core fisik.",
    )

    add_body_p(
        doc,
        [
            ("Analisis Ilmiah (Teori vs Praktik): ", "b"),
            ("Pada ", "n"),
            ("P = 2", "code"),
            (" teramati fenomena ", "n"),
            ("super-linear speedup", "i"),
            (" (2,24×, efisiensi 112,0%) dan pada ", "n"),
            ("P = 4", "code"),
            (
                " nyaris linear sempurna (3,99×, efisiensi 99,7%). Kondisi ini dipicu ketersediaan cache L2/L3 agregat "
                "lebih besar per proses serta penjadwalan OS Windows yang memprioritaskan 6 Performance-Core (P-Core) "
                "berfrekuensi tinggi secara serempak.",
                "n",
            ),
        ],
    )
    add_body_p(
        doc,
        [
            ("Pada ", "n"),
            ("P = 8", "code"),
            (
                ", waktu turun dari 16,147 s menjadi 2,428 s (speedup 6,65×, efisiensi 83,1%, throughput 421,7 tiles/s "
                "dengan latensi rata-rata hanya 0,084 ms). Penurunan efisiensi ke 83,1% menandai mulai terpakainya "
                "kombinasi 6 P-Core dan 2 Efficiency-Core serta penurunan ringan all-core turbo clock.",
                "n",
            ),
        ],
    )
    add_body_p(
        doc,
        [
            ("Pada ", "n"),
            ("P = 16", "code"),
            (
                " (17 proses MPI total termasuk Rank 0), waktu hanya menyusut tipis ke 2,194 s (speedup 7,36×), sehingga "
                "efisiensi turun ke 46,0% dan latensi komunikasi rata-rata melonjak hampir 7× menjadi 0,571 ms (P95: "
                "2,082 ms). Fenomena ini selaras dengan batas perangkat keras 10 inti fisik CPU: eksekusi ",
                "n",
            ),
            ("hyper-threading", "i"),
            (
                " (16 thread logis) berbagi unit floating-point (FPU/AVX) yang sama pada beban compute-bound. Pencocokan "
                "regresi Hukum Amdahl (2) menghasilkan fraksi serial efektif ",
                "n",
            ),
            ("f = 6,70%", "code"),
            (" dengan prediksi 7,98× pada P = 16 yang konsisten mengikuti kurva saturasi empiris.", "n"),
        ],
    )

    add_h2(doc, "B. Weak Scaling (Hukum Gustafson)")
    add_body_p(
        doc,
        [
            ("Uji ", "n"),
            ("weak scaling", "i"),
            (" menjaga beban kerja konstan sebesar ", "n"),
            ("1024×1024", "code"),
            (
                " piksel per worker sehingga ukuran masalah membesar dari 1,05 Mpx (P = 1) hingga 16,78 Mpx (P = 16). "
                "Hasil tertera pada Tabel V dan Gambar 6.",
                "n",
            ),
        ],
    )

    _switch_layout(doc, num_cols=1)

    weak_rows = [
        [
            str(r["worker_nodes"]),
            f"{r['width']} × {r['height']}",
            f"{r['total_pixels']/1e6:.2f} Mpx".replace(".", ","),
            f"{r['total_time_sec']:.3f}".replace(".", ","),
            f"{r['weak_efficiency_pct']:.1f}%".replace(".", ","),
            f"{r['scaled_speedup']:.2f}×".replace(".", ","),
            f"{r['throughput_mpixels_per_sec']:.2f}".replace(".", ","),
        ]
        for r in bm["weak_scaling"]
    ]
    add_ieee_table(
        doc,
        "TABEL V",
        "Hasil Pengujian Weak Scaling (Beban Konstan 1024×1024 Piksel per Worker)",
        headers=["Worker (P)", "Resolusi Total", "Total Piksel", "Waktu (s)", "Efisiensi Weak", "Scaled Speedup", "Throughput (Mpx/s)"],
        rows=weak_rows,
        col_widths_in=[0.82, 1.25, 1.00, 0.85, 1.02, 1.02, 1.04],
        alignments=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER] + [WD_ALIGN_PARAGRAPH.RIGHT] * 5,
    )

    add_ieee_figure(
        doc,
        CHARTS_DIR / "04_strong_vs_weak_scaling.png",
        width_in=6.60,
        caption_label="Gambar 6.",
        caption_text="Perbandingan kurva Strong Scaling (Hukum Amdahl) vs Weak Scaling (Hukum Gustafson) pada skala 1–16 node.",
    )

    _switch_layout(doc, num_cols=2)

    add_body_p(
        doc,
        [
            ("Pada P = 2, waktu eksekusi nyaris konstan sempurna (0,775 s menjadi ", "n"),
            ("0,780 s", "b"),
            (
                ", efisiensi weak 99,5%). Perbedaan menarik muncul antara rasio aspek 2:1 (2048×1024 dan 4096×2048) "
                "dibandingkan rasio 1:1 (2048×2048 dan 4096×4096): pada rasio melebar 2:1, porsi area langit di sisi "
                "kiri-kanan lebih luas sehingga biaya komputasi rata-rata per piksel lebih ringan—itulah sebabnya P = 8 "
                "(1,149 s) sedikit lebih cepat daripada P = 4 (1,198 s). Di atas batas inti fisik (P = 16), throughput "
                "tetap tumbuh hingga puncak ",
                "n",
            ),
            ("8,00 Mpx/s", "b"),
            (" (scaled speedup 5,92×).", "n"),
        ],
    )

    add_h2(doc, "C. Granularitas Ukuran Tile & Static vs Dynamic Scheduling")
    add_body_p(
        doc,
        [
            ("Pengujian pada matriks 4096×4096 dengan ", "n"),
            ("P = 8", "code"),
            (" worker MPI membandingkan tiga ukuran tile (32, 128, 512) serta strategi Static Block versus Dynamic Spiral Queue (Tabel VI dan Gambar 7).", "n"),
        ],
    )

    _switch_layout(doc, num_cols=1)

    tg_rows = []
    for t in bm["tile_granularity"]:
        sz = t["tile_size"]
        lbl = f"Dynamic {sz} × {sz} px (Sweet Spot)" if sz == 128 else f"Dynamic {sz} × {sz} px"
        tg_rows.append(
            [
                lbl,
                f"{t['total_tiles']:,}".replace(",", "."),
                f"{t['total_time_sec']:.3f}".replace(".", ","),
                f"{t['avg_comm_latency_ms']:.3f}".replace(".", ","),
                f"{t['comm_overhead_pct']:.2f}%".replace(".", ","),
                f"{t['load_imbalance_pct']:.2f}%".replace(".", ","),
            ]
        )
    st_row = bm["static_vs_dynamic"]["static"]
    tg_rows.append(
        [
            "Static Block 128 × 128 px",
            f"{st_row['total_tiles']:,}".replace(",", "."),
            f"{st_row['total_time_sec']:.3f}".replace(".", ","),
            f"{st_row['avg_comm_latency_ms']:.3f} (batch)".replace(".", ","),
            f"{st_row['comm_overhead_pct']:.2f}%".replace(".", ","),
            f"{st_row['load_imbalance_pct']:.2f}%".replace(".", ","),
        ]
    )

    add_ieee_table(
        doc,
        "TABEL VI",
        "Pengaruh Ukuran Tile dan Algoritma Penjadwalan (4096×4096, P = 8 Worker MPI)",
        headers=["Konfigurasi Penjadwalan", "Total Tile", "Waktu (s)", "Avg Comm Lat (ms)", "Comm Overhead", "Load Imbalance"],
        rows=tg_rows,
        col_widths_in=[2.25, 0.85, 0.80, 1.15, 0.95, 1.00],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.RIGHT] * 5,
        highlight_rows={1},
    )

    add_ieee_figure(
        doc,
        CHARTS_DIR / "05_tile_granularity_bottleneck.png",
        width_in=6.60,
        caption_label="Gambar 7.",
        caption_text="Trade-off granularitas tile (32, 128, 512 px) terhadap communication overhead vs load imbalance serta perbandingan Static vs Dynamic Scheduling.",
    )

    _switch_layout(doc, num_cols=2)

    add_body_p(
        doc,
        [
            (
                "Ukuran tile 32×32 (16.384 pesan) menaikkan communication overhead ke 1,45% walau imbalance hanya 0,16%. "
                "Sebaliknya, tile 512×512 (64 blok) menekan overhead ke 0,11% namun memperburuk load imbalance 12× lipat "
                "menjadi 3,73% karena satu pekerja tertahan pada blok kaca refraktif. Ukuran ",
                "n",
            ),
            ("128×128 px", "b"),
            (
                " (1.024 tile, avg latency 0,108 ms, overhead 0,42%, imbalance 0,31%) terbukti menjadi titik seimbang ",
                "n",
            ),
            ("sweet spot", "i"),
            (".", "n"),
        ],
    )
    add_body_p(
        doc,
        [
            (
                "Pada komparasi penjadwalan (128×128, P = 8), partisi Static menyebabkan rank_1 (wilayah langit) selesai "
                "pada 2,243 detik lalu menganggur 1,27 detik menunggu rank_7 (3,516 detik), memicu imbalance 17,48%. "
                "Dynamic Spiral Queue mengalokasikan 159 tile ke rank_1 dan 122–127 tile ke pekerja lain sehingga "
                "kedelapan node rampung serentak pada rentang 3,210–3,235 detik (imbalance turun 56× menjadi 0,31%).",
                "n",
            )
        ],
    )

    add_h2(doc, "D. Komparasi Protokol Komunikasi: MPI vs FastAPI REST")
    add_body_p(
        doc,
        [
            (
                "Pengujian ini membandingkan Mode 1 MPI biner terhadap Mode 2 FastAPI REST (PNG+Base64) pada beban "
                "identik 4096×4096 (Tabel VII dan Gambar 8).",
                "n",
            )
        ],
    )

    _switch_layout(doc, num_cols=1)

    proto_rows = [
        [
            f"P = {p['workers']} Worker",
            f"{p['mpi_time_sec']:.3f}".replace(".", ","),
            f"{p['mpi_avg_latency_ms']:.3f}".replace(".", ","),
            f"{p['rest_time_sec']:.3f}".replace(".", ","),
            f"{p['rest_avg_latency_ms']:.2f} (P95: {p['rest_p95_latency_ms']:.2f})".replace(".", ","),
            f"{p['rest_overhead_ratio']:.2f}×".replace(".", ","),
        ]
        for p in bm["protocol_comparison"]
    ]
    add_ieee_table(
        doc,
        "TABEL VII",
        "Perbandingan Overhead Protokol Komunikasi Mode 1 (MPI) vs Mode 2 (FastAPI REST)",
        headers=["Skala Klaster", "Waktu MPI (s)", "Latensi MPI (ms)", "Waktu REST (s)", "Latensi REST (ms)", "Rasio REST/MPI"],
        rows=proto_rows,
        col_widths_in=[1.15, 0.95, 1.15, 1.00, 1.65, 1.10],
        alignments=[WD_ALIGN_PARAGRAPH.CENTER] + [WD_ALIGN_PARAGRAPH.RIGHT] * 5,
    )

    add_ieee_figure(
        doc,
        CHARTS_DIR / "06_mpi_vs_rest_protocol.png",
        width_in=6.60,
        caption_label="Gambar 8.",
        caption_text="Perbandingan waktu eksekusi total dan latensi komunikasi per tile antara protokol biner MPI dan REST HTTP/PNG+Base64.",
    )

    _switch_layout(doc, num_cols=2)

    add_body_p(
        doc,
        [
            (
                "MPI unggul jauh dalam latensi transfer (0,084–0,090 ms/tile) karena menyalin buffer biner mentah tanpa "
                "serialisasi teks. REST menanggung pengodean PNG, Base64, parsing JSON, dan transaksi HTTP/1.1 (1,74–2,33 "
                "ms/tile). Saat P = 8, waktu komputasi memendek sehingga antrean serialisasi HTTP di Master tunggal "
                "melebarkan selisih waktu menjadi 1,43×. Hal ini memvalidasi keputusan desain hibrida: MPI untuk "
                "skalabilitas HPC mentah, REST+WebSocket untuk ketahanan kegagalan dan pemantauan langsung.",
                "n",
            )
        ],
    )

    add_h2(doc, "E. Pengujian Fault Tolerance & Integritas Piksel SHA-256")
    add_body_p(
        doc,
        [
            (
                "Uji ketahanan kegagalan dijalankan pada Mode 2 dengan 4 worker (4096×4096, 2 SPP, timeout heartbeat "
                "2,5 detik). Pada progres 40,62%, ",
                "n",
            ),
            ("worker-2", "code"),
            (" dimatikan paksa menggunakan ", "n"),
            ("os._exit(137)", "code"),
            (". Hasil perbandingan terhadap run normal tertera pada Tabel VIII dan Gambar 9.", "n"),
        ],
    )

    _switch_layout(doc, num_cols=1)

    ft = bm["fault_tolerance"]
    cw = ft["clean_worker_tiles"]
    fw = ft["fault_worker_tiles"]
    add_ieee_table(
        doc,
        "TABEL VIII",
        "Hasil Pengujian Fault Tolerance (4096×4096, 2 SPP, 4 Worker, Kill worker-2 @ 40,62%)",
        headers=["Parameter Pengujian", "Run Normal (4 Worker)", "Run Fault Injection (worker-2 Mati)"],
        rows=[
            [
                "Waktu Eksekusi Total",
                f"{ft['clean_time_sec']:.3f} detik".replace(".", ","),
                f"{ft['fault_time_sec']:.3f} detik (Penalti +{ft['time_penalty_sec']:.3f} s / +{ft['time_penalty_pct']:.2f}%)".replace(".", ","),
            ],
            ["Waktu Deteksi Heartbeat Timeout", "—", f"{ft['detection_time_sec']:.3f} detik".replace(".", ",")],
            ["Waktu Pengambilalihan Tile (#421)", "—", f"{ft['tile_reassignment_sec']:.3f} detik (1 ms) oleh worker-1".replace(".", ",")],
            [
                "Distribusi Tile Akhir per Worker",
                f"w1:{cw['worker-1']}, w2:{cw['worker-2']}, w3:{cw['worker-3']}, w4:{cw['worker-4']}",
                f"w1:{fw['worker-1']}, w2:{fw['worker-2']} (DEAD), w3:{fw['worker-3']}, w4:{fw['worker-4']}",
            ],
            ["Total Tile Terselesaikan", "1.024 / 1.024 (100,0%)", "1.024 / 1.024 (100,0%)"],
            ["Integritas Piksel & Hash SHA-256", f"100,0% ({ft['clean_sha256'][:16]}...)", f"100,0% ({ft['fault_sha256'][:16]}... — IDENTIK)"],
        ],
        col_widths_in=[2.35, 2.05, 2.60],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT],
        highlight_rows={0, 5},
    )

    add_ieee_figure(
        doc,
        CHARTS_DIR / "07_fault_tolerance_analysis.png",
        width_in=6.60,
        caption_label="Gambar 9.",
        caption_text="Analisis komparatif waktu eksekusi, distribusi beban tile pasca-kegagalan worker-2, serta rincian latensi deteksi dan re-queuing.",
    )

    _switch_layout(doc, num_cols=2)

    add_body_p(
        doc,
        [
            (
                "Ketika worker-2 mati pada tile ke-107, tiga pekerja tersisa tetap memproses antrean tanpa henti. Master "
                "mendeteksi timeout dalam 2,694 detik (pada saat progres mencapai 64,75%), mengembalikan tile #421 ke "
                "kepala antrean, dan worker-1 mengambil alih dalam 1 milidetik. Penalti waktu hanya +13,81% dan hash "
                "SHA-256 array RGB 48 MiB (50.331.648 byte) terbukti 100% bit-for-bit identik (",
                "n",
            ),
            ("4b2d676f48052fe3...", "code"),
            (") baik terhadap run normal maupun showcase Mode 1 MPI.", "n"),
        ],
    )

    add_h2(doc, "F. Verifikasi Unit Test & Keterbatasan Eksperimen")
    add_body_p(
        doc,
        [
            ("Kelayakan fungsional diverifikasi oleh 6 kasus uji otomatis pada ", "n"),
            ("tests/test_system.py", "code"),
            (" (lulus 6/6 dalam 1,73 detik): operasi aljabar matriks 4×4 (", "n"),
            ("test_math4x4_operations", "code"),
            ("), cakupan eksak grid 4096×4096, kecocokan bit-identik tile ray tracing maupun ", "n"),
            ("2-pixel halo convolution", "i"),
            (" pada kedua fraktal terhadap full-frame, penulisan atomik ", "n"),
            ("SharedStorageManager", "code"),
            (", serta simulasi otomatis logika ", "n"),
            ("fault recovery re-queue", "i"),
            (".", "n"),
        ],
    )
    add_body_p(
        doc,
        [
            (
                "Keterbatasan utama penelitian ini ialah seluruh node uji dijalankan sebagai multi-proses pada satu host "
                "fisik (10 core / 16 thread) melalui memori bersama dan antarmuka loopback, sehingga saturasi terjadi "
                "setelah P = 8 dan latensi jaringan riil antar mesin belum diukur. Selain itu, pada provisioning Grafana "
                "teridentifikasi kebutuhan sinkronisasi field ",
                "n",
            ),
            ("uid: Prometheus", "code"),
            (" pada ", "n"),
            ("datasources/prometheus.yml", "code"),
            (" agar panel dashboard tersambung otomatis saat deployment Docker Compose.", "n"),
        ],
    )

    # ------------------------------------------------------------------
    # VI. KESIMPULAN & SARAN
    # ------------------------------------------------------------------
    add_h1(doc, "VI. KESIMPULAN & SARAN")

    add_h2(doc, "A. Kesimpulan")
    add_bullet_p(
        doc,
        "1) ",
        [
            ("Sistem ", "n"),
            ("Distributed 3D Ray Tracing & Fractal Render Farm", "b"),
            (
                " berhasil dibangun dan diuji pada matriks 4096×4096 (16.777.216 piksel) dengan lima komponen wajib "
                "arsitektur terdistribusi serta dua mesin komputasi terakselerasi Numba LLVM.",
                "n",
            ),
        ],
    )
    add_bullet_p(
        doc,
        "2) ",
        [
            (
                "Strategi Dual Communication Layer berhasil memadukan performa HPC Mode 1 MPI (speedup 6,65× pada P = 8 "
                "dengan efisiensi 83,1%, dan 7,36× pada P = 16 dalam 2,194 detik; sesuai model Amdahl f = 6,70%) dengan "
                "fleksibilitas Mode 2 REST/WebSocket.",
                "n",
            )
        ],
    )
    add_bullet_p(
        doc,
        "3) ",
        [
            (
                "Penjadwalan Dynamic Spiral Queue dengan ukuran tile optimal 128×128 px (1.024 tile) memangkas "
                "ketidakseimbangan beban sebesar 56× (dari 17,48% pada partisi statis menjadi 0,31%).",
                "n",
            )
        ],
    )
    add_bullet_p(
        doc,
        "4) ",
        [
            (
                "Mekanisme Fault Tolerance sukses memulihkan kegagalan mendadak 1 dari 4 worker pada progres 40,62% "
                "dengan deteksi 2,694 detik, re-queue 1 ms, penalti waktu +13,81%, dan integritas piksel 100,0% "
                "(SHA-256 bit-identik).",
                "n",
            )
        ],
    )
    add_bullet_p(
        doc,
        "5) ",
        [
            (
                "Visualisasi Live Bucket Rendering, komparasi 1 vs N Node, serta stack monitoring Docker Compose "
                "(Prometheus + Grafana + cAdvisor) telah terintegrasi penuh dan siap didemonstrasikan.",
                "n",
            )
        ],
    )

    add_h2(doc, "B. Saran Pengembangan")
    add_bullet_p(
        doc,
        "1) ",
        [
            ("Klaster Multi-Mesin Fisik: ", "b"),
            (
                "Menjalankan eksperimen pada banyak node fisik terpisah di jaringan LAN/cloud atau Kubernetes multi-host "
                "guna mengukur dampak bandwidth riil terhadap sweet spot ukuran tile di luar batas 10 core lokal.",
                "n",
            ),
        ],
    )
    add_bullet_p(
        doc,
        "2) ",
        [
            ("Migrasi Mode Live ke gRPC Streaming: ", "b"),
            (
                "Mengganti payload REST JSON+Base64 menjadi gRPC Protocol Buffers untuk menurunkan latensi live cluster "
                "dari ~2,33 ms mendekati efisiensi biner MPI.",
                "n",
            ),
        ],
    )
    add_bullet_p(
        doc,
        "3) ",
        [
            ("Komputasi Heterogen CPU + GPU: ", "b"),
            (
                "Menambahkan backend Numba CUDA pada node ber-GPU dengan penjadwalan capability-aware agar matriks "
                "8192×8192 atau path tracing SPP tinggi dapat diselesaikan secara interaktif.",
                "n",
            ),
        ],
    )

    # ------------------------------------------------------------------
    # DAFTAR PUSTAKA (IEEE Style [1]..[10])
    # ------------------------------------------------------------------
    add_h1(doc, "DAFTAR PUSTAKA")

    refs = [
        "[1] G. M. Amdahl, \"Validity of the single processor approach to achieving large scale computing capabilities,\" Proc. AFIPS Spring Joint Computer Conference, pp. 483–485, 1967.",
        "[2] J. L. Gustafson, \"Reevaluating Amdahl's law,\" Communications of the ACM, vol. 31, no. 5, pp. 532–533, 1988.",
        "[3] T. Whitted, \"An improved illumination model for shaded display,\" Communications of the ACM, vol. 23, no. 6, pp. 343–349, 1980.",
        "[4] L. Dalcin dan Y.-L. L. Fang, \"mpi4py: Status update after 12 years of development,\" Computing in Science & Engineering, vol. 23, no. 4, pp. 47–54, 2021.",
        "[5] S. K. Lam, A. Pitrou, dan S. Seibert, \"Numba: A LLVM-based Python JIT compiler,\" Proc. 2nd Workshop on the LLVM Compiler Infrastructure in HPC (LLVM '15), pp. 1–6, 2015.",
        "[6] M. Pharr, W. Jakob, dan G. Humphreys, Physically Based Rendering: From Theory to Implementation, 4th ed. Cambridge, MA: MIT Press, 2023.",
        "[7] P. Pacheco dan M. Malensek, An Introduction to Parallel Programming, 2nd ed. Burlington, MA: Morgan Kaufmann, 2021.",
        "[8] S. Ramírez, \"FastAPI: Modern, fast (high-performance) web framework for building APIs with Python,\" Dokumentasi Resmi FastAPI, 2024. [Daring]. Tersedia: https://fastapi.tiangolo.com.",
        "[9] B. Brazil, Prometheus: Up & Running — Infrastructure and Application Performance Monitoring. Sebastopol, CA: O'Reilly Media, 2018.",
        "[10] D. Merkel, \"Docker: Lightweight Linux containers for consistent development and deployment,\" Linux Journal, vol. 2014, no. 239, Art. no. 2, 2014.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Inches(0.24)
        p.paragraph_format.first_line_indent = Inches(-0.24)
        p.paragraph_format.line_spacing = 1.04
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2.5)
        r = p.add_run(ref)
        r.font.name = "Times New Roman"
        r.font.size = Pt(8.5)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))


def main() -> None:
    arch_png = FIGURES_DIR / "architecture_diagram.png"
    showcase_png = FIGURES_DIR / "showcase_4k_composite.png"

    print("[1/3] Membuat diagram arsitektur 300-DPI...", flush=True)
    generate_architecture_diagram(arch_png)
    print(f"      -> {arch_png}")

    print("[2/3] Membuat komposit showcase 4K 300-DPI...", flush=True)
    generate_showcase_composite(showcase_png)
    print(f"      -> {showcase_png}")

    print("[3/3] Membangun dokumen Word format IEEE 2-kolom...", flush=True)
    build_ieee_docx(OUTPUT_DOCX)
    print(f"      -> {OUTPUT_DOCX}")
    print("Selesai!", flush=True)


if __name__ == "__main__":
    main()
