"""Generator Presentasi PowerPoint UAS KPT (12 Slide Widescreen 16:9).

Proyek      : Distributed 3D Ray Tracing & Fractal Render Farm (Tema 3: Matriks 4096x4096)
Mata Kuliah : Komputasi Paralel dan Terdistribusi (3 SKS) - Universitas Siliwangi

Cara Pakai:
  1. Ubah daftar identitas anggota pada konstanta `AUTHORS` di bawah bila diperlukan.
  2. Jalankan dari folder proyek atau workspace:
       python KPT-UAS/docs/build_presentation_pptx.py
  3. Output:
       KPT-UAS/docs/PRESENTASI_UAS_KPT.pptx
"""

from __future__ import annotations

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Iterable

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

# ==============================================================================
# IDENTITAS ANGGOTA KELOMPOK (Silakan sesuaikan sebelum pengumpulan)
# ==============================================================================
AUTHORS = [
    {"name": "[Nama Anggota 1]", "nim": "2X7006XXX"},
    {"name": "[Nama Anggota 2]", "nim": "2X7006XXX"},
    {"name": "[Nama Anggota 3]", "nim": "2X7006XXX"},
]

COURSE_LINE = (
    "Program Studi Informatika, Fakultas Teknik, Universitas Siliwangi\n"
    "Dosen Pengampu: Ir. Randi Rizal, Ph.D. | Semester Ganjil 2026/2027"
)

# ==============================================================================
# PATH PROYEK & ASET VISUAL
# ==============================================================================
DOCS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DOCS_DIR.parent
FIGURES_DIR = DOCS_DIR / "figures"
CHARTS_DIR = PROJECT_ROOT / "results" / "charts"
OUTPUTS_DIR = PROJECT_ROOT / "storage" / "outputs"
BENCHMARK_JSON = PROJECT_ROOT / "results" / "benchmark_results.json"
OUT_PPTX = DOCS_DIR / "PRESENTASI_UAS_KPT.pptx"

# ==============================================================================
# PALET WARNA & TIPOGRAFI (Light Optical Studio + 2 Dark Anchor Slides)
# ==============================================================================
DARK_BG = RGBColor(0x0B, 0x13, 0x24)
DARK_SURFACE = RGBColor(0x11, 0x1C, 0x33)
DARK_BORDER = RGBColor(0x23, 0x33, 0x54)
LIGHT_TEXT = RGBColor(0xF8, 0xFA, 0xFC)
LIGHT_MUTED = RGBColor(0x94, 0xA3, 0xB8)
LIGHT_BLUE = RGBColor(0x60, 0xA5, 0xFA)
LIGHT_TEAL = RGBColor(0x2D, 0xD4, 0xBF)

LIGHT_BG = RGBColor(0xF6, 0xF8, 0xFB)
CARD_BG = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
BORDER_SOFT = RGBColor(0xE2, 0xE8, 0xF0)
INK = RGBColor(0x0F, 0x17, 0x2A)
MUTED = RGBColor(0x47, 0x55, 0x69)

COBALT = RGBColor(0x1D, 0x4E, 0xD8)
COBALT_SOFT = RGBColor(0xEF, 0xF6, 0xFF)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
TEAL_SOFT = RGBColor(0xF0, 0xFD, 0xFA)
CORAL = RGBColor(0xDC, 0x26, 0x26)
CORAL_SOFT = RGBColor(0xFE, 0xF2, 0xF2)
AMBER = RGBColor(0xB4, 0x53, 0x09)
AMBER_SOFT = RGBColor(0xFF, 0xFB, 0xEB)

FONT_DISPLAY = "Bahnschrift"
FONT_BODY = "Segoe UI"
FONT_MONO = "Consolas"

SLIDE_W = 13.333
SLIDE_H = 7.5
TOTAL_SLIDES = 12


# ==============================================================================
# HELPER GEOMETRI & KONSTRUKSI SLIDE
# ==============================================================================
def fmt(val: float, dec: int = 3) -> str:
    """Format angka desimal dengan pembulatan ROUND_HALF_UP dan koma Indonesia."""
    q = Decimal("1") if dec == 0 else Decimal("1." + "0" * dec)
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP)).replace(".", ",")


def ensure_true_pngs() -> None:
    """Pastikan seluruh aset figur tersimpan sebagai PNG standar untuk PPTX."""
    for name in ("fault_tolerance_flow.png", "live_dashboard_screenshot.png"):
        path = FIGURES_DIR / name
        if path.exists():
            with Image.open(path) as im:
                if im.format != "PNG":
                    im.convert("RGB").save(path, format="PNG")


def set_slide_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_color: RGBColor | None = None,
    line_color: RGBColor | None = None,
    line_pt: float = 1.0,
    rounded: bool = False,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded and len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.035
    if fill_color is not None:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill_color
    else:
        shp.fill.background()
    if line_color is not None:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(line_pt)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def add_card(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_color: RGBColor = CARD_BG,
    border_color: RGBColor = BORDER,
    top_accent: RGBColor | None = None,
    left_accent: RGBColor | None = None,
):
    card = add_rect(slide, x, y, w, h, fill_color=fill_color, line_color=border_color, line_pt=1.0)
    if top_accent is not None:
        add_rect(slide, x, y, w, 0.06, fill_color=top_accent, line_color=None)
    if left_accent is not None:
        add_rect(slide, x, y, 0.07, h, fill_color=left_accent, line_color=None)
    return card


def add_textbox(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    paragraphs: list[dict],
    anchor: MSO_ANCHOR = MSO_ANCHOR.TOP,
    margin_lr: float = 0.04,
    margin_tb: float = 0.02,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(margin_lr)
    tf.margin_right = Inches(margin_lr)
    tf.margin_top = Inches(margin_tb)
    tf.margin_bottom = Inches(margin_tb)

    for idx, pspec in enumerate(paragraphs):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = pspec.get("align", PP_ALIGN.LEFT)
        p.space_before = Pt(pspec.get("space_before", 0))
        p.space_after = Pt(pspec.get("space_after", 4))
        p.line_spacing = pspec.get("line_spacing", 1.15)
        for rspec in pspec["runs"]:
            r = p.add_run()
            r.text = rspec["text"]
            r.font.name = rspec.get("font", FONT_BODY)
            r.font.size = Pt(rspec.get("size", 13))
            r.font.bold = rspec.get("bold", False)
            r.font.italic = rspec.get("italic", False)
            r.font.color.rgb = rspec.get("color", INK)
    return tb


def add_picture_fit(
    slide,
    img_path: Path,
    x: float,
    y: float,
    max_w: float,
    max_h: float,
    center_h: bool = True,
    center_v: bool = True,
):
    with Image.open(img_path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    w = iw * scale
    h = ih * scale
    px = x + (max_w - w) / 2.0 if center_h else x
    py = y + (max_h - h) / 2.0 if center_v else y
    return slide.shapes.add_picture(str(img_path), Inches(px), Inches(py), width=Inches(w), height=Inches(h))


def add_header_and_footer(
    slide,
    slide_num: int,
    title: str,
    subtitle: str,
    dark: bool = False,
) -> None:
    set_slide_bg(slide, DARK_BG if dark else LIGHT_BG)
    t_color = LIGHT_TEXT if dark else INK
    s_color = LIGHT_MUTED if dark else MUTED
    f_color = LIGHT_MUTED if dark else MUTED
    rule_col = DARK_BORDER if dark else BORDER_SOFT

    add_textbox(
        slide,
        0.58,
        0.30,
        12.15,
        0.52,
        [
            {
                "space_after": 0,
                "runs": [{"text": title, "font": FONT_DISPLAY, "size": 24, "bold": True, "color": t_color}],
            }
        ],
    )
    add_textbox(
        slide,
        0.58,
        0.82,
        12.15,
        0.38,
        [
            {
                "space_after": 0,
                "runs": [{"text": subtitle, "font": FONT_BODY, "size": 12.5, "color": s_color}],
            }
        ],
    )
    add_rect(slide, 0.60, 1.24, 12.13, 0.015, fill_color=rule_col)

    # Footer
    add_rect(slide, 0.60, 7.02, 12.13, 0.012, fill_color=rule_col)
    add_textbox(
        slide,
        0.58,
        7.06,
        9.50,
        0.30,
        [
            {
                "space_after": 0,
                "runs": [
                    {
                        "text": "UAS KPT 2026 | Informatika Universitas Siliwangi",
                        "font": FONT_BODY,
                        "size": 9.5,
                        "color": f_color,
                    }
                ],
            }
        ],
    )
    add_textbox(
        slide,
        11.20,
        7.06,
        1.53,
        0.30,
        [
            {
                "align": PP_ALIGN.RIGHT,
                "space_after": 0,
                "runs": [
                    {
                        "text": f"{slide_num} / {TOTAL_SLIDES}",
                        "font": FONT_MONO,
                        "size": 9.5,
                        "bold": True,
                        "color": f_color,
                    }
                ],
            }
        ],
    )


def set_speaker_notes(slide, text: str) -> None:
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = text


def _set_cell_margins(cell, lr: float = 0.09, tb: float = 0.05) -> None:
    cell.margin_left = Inches(lr)
    cell.margin_right = Inches(lr)
    cell.margin_top = Inches(tb)
    cell.margin_bottom = Inches(tb)


def _set_cell_border(cell, bottom_hex: str = "CBD5E1", sz_pt: float = 0.75) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        old = tcPr.find(f"{{{tcPr.nsmap['a']}}}{tag.split(':')[1]}")
        if old is not None:
            tcPr.remove(old)
    sz_emu = str(int(sz_pt * 12700))
    for side in ("lnL", "lnR", "lnT"):
        ln = OxmlElement(f"a:{side}")
        noFill = OxmlElement("a:noFill")
        ln.append(noFill)
        tcPr.append(ln)
    lnB = OxmlElement("a:lnB")
    lnB.set("w", sz_emu)
    solidFill = OxmlElement("a:solidFill")
    srgb = OxmlElement("a:srgbClr")
    srgb.set("val", bottom_hex)
    solidFill.append(srgb)
    lnB.append(solidFill)
    tcPr.append(lnB)


# ==============================================================================
# PEMBUAT MASING-MASING SLIDE (1..12)
# ==============================================================================
def build_slide_01_cover(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, DARK_BG)

    # Label konteks & judul utama di kiri
    add_textbox(
        slide,
        0.65,
        0.58,
        6.10,
        0.36,
        [
            {
                "space_after": 0,
                "runs": [
                    {
                        "text": "Tema 3 UAS KPT 2026",
                        "font": FONT_BODY,
                        "size": 12.5,
                        "bold": True,
                        "color": LIGHT_TEAL,
                    }
                ],
            }
        ],
    )
    add_textbox(
        slide,
        0.65,
        1.04,
        6.05,
        1.48,
        [
            {
                "space_after": 0,
                "line_spacing": 1.08,
                "runs": [
                    {
                        "text": "Distributed 3D Ray Tracing & Fractal Render Farm",
                        "font": FONT_DISPLAY,
                        "size": 33,
                        "bold": True,
                        "color": LIGHT_TEXT,
                    }
                ],
            }
        ],
    )
    add_textbox(
        slide,
        0.65,
        2.56,
        6.00,
        0.70,
        [
            {
                "space_after": 0,
                "line_spacing": 1.22,
                "runs": [
                    {
                        "text": "Matriks 4096×4096 | Hybrid MPI-Numba & Fault-Tolerant Cluster",
                        "font": FONT_BODY,
                        "size": 14,
                        "color": LIGHT_MUTED,
                    }
                ],
            }
        ],
    )

    add_rect(slide, 0.68, 3.36, 1.90, 0.045, fill_color=LIGHT_BLUE)

    # Kartu identitas kelompok
    add_card(
        slide,
        0.68,
        3.64,
        5.90,
        2.08,
        fill_color=DARK_SURFACE,
        border_color=DARK_BORDER,
        left_accent=LIGHT_TEAL,
    )
    author_paras = [
        {
            "space_after": 6,
            "runs": [{"text": "Tim Penyusun", "font": FONT_DISPLAY, "size": 13, "bold": True, "color": LIGHT_TEXT}],
        }
    ]
    for a in AUTHORS:
        author_paras.append(
            {
                "space_after": 5,
                "runs": [
                    {"text": f"{a['name']}  ", "font": FONT_BODY, "size": 12.5, "bold": True, "color": LIGHT_TEXT},
                    {"text": f"(NPM / NIM: {a['nim']})", "font": FONT_MONO, "size": 11, "color": LIGHT_MUTED},
                ],
            }
        )
    add_textbox(slide, 0.90, 3.78, 5.55, 1.85, author_paras)

    add_textbox(
        slide,
        0.65,
        5.92,
        6.00,
        0.95,
        [
            {
                "space_after": 2,
                "line_spacing": 1.25,
                "runs": [{"text": COURSE_LINE, "font": FONT_BODY, "size": 11.5, "color": LIGHT_MUTED}],
            }
        ],
    )

    # Hero Visual 4K di sebelah kanan + inset fraktal Mandelbulb
    add_card(
        slide,
        7.30,
        0.58,
        5.42,
        5.42,
        fill_color=DARK_SURFACE,
        border_color=DARK_BORDER,
    )
    add_picture_fit(
        slide,
        OUTPUTS_DIR / "showcase_raytrace_studio_4096x4096_preview.png",
        7.40,
        0.68,
        5.22,
        5.22,
    )
    add_card(
        slide,
        6.88,
        4.68,
        2.02,
        2.02,
        fill_color=DARK_BG,
        border_color=LIGHT_BLUE,
    )
    add_picture_fit(
        slide,
        OUTPUTS_DIR / "showcase_mandelbulb_3d_4096x4096_preview.png",
        6.96,
        4.76,
        1.86,
        1.86,
    )
    add_textbox(
        slide,
        9.02,
        6.16,
        3.70,
        0.60,
        [
            {
                "align": PP_ALIGN.RIGHT,
                "space_after": 1,
                "runs": [
                    {
                        "text": "Output aktual 4096×4096 piksel",
                        "font": FONT_BODY,
                        "size": 11.5,
                        "bold": True,
                        "color": LIGHT_TEXT,
                    }
                ],
            },
            {
                "align": PP_ALIGN.RIGHT,
                "space_after": 0,
                "runs": [
                    {
                        "text": "16,78 juta elemen | SHA-256 bit-identik",
                        "font": FONT_MONO,
                        "size": 10,
                        "color": LIGHT_TEAL,
                    }
                ],
            },
        ],
    )

    set_speaker_notes(
        slide,
        "Selamat pagi/siang Bapak Ir. Randi Rizal, Ph.D. dan rekan-rekan. Kami mempresentasikan proyek UAS "
        "Komputasi Paralel dan Terdistribusi berjudul Distributed 3D Ray Tracing & Fractal Render Farm, "
        "yang mengembangkan Tema 3 komputasi matriks 4096 kali 4096 menjadi klaster rendering terdistribusi. "
        "Total durasi paparan dan demo langsung sekitar 9 sampai 10 menit.",
    )


def build_slide_02_problem(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        2,
        "Dua tantangan matriks 4096×4096",
        "Beban tidak merata dan MPI standar fail-stop.",
    )

    # Kiri atas: Beban tidak seragam
    add_card(slide, 0.60, 1.44, 5.75, 2.58, top_accent=CORAL)
    add_textbox(
        slide,
        0.84,
        1.64,
        3.60,
        0.42,
        [{"space_after": 0, "runs": [{"text": "Beban antar area timpang", "font": FONT_DISPLAY, "size": 17, "bold": True, "color": INK}]}],
    )
    add_textbox(
        slide,
        4.45,
        1.54,
        1.68,
        0.58,
        [{"align": PP_ALIGN.RIGHT, "space_after": 0, "runs": [{"text": "3,78×", "font": FONT_DISPLAY, "size": 32, "bold": True, "color": CORAL}]}],
    )
    add_textbox(
        slide,
        0.84,
        2.24,
        5.28,
        1.60,
        [
            {
                "space_after": 10,
                "line_spacing": 1.18,
                "runs": [
                    {
                        "text": "Langit 9,92 ms vs kaca 37,52 ms.",
                        "font": FONT_BODY,
                        "size": 14,
                        "color": MUTED,
                    }
                ],
            },
            {
                "space_after": 0,
                "line_spacing": 1.18,
                "runs": [
                    {
                        "text": "Partisi statis picu worker idle.",
                        "font": FONT_BODY,
                        "size": 14,
                        "bold": True,
                        "color": INK,
                    }
                ],
            },
        ],
    )

    # Kiri bawah: Fail-stop MPI
    add_card(slide, 0.60, 4.24, 5.75, 2.56, top_accent=COBALT)
    add_textbox(
        slide,
        0.84,
        4.44,
        3.60,
        0.42,
        [{"space_after": 0, "runs": [{"text": "Keterbatasan MPI standar", "font": FONT_DISPLAY, "size": 17, "bold": True, "color": INK}]}],
    )
    add_textbox(
        slide,
        4.45,
        4.38,
        1.68,
        0.52,
        [{"align": PP_ALIGN.RIGHT, "space_after": 0, "runs": [{"text": "Fail-Stop", "font": FONT_DISPLAY, "size": 24, "bold": True, "color": COBALT}]}],
    )
    add_textbox(
        slide,
        0.84,
        5.04,
        5.28,
        1.60,
        [
            {
                "space_after": 10,
                "line_spacing": 1.18,
                "runs": [
                    {
                        "text": "mpi4py < 0,1 ms, tetapi fail-stop.",
                        "font": FONT_BODY,
                        "size": 14,
                        "color": MUTED,
                    }
                ],
            },
            {
                "space_after": 0,
                "line_spacing": 1.18,
                "runs": [
                    {
                        "text": "Solusi dual-mode HPC & REST.",
                        "font": FONT_BODY,
                        "size": 14,
                        "bold": True,
                        "color": INK,
                    }
                ],
            },
        ],
    )

    # Kanan: 4 sasaran rancangan
    add_card(slide, 6.60, 1.44, 6.13, 5.36, fill_color=CARD_BG, border_color=BORDER)
    add_textbox(
        slide,
        6.85,
        1.62,
        5.65,
        0.42,
        [{"space_after": 0, "runs": [{"text": "Sasaran rancangan", "font": FONT_DISPLAY, "size": 17, "bold": True, "color": INK}]}],
    )
    focus_items = [
        (COBALT, "Kernel Numba 4×4 & Halo", "Ray tracing & fraktal 3D."),
        (TEAL, "Spiral Dinamis", "Tile 128×128 LPT."),
        (CORAL, "Toleransi Kegagalan", "Heartbeat 1 s & SHA-256."),
        (AMBER, "Skala 16 Node", "Scaling & Prometheus."),
    ]
    y_cur = 2.16
    for col, heading, desc in focus_items:
        add_card(slide, 6.85, y_cur, 5.63, 1.06, fill_color=LIGHT_BG, border_color=BORDER_SOFT, left_accent=col)
        add_textbox(
            slide,
            7.06,
            y_cur + 0.14,
            5.30,
            0.82,
            [
                {"space_after": 3, "runs": [{"text": heading, "font": FONT_BODY, "size": 14, "bold": True, "color": INK}]},
                {"space_after": 0, "runs": [{"text": desc, "font": FONT_BODY, "size": 13, "color": MUTED}]},
            ],
        )
        y_cur += 1.16

    set_speaker_notes(
        slide,
        "Bagian ini menjelaskan dua persoalan teknis yang kami selesaikan. Pertama, beban komputasi per tile pada "
        "matriks 4096 kali 4096 sangat timpang, dari 9,92 ms di langit atas hingga 37,52 ms pada bola kaca tengah "
        "(rata-rata 15,77 ms dengan simpangan baku 4,87 ms). Jika dibagi rata secara statis, worker ringan menganggur lama. "
        "Kedua, MPI murni sangat cepat di bawah 0,1 ms per tile, tetapi langsung berhenti total jika ada satu node mati. "
        "Karena itu kami membuat arsitektur dua mode.",
    )


def build_slide_03_engines(prs: Presentation, bm: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        3,
        "Dua mesin komputasi Numba LLVM",
        "Eksekusi @njit(parallel=True) pada 8 worker.",
    )

    sc = bm["showcase_4k"]
    gallery = [
        (
            OUTPUTS_DIR / "showcase_raytrace_studio_4096x4096_preview.png",
            "Ray Tracing (2 SPP)",
            f"{fmt(sc[0]['total_time_sec'], 3)} s | {fmt(sc[0]['throughput_mpixels_per_sec'], 2)} Mpx/s",
        ),
        (
            OUTPUTS_DIR / "showcase_mandelbulb_3d_4096x4096_preview.png",
            "Mandelbulb + Halo",
            f"{fmt(sc[1]['total_time_sec'], 3)} s | {fmt(sc[1]['throughput_mpixels_per_sec'], 2)} Mpx/s",
        ),
        (
            OUTPUTS_DIR / "showcase_mandelbrot_cosmic_4096x4096_preview.png",
            "Mandelbrot + Filter",
            f"{fmt(sc[2]['total_time_sec'], 3)} s | {fmt(sc[2]['throughput_mpixels_per_sec'], 2)} Mpx/s",
        ),
    ]
    xs = [0.60, 4.74, 8.88]
    for gx, (img_p, name, stat) in zip(xs, gallery):
        add_card(slide, gx, 1.36, 3.85, 3.38, fill_color=CARD_BG, border_color=BORDER)
        add_picture_fit(slide, img_p, gx + 0.56, 1.44, 2.72, 2.72)
        add_textbox(
            slide,
            gx + 0.12,
            4.20,
            3.61,
            0.50,
            [
                {"align": PP_ALIGN.CENTER, "space_after": 1, "runs": [{"text": name, "font": FONT_BODY, "size": 12.5, "bold": True, "color": INK}]},
                {"align": PP_ALIGN.CENTER, "space_after": 0, "runs": [{"text": stat, "font": FONT_MONO, "size": 11, "color": TEAL}]},
            ],
        )

    # Spesifikasi ringkas dua kernel
    add_card(slide, 0.60, 4.88, 5.95, 1.92, top_accent=COBALT)
    add_textbox(
        slide,
        0.84,
        5.04,
        5.48,
        1.64,
        [
            {"space_after": 8, "runs": [{"text": "3D Ray Tracing Engine", "font": FONT_DISPLAY, "size": 16, "bold": True, "color": INK}]},
            {"space_after": 5, "runs": [{"text": "Matriks 4×4, stack 24 slot", "font": FONT_BODY, "size": 14, "color": MUTED}]},
            {"space_after": 5, "runs": [{"text": "Fresnel IOR 1,52, ACES", "font": FONT_BODY, "size": 14, "color": INK}]},
            {"space_after": 0, "runs": [{"text": "math4x4.py, raytracer.py", "font": FONT_MONO, "size": 11.5, "color": COBALT}]},
        ],
    )

    add_card(slide, 6.78, 4.88, 5.95, 1.92, top_accent=TEAL)
    add_textbox(
        slide,
        7.02,
        5.04,
        5.48,
        1.64,
        [
            {"space_after": 8, "runs": [{"text": "Mandelbulb & Mandelbrot", "font": FONT_DISPLAY, "size": 16, "bold": True, "color": INK}]},
            {"space_after": 5, "runs": [{"text": "DE pangkat-8, 480 iterasi", "font": FONT_BODY, "size": 14, "color": MUTED}]},
            {"space_after": 5, "runs": [{"text": "Filter 3×3/5×5 & halo 2 px", "font": FONT_BODY, "size": 14, "color": INK}]},
            {"space_after": 0, "runs": [{"text": "fractal.py (bebas sambungan)", "font": FONT_MONO, "size": 11.5, "color": TEAL}]},
        ],
    )

    set_speaker_notes(
        slide,
        "Kami menyediakan dua mesin komputasi paralel terakselerasi Numba LLVM. Pertama, 3D Ray Tracing dengan "
        "matriks kamera 4 kali 4, pantulan cermin, dan pembiasan kaca Fresnel Snell. Kedua, fraktal 3D Mandelbulb "
        "dan Mandelbrot dengan pasca-pemrosesan konvolusi matriks 3 kali 3 Sharpen dan 5 kali 5 Bloom. Agar batas "
        "antar tile tidak bergaris, tiap worker merender padding halo 2 piksel sebelum konvolusi. Keempat gambar "
        "4K ini selesai dalam hitungan detik pada 8 worker MPI.",
    )


def build_slide_04_architecture(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        4,
        "Arsitektur hibrida lima komponen",
        "Pemetaan Bagian B ke klaster Python, MPI, dan Docker.",
    )

    # Kiri: Diagram Arsitektur lebih besar
    add_card(slide, 0.60, 1.38, 8.32, 5.44, fill_color=CARD_BG, border_color=BORDER)
    add_picture_fit(slide, FIGURES_DIR / "architecture_diagram.png", 0.68, 1.46, 8.16, 5.28)

    # Kanan: 5 kartu super ringkas
    comps = [
        (COBALT, "Master / Coordinator", "Antrean spiral & re-queue", "src/cluster/master.py"),
        (TEAL, "Worker Nodes (2 sampai 16)", "Kernel Numba 4×4 & Halo", "src/cluster/worker.py"),
        (COBALT, "Dual Communication", "mpi4py biner + FastAPI WS", "src/mpi_engine/ & master"),
        (MUTED, "Shared Storage", "Atomic .npy & hasil 4K PNG", "src/common/storage.py"),
        (AMBER, "Monitoring (Bonus +5%)", "Prometheus, Grafana, cAdvisor", "docker/prometheus.yml"),
    ]
    y_cur = 1.38
    for col, title_c, desc_c, mod_c in comps:
        add_card(slide, 9.10, y_cur, 3.63, 0.99, fill_color=CARD_BG, border_color=BORDER, left_accent=col)
        add_textbox(
            slide,
            9.26,
            y_cur + 0.08,
            3.38,
            0.84,
            [
                {"space_after": 2, "runs": [{"text": title_c, "font": FONT_BODY, "size": 13, "bold": True, "color": INK}]},
                {"space_after": 2, "runs": [{"text": desc_c, "font": FONT_BODY, "size": 12, "color": MUTED}]},
                {"space_after": 0, "runs": [{"text": mod_c, "font": FONT_MONO, "size": 10.5, "color": col}]},
            ],
        )
        y_cur += 1.11

    set_speaker_notes(
        slide,
        "Secara struktural, sistem memenuhi kelima komponen wajib dari ketentuan UAS. Master mengelola antrean "
        "dinamis dan deteksi kegagalan. Worker mengeksekusi kernel Numba secara paralel. Lapisan komunikasi bekerja "
        "ganda lewat MPI dan REST plus WebSocket. Penyimpanan bersama menjaga checkpoint tile atomik dalam format "
        "numpy agar pekerjaan yang sudah beres tidak hilang saat node mati. Terakhir, modul monitoring mengekspor "
        "metrik ke Prometheus, Grafana, dan cAdvisor.",
    )


def build_slide_05_comm_scheduling(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        5,
        "Dual Communication Layer & antrean spiral",
        "Benchmark HPC vs klaster tahan kegagalan.",
    )

    # Mode 1
    add_card(slide, 0.60, 1.42, 5.95, 3.82, top_accent=TEAL)
    add_textbox(
        slide,
        0.86,
        1.64,
        5.46,
        3.40,
        [
            {"space_after": 6, "runs": [{"text": "Mode 1 (HPC mpi4py)", "font": FONT_DISPLAY, "size": 19, "bold": True, "color": INK}]},
            {"space_after": 14, "runs": [{"text": "0,084 ms/tile", "font": FONT_DISPLAY, "size": 28, "bold": True, "color": TEAL}]},
            {"space_after": 10, "runs": [{"text": "bcast & MPI.Wtime()", "font": FONT_BODY, "size": 14.5, "color": INK}]},
            {"space_after": 10, "runs": [{"text": "Send/Recv uint8 zero-copy", "font": FONT_BODY, "size": 14.5, "color": MUTED}]},
            {"space_after": 0, "runs": [{"text": "1 thread/rank", "font": FONT_BODY, "size": 14.5, "color": MUTED}]},
        ],
    )

    # Mode 2
    add_card(slide, 6.78, 1.42, 5.95, 3.82, top_accent=COBALT)
    add_textbox(
        slide,
        7.04,
        1.64,
        5.46,
        3.40,
        [
            {"space_after": 6, "runs": [{"text": "Mode 2 (REST + WS)", "font": FONT_DISPLAY, "size": 19, "bold": True, "color": INK}]},
            {"space_after": 14, "runs": [{"text": "Heartbeat 1 s, /ws", "font": FONT_DISPLAY, "size": 28, "bold": True, "color": COBALT}]},
            {"space_after": 10, "runs": [{"text": "Telemetri psutil & WebSocket", "font": FONT_BODY, "size": 14.5, "color": INK}]},
            {"space_after": 10, "runs": [{"text": "Checkpoint .npy atomik", "font": FONT_BODY, "size": 14.5, "color": MUTED}]},
            {"space_after": 0, "runs": [{"text": "Timeout 2,5 s & /crash", "font": FONT_BODY, "size": 14.5, "color": CORAL, "bold": True}]},
        ],
    )

    # Bottom strip: Spiral Scheduling
    add_card(slide, 0.60, 5.44, 12.13, 1.38, fill_color=CARD_BG, border_color=BORDER, left_accent=COBALT)
    add_textbox(
        slide,
        0.86,
        5.58,
        11.62,
        1.10,
        [
            {"space_after": 6, "runs": [{"text": "Spiral Center-Outward (LPT)", "font": FONT_DISPLAY, "size": 16, "bold": True, "color": INK}]},
            {
                "space_after": 0,
                "runs": [
                    {
                        "text": "1.024 tile dikerjakan dari pusat keluar agar selesai serempak.",
                        "font": FONT_BODY,
                        "size": 14,
                        "color": MUTED,
                    }
                ],
            },
        ],
    )

    set_speaker_notes(
        slide,
        "Slide ini membandingkan dua lapisan komunikasi yang kami bangun. Mode 1 memakai mpi4py dengan pengiriman "
        "biner zero-copy sehingga latensi turun di bawah 0,1 ms per tile. Mode 2 memakai FastAPI REST dan WebSocket "
        "agar klaster tetap berjalan walau ada worker mati mendadak lewat endpoint crash. Di bagian bawah, alih-alih "
        "urutan baris dari atas ke bawah, kami memakai antrean spiral dari pusat keluar supaya tile terberat "
        "dikerjakan duluan sesuai prinsip Longest Processing Time First.",
    )


def build_slide_06_live_demo(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        6,
        "Live Workstation untuk demo klaster",
        "Pantau kanvas 4K, komparasi node, dan uji kegagalan langsung di browser.",
        dark=True,
    )

    # Screenshot 1440x903 diperbesar di kiri
    add_card(slide, 0.60, 1.38, 8.62, 5.44, fill_color=DARK_SURFACE, border_color=DARK_BORDER)
    add_picture_fit(slide, FIGURES_DIR / "live_dashboard_screenshot.png", 0.68, 1.46, 8.46, 5.28)

    # Alur demo ringkas di kanan
    steps = [
        (LIGHT_TEAL, "Live Canvas 4K", "Progres tile per warna ID worker."),
        (LIGHT_BLUE, "Compare 1 vs N", "Rasio speedup langsung di UI."),
        (CORAL, "Chaos Kill Button", "Picu exit 137 & RE-QUEUE!"),
        (AMBER, "Monitoring Stack", "Metrik /metrics, Prometheus, Grafana."),
    ]
    y_cur = 1.38
    for col, st_title, st_desc in steps:
        add_card(slide, 9.40, y_cur, 3.33, 1.22, fill_color=DARK_SURFACE, border_color=DARK_BORDER, left_accent=col)
        add_textbox(
            slide,
            9.58,
            y_cur + 0.16,
            3.04,
            0.92,
            [
                {"space_after": 5, "runs": [{"text": st_title, "font": FONT_DISPLAY, "size": 15, "bold": True, "color": LIGHT_TEXT}]},
                {"space_after": 0, "line_spacing": 1.15, "runs": [{"text": st_desc, "font": FONT_BODY, "size": 12.5, "color": LIGHT_MUTED}]},
            ],
        )
        y_cur += 1.40

    set_speaker_notes(
        slide,
        "Ini tampilan antarmuka Live Workstation yang akan kami demokan langsung di browser. Pada sisi kiri ada "
        "konfigurasi scene, ukuran matriks 4K, dan ringkasan hash SHA-256. Di tengah ada viewport kanvas 4K "
        "yang melukis tiap blok piksel secara progresif sesuai warna masing-masing worker. Di sebelah kanan ada "
        "daftar node beserta tombol Kill untuk menyimulasikan kegagalan node di tengah proses.",
    )


def build_slide_07_strong_scaling(prs: Presentation, bm: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        7,
        "Strong scaling 6,65× di 8 node dan 7,36× di 16 node",
        "Matriks tetap 4096×4096 (1 SPP) Mode 1 MPI pada Intel Core i7-13620H.",
    )

    s_list = bm["strong_scaling"]
    kpis = [
        (COBALT, f"{fmt(s_list[0]['total_time_sec'], 3)} s ke {fmt(s_list[4]['total_time_sec'], 3)} s", "Waktu P=1 ke P=16"),
        (TEAL, f"{fmt(s_list[3]['speedup'], 2)}× (P=8)", f"Efisiensi {fmt(s_list[3]['efficiency_pct'], 1)}% | {fmt(s_list[3]['throughput_tiles_per_sec'], 1)} t/s"),
        (COBALT, f"{fmt(s_list[4]['speedup'], 2)}× (P=16)", f"Puncak {fmt(s_list[4]['throughput_mpixels_per_sec'], 2)} Mpx/s"),
        (AMBER, f"f = {fmt(bm['amdahl_fitted_serial_fraction']*100, 2)}%", f"Prediksi Amdahl {fmt(s_list[4]['amdahl_predicted_speedup'], 2)}×"),
    ]
    kx = 0.60
    for col, big, sub in kpis:
        add_card(slide, kx, 1.36, 2.88, 1.06, top_accent=col)
        add_textbox(
            slide,
            kx + 0.14,
            1.48,
            2.60,
            0.86,
            [
                {"space_after": 3, "runs": [{"text": big, "font": FONT_DISPLAY, "size": 20, "bold": True, "color": INK}]},
                {"space_after": 0, "runs": [{"text": sub, "font": FONT_BODY, "size": 12, "color": MUTED}]},
            ],
        )
        kx += 3.08

    # Dua grafik besar berdampingan tanpa caption berulang
    add_card(slide, 0.60, 2.58, 5.95, 4.26)
    add_picture_fit(slide, CHARTS_DIR / "01_execution_time_vs_processors.png", 0.70, 2.68, 5.75, 4.06)

    add_card(slide, 6.78, 2.58, 5.95, 4.26)
    add_picture_fit(slide, CHARTS_DIR / "02_speedup_amdahl_comparison.png", 6.88, 2.68, 5.75, 4.06)

    set_speaker_notes(
        slide,
        "Masuk ke evaluasi kuantitatif. Pada pengujian Strong Scaling dengan ukuran matriks tetap 4096 kali 4096, "
        "waktu turun dari 16,147 detik secara sekuensial menjadi 2,428 detik di 8 worker dan 2,194 detik di 16 worker. "
        "Pada 8 worker kami mencatat speedup 6,65 kali dengan efisiensi 83,1 persen. Pencocokan regresi Hukum Amdahl "
        "menunjukkan fraksi serial efektif sebesar 6,70 persen, dengan garis kurva empiris yang selaras dengan "
        "batas 10 inti fisik CPU.",
    )


def build_slide_08_efficiency_weak(prs: Presentation, bm: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        8,
        "Efisiensi paralel dan Weak Scaling Gustafson",
        "Beban 1024×1024/worker menjaga waktu konstan hingga 8,00 Mpx/s.",
    )

    # Dua grafik lebih besar di atas
    add_card(slide, 0.60, 1.36, 5.38, 4.18)
    add_picture_fit(slide, CHARTS_DIR / "03_efficiency_vs_processors.png", 0.70, 1.44, 5.18, 4.02)

    add_card(slide, 6.16, 1.36, 6.57, 4.18)
    add_picture_fit(slide, CHARTS_DIR / "04_strong_vs_weak_scaling.png", 6.24, 1.44, 6.41, 4.02)

    w_list = bm["weak_scaling"]
    notes_cards = [
        (TEAL, "112,0% di P = 2", "Efek super-linear cache L2/L3 & 6 P-Core."),
        (CORAL, "46,0% di P = 16", "Saturasi unit AVX di atas 10 inti fisik."),
        (COBALT, f"{fmt(w_list[1]['total_time_sec'], 3)} s Weak (P = 2)", f"Efisiensi weak 99,5%, puncak {fmt(w_list[4]['throughput_mpixels_per_sec'], 2)} Mpx/s."),
    ]
    cx = 0.60
    for col, c_title, c_body in notes_cards:
        add_card(slide, cx, 5.70, 3.90, 1.14, top_accent=col)
        add_textbox(
            slide,
            cx + 0.16,
            5.82,
            3.58,
            0.94,
            [
                {"space_after": 4, "runs": [{"text": c_title, "font": FONT_DISPLAY, "size": 15, "bold": True, "color": INK}]},
                {"space_after": 0, "line_spacing": 1.15, "runs": [{"text": c_body, "font": FONT_BODY, "size": 12.5, "color": MUTED}]},
            ],
        )
        cx += 4.11

    set_speaker_notes(
        slide,
        "Pada grafik efisiensi kiri terlihat nilai 112 persen di P sama dengan 2 akibat pemanfaatan cache L2/L3 dan "
        "P-Core, lalu turun ke 46 persen di P sama dengan 16 karena prosesor hanya memiliki 10 inti fisik sehingga "
        "hyper-threading berbagi unit AVX yang sama. Pada grafik Weak Scaling kanan, beban tiap worker dipertahankan "
        "1024 kali 1024 piksel: waktu di P sama dengan 2 bertahan di 0,780 detik dengan efisiensi weak 99,5 persen, "
        "dan throughput total tetap naik hingga 8,00 megapiksel per detik.",
    )


def build_slide_09_bottleneck(prs: Presentation, bm: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        9,
        "Tile 128×128 dan Dynamic Queue tekan imbalance 56×",
        "Analisis granularity, penjadwalan, dan latensi MPI vs REST (P = 8).",
    )

    add_card(slide, 0.60, 1.36, 6.08, 4.18)
    add_picture_fit(slide, CHARTS_DIR / "05_tile_granularity_bottleneck.png", 0.68, 1.44, 5.92, 4.02)

    add_card(slide, 6.84, 1.36, 5.89, 4.18)
    add_picture_fit(slide, CHARTS_DIR / "06_mpi_vs_rest_protocol.png", 6.92, 1.44, 5.73, 4.02)

    tg = bm["tile_granularity"]
    pr = bm["protocol_comparison"]
    st = bm["static_vs_dynamic"]["static"]
    dyn = bm["static_vs_dynamic"]["dynamic"]

    cards = [
        (TEAL, "Tile 128×128 Sweet Spot", f"Latensi {fmt(tg[1]['avg_comm_latency_ms'], 3)} ms | overhead {fmt(tg[1]['comm_overhead_pct'], 2)}%."),
        (COBALT, "56× Lebih Merata", f"Imbalance turun dari {fmt(st['load_imbalance_pct'], 2)}% ke {fmt(dyn['load_imbalance_pct'], 2)}%."),
        (AMBER, "MPI vs REST (P = 8)", f"{fmt(pr[1]['mpi_avg_latency_ms'], 3)} ms vs {fmt(pr[1]['rest_avg_latency_ms'], 2)} ms ({fmt(pr[1]['rest_overhead_ratio'], 2)}×)."),
    ]
    cx = 0.60
    for col, c_title, c_body in cards:
        add_card(slide, cx, 5.70, 3.90, 1.14, top_accent=col)
        add_textbox(
            slide,
            cx + 0.16,
            5.82,
            3.58,
            0.94,
            [
                {"space_after": 4, "runs": [{"text": c_title, "font": FONT_DISPLAY, "size": 15, "bold": True, "color": INK}]},
                {"space_after": 0, "line_spacing": 1.15, "runs": [{"text": c_body, "font": FONT_BODY, "size": 12.5, "color": MUTED}]},
            ],
        )
        cx += 4.11

    set_speaker_notes(
        slide,
        "Slide kesembilan membahas analisis bottleneck komunikasi. Grafik kiri membuktikan trade-off klasik ukuran "
        "tile: 32 kali 32 menghasilkan 16 ribu pesan dengan overhead komunikasi tertinggi 1,45 persen, sedangkan 512 "
        "kali 512 memicu load imbalance 3,73 persen. Ukuran 128 kali 128 menjadi sweet spot dengan latensi rata-rata "
        "0,108 ms. Di sisi kanan grafik yang sama, penjadwalan dinamis menekan imbalance 56 kali lebih rendah "
        "dibanding statis. Terakhir, grafik kanan membandingkan protokol biner MPI yang berlatensi 0,084 ms "
        "melawan REST plus Base64 yang butuh 2,33 ms per tile.",
    )


def build_slide_10_fault_tolerance(prs: Presentation, bm: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        10,
        "Pemulihan kegagalan node dalam 2,7 detik",
        "Injeksi SIGKILL worker-2 di progres 40,62% (4096×4096, 2 SPP, 4 worker).",
    )

    # Banner alur 5 tahap di atas
    add_card(slide, 0.60, 1.36, 12.13, 1.84)
    add_picture_fit(slide, FIGURES_DIR / "fault_tolerance_flow.png", 0.75, 1.42, 11.83, 1.72)

    # Grafik 07 di kiri bawah
    add_card(slide, 0.60, 3.34, 7.65, 3.50)
    add_picture_fit(slide, CHARTS_DIR / "07_fault_tolerance_analysis.png", 0.72, 3.44, 7.41, 3.30)

    # Grid KPI 2x2 + band verifikasi SHA-256 di kanan bawah
    ft = bm["fault_tolerance"]
    cw = ft["clean_worker_tiles"]
    fw = ft["fault_worker_tiles"]
    kpi_grid = [
        (8.43, 3.34, AMBER, f"{fmt(ft['detection_time_sec'], 3)} s", "Deteksi timeout", INK),
        (10.67, 3.34, COBALT, f"{round(ft['tile_reassignment_sec'] * 1000)} ms", "Takeover tile #421", INK),
        (8.43, 4.66, CORAL, f"+{fmt(ft['time_penalty_pct'], 2)}%", f"{fmt(ft['fault_time_sec'], 3)} vs {fmt(ft['clean_time_sec'], 3)} s", CORAL),
        (10.67, 4.66, TEAL, "100%", "1.024 / 1.024 tile", TEAL),
    ]
    for kx, ky, col, big, sub, big_col in kpi_grid:
        add_card(slide, kx, ky, 2.06, 1.18, top_accent=col)
        add_textbox(
            slide,
            kx + 0.14,
            ky + 0.14,
            1.78,
            0.94,
            [
                {"space_after": 4, "runs": [{"text": big, "font": FONT_DISPLAY, "size": 24, "bold": True, "color": big_col}]},
                {"space_after": 0, "runs": [{"text": sub, "font": FONT_BODY, "size": 12, "color": MUTED}]},
            ],
        )

    add_card(slide, 8.43, 5.98, 4.30, 0.86, fill_color=TEAL_SOFT, border_color=BORDER, left_accent=TEAL)
    add_textbox(
        slide,
        8.65,
        6.08,
        3.90,
        0.68,
        [
            {"space_after": 3, "runs": [{"text": "Hash SHA-256 bit-identik", "font": FONT_DISPLAY, "size": 13.5, "bold": True, "color": TEAL}]},
            {"space_after": 0, "runs": [{"text": f"{ft['clean_sha256'][:16]}...", "font": FONT_MONO, "size": 11.5, "color": INK}]},
        ],
    )

    set_speaker_notes(
        slide,
        f"Untuk menguji fault tolerance secara otentik, pada klaster 4 worker (normal {fmt(ft['clean_time_sec'], 3)} s: "
        f"{cw['worker-1']}/{cw['worker-2']}/{cw['worker-3']}/{cw['worker-4']} tile) yang merender matriks 4K dua "
        f"sample per pixel, worker-2 kami matikan paksa di progres 40,62 persen. Tiga worker lain terus bekerja "
        f"(distribusi akhir w1:{fw['worker-1']}, w2:{fw['worker-2']}, w3:{fw['worker-3']}, w4:{fw['worker-4']}). "
        f"Setelah {fmt(ft['detection_time_sec'], 3)} detik tanpa heartbeat, Master menandai worker-2 mati, mengembalikan "
        f"tile nomor 421 ke antrean depan, dan dalam 1 milidetik langsung diambil alih oleh worker-1. Total waktu "
        f"menjadi {fmt(ft['fault_time_sec'], 3)} s (penalti {fmt(ft['time_penalty_pct'], 2)} persen), dan hash SHA-256 "
        f"{ft['clean_sha256']} terbukti 100 persen identik bit demi bit.",
    )


def build_slide_11_scorecard(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        11,
        "Rekap parameter uji UAS dan verifikasi",
        "Enam metrik wajib Bagian F plus bonus monitoring terpenuhi.",
    )

    rows_data = [
        ["Parameter Uji", "Metode / Skala", "Capaian Terukur", "Status"],
        ["1. Speedup Ratio", "4096×4096 Mode 1 MPI", "6,65× (P=8) | 7,36× (P=16)", "Terpenuhi"],
        ["2. Efficiency", "S / P (10 inti fisik)", "83,1% (P=8) | 46,0% (P=16)", "Terpenuhi"],
        ["3. Throughput", "Tile & piksel per detik", "466,6 t/s | 8,00 Mpx/s Weak", "Terpenuhi"],
        ["4. Latency", "Rata-rata tile 128×128", "0,084 ms MPI vs 2,33 ms REST", "Terpenuhi"],
        ["5. Fault Tolerance", "Kill worker-2 di 40,62%", "Deteksi 2,694 s | 100% SHA-256", "Terpenuhi"],
        ["6. Scalability", "Strong & Weak (P = 1..16)", "Teruji otomatis 5 skala", "Terpenuhi"],
        ["Bonus (+5%)", "Kontainer & monitoring", "Docker + Prometheus + Grafana", "Terpenuhi"],
    ]

    tbl_shape = slide.shapes.add_table(len(rows_data), 4, Inches(0.60), Inches(1.40), Inches(12.13), Inches(4.46))
    tbl = tbl_shape.table
    col_widths = [2.25, 3.25, 5.38, 1.25]
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    for ri, rvals in enumerate(rows_data):
        is_hdr = ri == 0
        for ci, val in enumerate(rvals):
            cell = tbl.cell(ri, ci)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            _set_cell_margins(cell, lr=0.12, tb=0.05)
            cell.fill.solid()
            if is_hdr:
                cell.fill.fore_color.rgb = INK
            elif ri % 2 == 1:
                cell.fill.fore_color.rgb = CARD_BG
            else:
                cell.fill.fore_color.rgb = LIGHT_BG
            _set_cell_border(cell, bottom_hex="0F172A" if ri == len(rows_data) - 1 else "CBD5E1", sz_pt=1.0 if is_hdr else 0.75)

            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if ci == 3 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.name = FONT_BODY
            r.font.size = Pt(12.5 if is_hdr else 12)
            r.font.bold = is_hdr or ci in (0, 3)
            if is_hdr:
                r.font.color.rgb = LIGHT_TEXT
            elif ci == 3:
                r.font.color.rgb = TEAL
            else:
                r.font.color.rgb = INK if ci == 0 else MUTED

    add_card(slide, 0.60, 6.04, 12.13, 0.78, fill_color=TEAL_SOFT, border_color=BORDER, left_accent=TEAL)
    add_textbox(
        slide,
        0.84,
        6.16,
        11.65,
        0.54,
        [
            {
                "space_after": 0,
                "runs": [
                    {
                        "text": "6 / 6 lulus uji pytest (tests/test_system.py) dalam 1,73 detik (matriks 4×4, halo, checkpoint, re-queue).",
                        "font": FONT_DISPLAY,
                        "size": 14,
                        "bold": True,
                        "color": TEAL,
                    }
                ],
            }
        ],
        anchor=MSO_ANCHOR.MIDDLE,
    )

    set_speaker_notes(
        slide,
        "Tabel ini merangkum pencapaian seluruh enam parameter evaluasi wajib pada Bagian F soal UAS ditambah komponen "
        "bonus monitoring Docker. Seluruh parameter mulai dari Speedup, Efficiency, Throughput, Latency, Fault "
        "Tolerance, hingga Scalability 2 sampai 16 node telah diuji secara terotomasi, serta diperkuat oleh 6 unit "
        "dan integration test pada pytest yang lulus penuh.",
    )


def build_slide_12_closing(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_and_footer(
        slide,
        12,
        "Kesimpulan, batasan, dan pengembangan",
        "Ringkasan riset dan arah klaster.",
    )

    # Kiri: 4 poin capaian ringkas (detail naratif lengkap di Speaker Notes)
    achievements = [
        (COBALT, "7,36× Speedup", "Amdahl f = 6,70% | 8,00 Mpx/s."),
        (TEAL, "56× Lebih Merata", "Tile 128×128, imbalance 0,31%."),
        (COBALT, "Dual Layer Efektif", "MPI 0,084 ms; REST tahan crash."),
        (TEAL, "Pemulihan 100%", "Deteksi 2,694 s, SHA-256 identik."),
    ]
    y_cur = 1.38
    for col, title_a, desc_a in achievements:
        add_card(slide, 0.60, y_cur, 6.45, 1.24, fill_color=CARD_BG, border_color=BORDER, left_accent=col)
        add_textbox(
            slide,
            0.84,
            y_cur + 0.18,
            6.05,
            0.90,
            [
                {"space_after": 4, "runs": [{"text": title_a, "font": FONT_DISPLAY, "size": 16, "bold": True, "color": INK}]},
                {"space_after": 0, "runs": [{"text": desc_a, "font": FONT_BODY, "size": 14, "color": MUTED}]},
            ],
        )
        y_cur += 1.39

    # Kanan: Batasan + Pengembangan + Penutup
    add_card(slide, 7.25, 1.38, 5.48, 2.16, top_accent=AMBER)
    add_textbox(
        slide,
        7.48,
        1.56,
        5.04,
        1.84,
        [
            {"space_after": 8, "runs": [{"text": "Batasan", "font": FONT_DISPLAY, "size": 16, "bold": True, "color": INK}]},
            {"space_after": 8, "runs": [{"text": "Satu host fisik (10 inti).", "font": FONT_BODY, "size": 14, "color": MUTED}]},
            {"space_after": 0, "runs": [{"text": "Auto-link uid Prometheus Grafana.", "font": FONT_BODY, "size": 14, "color": MUTED}]},
        ],
    )

    add_card(slide, 7.25, 3.70, 5.48, 2.28, top_accent=COBALT)
    add_textbox(
        slide,
        7.48,
        3.88,
        5.04,
        1.96,
        [
            {"space_after": 8, "runs": [{"text": "Pengembangan", "font": FONT_DISPLAY, "size": 16, "bold": True, "color": INK}]},
            {"space_after": 7, "runs": [{"text": "Klaster multi-host Kubernetes.", "font": FONT_BODY, "size": 14, "color": MUTED}]},
            {"space_after": 7, "runs": [{"text": "REST ke gRPC biner.", "font": FONT_BODY, "size": 14, "color": MUTED}]},
            {"space_after": 0, "runs": [{"text": "Numba CUDA render 8K.", "font": FONT_BODY, "size": 14, "color": MUTED}]},
        ],
    )

    add_card(slide, 7.25, 6.15, 5.48, 0.64, fill_color=DARK_BG, border_color=DARK_BORDER)
    add_textbox(
        slide,
        7.40,
        6.23,
        5.18,
        0.48,
        [
            {
                "align": PP_ALIGN.CENTER,
                "space_after": 0,
                "runs": [{"text": "Terima kasih. Sesi demo & tanya jawab.", "font": FONT_BODY, "size": 13.5, "bold": True, "color": LIGHT_TEXT}],
            }
        ],
        anchor=MSO_ANCHOR.MIDDLE,
    )

    set_speaker_notes(
        slide,
        "Sebagai penutup, sistem Distributed 3D Ray Tracing & Fractal Render Farm berhasil dibangun lengkap dengan "
        "lima komponen wajib dan dua mesin Numba LLVM pada matriks 4096 kali 4096. Mode 1 MPI mencapai speedup "
        "6,65 kali di P=8 dan 7,36 kali di P=16, selaras Hukum Amdahl dengan fraksi serial 6,70 persen, sementara "
        "Weak Scaling menaikkan throughput ke 8,00 Mpx/s. Tile 128 kali 128 dan Dynamic Spiral Queue menekan imbalance "
        "56 kali lebih rendah dibanding partisi statis. Pada uji injeksi kegagalan di 40,62 persen, Master "
        "mendeteksi timeout 2,694 detik, takeover 1 ms, dan hasil SHA-256 terbukti 100 persen identik. Selanjutnya "
        "kami demokan klaster langsung di browser dan sesi tanya jawab.",
    )


# ==============================================================================
# AUDIT OTOMATIS KUALITAS & KEAMANAN LAYOUT
# ==============================================================================
def audit_presentation(pptx_path: Path) -> None:
    prs = Presentation(str(pptx_path))
    assert len(prs.slides) == TOTAL_SLIDES, f"Jumlah slide harus {TOTAL_SLIDES}, ditemukan {len(prs.slides)}"

    forbidden_chars = ["\u2014", "\u2013", "\u2192", "--"]  # em dash, en dash, arrow, double hyphen
    stale_tokens = ["0,779", "0,107"]
    non_table_counts: list[int] = []

    for s_idx, slide in enumerate(prs.slides, start=1):
        notes = slide.notes_slide.notes_text_frame.text.strip()
        assert len(notes) > 40, f"Slide {s_idx} tidak memiliki speaker notes yang memadai"
        for fc in forbidden_chars:
            assert fc not in notes, f"Karakter terlarang {fc!r} ditemukan di speaker notes slide {s_idx}"

        slide_words = 0
        has_table = False
        page_tag = f"{s_idx} / {TOTAL_SLIDES}"

        for shp in slide.shapes:
            left_in = shp.left / 914400.0
            top_in = shp.top / 914400.0
            right_in = (shp.left + shp.width) / 914400.0
            bot_in = (shp.top + shp.height) / 914400.0
            assert left_in >= -0.02 and top_in >= -0.02, f"Slide {s_idx} shape keluar batas kiri/atas: ({left_in:.2f}, {top_in:.2f})"
            assert right_in <= SLIDE_W + 0.05 and bot_in <= SLIDE_H + 0.05, (
                f"Slide {s_idx} shape keluar kanvas: ({right_in:.2f}, {bot_in:.2f})"
            )
            if shp.has_text_frame:
                txt = shp.text_frame.text.strip()
                for fc in forbidden_chars:
                    assert fc not in txt, f"Karakter terlarang {fc!r} di teks slide {s_idx}: {txt!r}"
                for st in stale_tokens:
                    assert st not in txt, f"Angka lama {st!r} di teks slide {s_idx}: {txt!r}"
                if txt and txt != page_tag:
                    slide_words += len(txt.split())
            if shp.has_table:
                has_table = True
                for row in shp.table.rows:
                    for cell in row.cells:
                        txt = cell.text.strip()
                        for fc in forbidden_chars:
                            assert fc not in txt, f"Karakter terlarang {fc!r} di tabel slide {s_idx}: {txt!r}"
                        for st in stale_tokens:
                            assert st not in txt, f"Angka lama {st!r} di tabel slide {s_idx}: {txt!r}"
                        if txt:
                            slide_words += len(txt.split())

        if not has_table:
            non_table_counts.append(slide_words)
        print(f"  Slide {s_idx:2d}: {slide_words:3d} words" + (" (table)" if has_table else ""))

    avg_words = sum(non_table_counts) / len(non_table_counts)
    print(f"  Avg non-table words/slide: {avg_words:.1f}")
    assert avg_words <= 65.0, f"Rata-rata kata non-tabel ({avg_words:.1f}) masih melebihi batas 65 kata/slide"


def main() -> None:
    ensure_true_pngs()
    with BENCHMARK_JSON.open("r", encoding="utf-8") as fh:
        bm = json.load(fh)

    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)

    build_slide_01_cover(prs)
    build_slide_02_problem(prs)
    build_slide_03_engines(prs, bm)
    build_slide_04_architecture(prs)
    build_slide_05_comm_scheduling(prs)
    build_slide_06_live_demo(prs)
    build_slide_07_strong_scaling(prs, bm)
    build_slide_08_efficiency_weak(prs, bm)
    build_slide_09_bottleneck(prs, bm)
    build_slide_10_fault_tolerance(prs, bm)
    build_slide_11_scorecard(prs)
    build_slide_12_closing(prs)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    audit_presentation(OUT_PPTX)
    print(f"Saved and audited: {OUT_PPTX} ({OUT_PPTX.stat().st_size} bytes, {len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
