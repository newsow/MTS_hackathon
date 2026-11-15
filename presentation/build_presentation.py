#!/usr/bin/env python3
"""Build editable slides, a vector PDF and previews from the same PowerPoint objects.

Run: PYTHONPATH=/tmp/mts-presentation-deps python presentation/build_presentation.py
Dependencies: python-pptx, pymupdf, Pillow. No model loading or network calls.
The PDF is our deterministic drawing of the PPTX shapes, not an Office export.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from copy import deepcopy
from pathlib import Path

import pymupdf as fitz
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE as SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
from pptx.opc.constants import CONTENT_TYPE as CT, RELATIONSHIP_TYPE as RT
from pptx.opc.packuri import PackURI
from pptx.parts.slide import SlideLayoutPart
from pptx.oxml.xmlchemy import OxmlElement
from pptx.oxml.ns import qn

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "deck_config.json").read_text())
TEMPLATE = HERE / "MTS_hackathon_editable.pptx"
STEM = "CompactFactExtraction_Умственно_усталые"
OUT = HERE / STEM
PREVIEW = HERE / "preview"
PREVIEW.mkdir(exist_ok=True)
RED, BLACK, WHITE = "FF0032", "171717", "FFFFFF"
GREY, LIGHT, LINE = "666666", "F4F4F4", "E7E7E7"
GREEN = "246247"
FONT_DIR = Path("/usr/share/fonts/liberation")
FONT_FILES = {
    False: FONT_DIR / "LiberationSans-Regular.ttf",
    True: FONT_DIR / "LiberationSans-Bold.ttf",
}
FONTS = {b: fitz.Font(fontfile=str(p)) for b, p in FONT_FILES.items()}
LAYOUT_CHECKS = []
PR = Presentation(TEMPLATE)
W, H = PR.slide_width / 914400, PR.slide_height / 914400


def rgb(h):
    return RGBColor.from_string(h)


def color(h):
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def rect(slide, x, y, w, h, fill=LIGHT, line=None, lw=0.7, name=None):
    sh = slide.shapes.add_shape(SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        sh.name = name
    if fill:
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fill)
    else:
        sh.fill.background()
    if line:
        sh.line.color.rgb = rgb(line)
        sh.line.width = Pt(lw)
    else:
        sh.line.fill.background()
    return sh


def circle(slide, x, y, d, fill=LIGHT, line=None):
    sh = rect(slide, x, y, d, d, fill, line)
    sh._element.spPr.prstGeom.set("prst", "ellipse")
    return sh


def wrapped_lines(value, width_pt, size, bold):
    font = FONTS[bold]
    result = []
    for para in value.split("\n"):
        if not para:
            result.append("")
            continue
        current = ""
        for word in para.split():
            candidate = f"{current} {word}".strip()
            if current and font.text_length(candidate, fontsize=size) > width_pt:
                result.append(current)
                current = word
            else:
                current = candidate
        result.append(current)
    return result


def text(slide, value, x, y, w, h, size=20, bold=False, ink=BLACK,
         align="left", wrap=False, name=None, leading=1.12):
    sh = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        sh.name = name
    lines = wrapped_lines(value, w * 72 - 2, size, bold) if wrap else value.split("\n")
    tf = sh.text_frame
    tf.clear()
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.TOP
    for n, line in enumerate(lines):
        p = tf.paragraphs[0] if n == 0 else tf.add_paragraph()
        p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
        p.line_spacing = Pt(size * leading)
        p.space_before = p.space_after = Pt(0)
        run = p.add_run()
        run.text = line
        run.font.name = "Arial"
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = rgb(ink)
    max_width = max((FONTS[bold].text_length(l, fontsize=size) for l in lines), default=0)
    needed_height = size * leading * len(lines)
    LAYOUT_CHECKS.append({"slide": len(PR.slides), "name": name or value[:50],
                          "width_pt": round(max_width, 2), "box_width_pt": round(w * 72, 2),
                          "height_pt": round(needed_height, 2), "box_height_pt": round(h * 72, 2),
                          "fits": max_width <= w * 72 + 0.4 and needed_height <= h * 72 + 0.4})
    return sh


def base(title, number, subtitle="", dark=False):
    slide = PR.slides.add_slide(PR.slide_layouts[5])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(RED if dark else WHITE)
    ink = WHITE if dark else BLACK
    text(slide, title, .667, .573, 11.1, .79, 40, True, ink)
    text(slide, f"{number:02d}", 12.03, .625, .64, .4, 18, True, ink, "right")
    if subtitle:
        text(slide, subtitle, .677, 1.42, 11.96, .36, 18, ink=WHITE if dark else GREY)
    return slide


def note(slide, speech, sources, aside=""):
    slide.notes_slide.notes_text_frame.text = f"{speech}\n\nИСТОЧНИКИ\n{sources}\n\nДЛЯ АВТОРА\n{aside}"


def replace_template_text(shape, value):
    tf = shape.text_frame
    proto_p = deepcopy(tf.paragraphs[0]._p)
    for node in list(tf._txBody):
        if node.tag.endswith("}p"):
            tf._txBody.remove(node)
    for line in value.split("\n"):
        p = deepcopy(proto_p)
        runs = p.findall("{http://schemas.openxmlformats.org/drawingml/2006/main}r")
        if not runs:
            raise ValueError(shape.name)
        runs[0].find("{http://schemas.openxmlformats.org/drawingml/2006/main}t").text = line
        for r in runs[1:]:
            p.remove(r)
        tf._txBody.append(p)


from defense_slides import build_slides

META = build_slides(PR, CONFIG, globals())
PR.save(str(OUT.with_suffix(".pptx")))


def solid_hex(fill):
    try:
        return str(fill.fore_color.rgb) if fill.type == 1 and fill.fore_color.type == 1 else None
    except (AttributeError, ValueError, TypeError):
        return None


def render_text(page, sh):
    tf = sh.text_frame
    x = (sh.left + tf.margin_left) / 12700
    y = (sh.top + tf.margin_top) / 12700
    w = (sh.width - tf.margin_left - tf.margin_right) / 12700
    for p in tf.paragraphs:
        runs = list(p.runs)
        if not runs:
            y += 12
            continue
        size = (runs[0].font.size or p.font.size or Pt(18)).pt
        b = bool(runs[0].font.bold)
        font_name = "LiberationBold" if b else "LiberationRegular"
        ink = BLACK
        if runs[0].font.color.type == 1:
            ink = str(runs[0].font.color.rgb)
        spacing = p.line_spacing
        line_height = spacing.pt if hasattr(spacing, "pt") else size * (spacing or 1.12)
        before = p.space_before.pt if p.space_before else 0
        after = p.space_after.pt if p.space_after else 0
        y += before
        for line in p.text.split("\v"):
            line_width = FONTS[b].text_length(line, fontsize=size)
            xx = x
            if p.alignment == PP_ALIGN.CENTER:
                xx += (w - line_width) / 2
            elif p.alignment == PP_ALIGN.RIGHT:
                xx += w - line_width
            # Arial's cap placement is approximated with its metric-compatible font.
            baseline = y + size * .91
            page.insert_text((xx, baseline), line, fontname=font_name, fontsize=size, color=color(ink))
            y += line_height
        y += after


doc = fitz.open()
for i, slide in enumerate(PR.slides):
    page = doc.new_page(width=W * 72, height=H * 72)
    for b, pth in FONT_FILES.items():
        page.insert_font(fontname="LiberationBold" if b else "LiberationRegular", fontfile=str(pth))
    bg = solid_hex(slide.background.fill) or WHITE
    page.draw_rect(page.rect, fill=color(bg), color=None)
    for sh in slide.shapes:
        box = fitz.Rect(sh.left / 12700, sh.top / 12700,
                        (sh.left + sh.width) / 12700, (sh.top + sh.height) / 12700)
        if hasattr(sh, "image"):
            # Embed the untouched original and apply a native PDF viewport crop.
            # This mirrors PowerPoint crop values without altering the raster.
            iw, ih = sh.image.size
            image_doc = fitz.open()
            image_page = image_doc.new_page(width=iw, height=ih)
            image_page.insert_image(image_page.rect, stream=sh.image.blob)
            clip = fitz.Rect(sh.crop_left * iw, sh.crop_top * ih,
                             (1 - sh.crop_right) * iw, (1 - sh.crop_bottom) * ih)
            page.show_pdf_page(box, image_doc, 0, clip=clip, keep_proportion=False)
            image_doc.close()
            continue
        fill = solid_hex(sh.fill)
        stroke = solid_hex(sh.line.fill)
        width = sh.line.width.pt if sh.line.width else .7
        if fill or stroke:
            args = {"fill": color(fill) if fill else None, "color": color(stroke) if stroke else None, "width": width}
            geom = sh._element.spPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}prstGeom")
            preset = geom.get("prst") if geom is not None else "rect"
            if preset == "ellipse":
                page.draw_oval(box, **args)
            elif preset == "chevron":
                x, y, a, b = box.x0, box.y0, box.width, box.height
                shape = page.new_shape()
                points = [(x, y), (x + a * .55, y), (x + a, y + b / 2), (x + a * .55, y + b), (x, y + b), (x + a * .45, y + b / 2), (x, y)]
                if sh.rotation:
                    import math
                    angle = math.radians(sh.rotation)
                    cx, cy = x + a / 2, y + b / 2
                    points = [(cx + (px - cx) * math.cos(angle) - (py - cy) * math.sin(angle),
                               cy + (px - cx) * math.sin(angle) + (py - cy) * math.cos(angle)) for px, py in points]
                shape.draw_polyline(points)
                shape.finish(**args)
                shape.commit()
            else:
                page.draw_rect(box, **args)
        if sh.has_text_frame and sh.text:
            render_text(page, sh)
doc.set_metadata({"title": PR.core_properties.title, "author": PR.core_properties.author,
                  "subject": "Vector companion rendered from the editable deck; Arial-compatible Liberation Sans"})
doc.subset_fonts()
doc.save(str(OUT.with_suffix(".pdf")), garbage=4, deflate=True)
for i, page in enumerate(doc):
    page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False).save(str(PREVIEW / f"slide-{i+1:02d}.png"))
thumb_w, thumb_h, gap = 640, 360, 24
sheet = Image.new("RGB", (thumb_w * 2 + gap * 3, thumb_h * ((len(PR.slides) + 1) // 2) + gap * (((len(PR.slides) + 1) // 2) + 1)), "#E5E5E5")
for i in range(len(PR.slides)):
    im = Image.open(PREVIEW / f"slide-{i+1:02d}.png").resize((thumb_w, thumb_h))
    sheet.paste(im, (gap + i % 2 * (thumb_w + gap), gap + i // 2 * (thumb_h + gap)))
sheet.save(PREVIEW / "overview.png")

# Short reviewable extraction of the actual slide text.
slide_text = ["# Текст слайдов\n\nРедактируемые объекты в PowerPoint; текст выступления — в speaker_notes.md.\n"]
for i, slide in enumerate(PR.slides, 1):
    slide_text.append(f"\n## Слайд {i}\n")
    for sh in slide.shapes:
        if sh.has_text_frame and sh.text:
            slide_text.append(sh.text + "\n")
(HERE / "slide_text.md").write_text("\n".join(slide_text))

bad = [c for c in LAYOUT_CHECKS if not c["fits"]]
bounds = []
for i, slide in enumerate(PR.slides, 1):
    for sh in slide.shapes:
        if sh.left < 0 or sh.top < 0 or sh.left + sh.width > PR.slide_width + 10 or sh.top + sh.height > PR.slide_height + 10:
            bounds.append({"slide": i, "shape": sh.name})
assert len(PR.slides) == META["main_slides"]
assert len(doc) == META["main_slides"]
assert not bounds, bounds
assert not bad, bad
report = {
    "slides": len(PR.slides), "speech_seconds": sum(META["timings"]),
    "timing_seconds": META["timings"], "speech_word_count": META["speech_word_count"],
    "language_pilot_budget": META["budget"],
    "nightly_series_leader": CONFIG["candidate_id"], "selected_model": CONFIG.get("final_model"),
    "partial_training_decision": CONFIG.get("partial_training"),
    "metrics_source": "data/metrics_comparison.csv", "metrics_protocol": "Gold 2.1; 383 calls; per supplied report",
    "final_metrics_source": "data/final_model_report.json; team message, not locally rescored",
    "layout_text_boxes": len(LAYOUT_CHECKS), "overflow": bad, "out_of_bounds": bounds,
    "notes_embedded": all(slide.has_notes_slide for slide in PR.slides),
    "pdf_method": "Vector rendering of the same PowerPoint objects; Liberation Sans as Arial-compatible font",
    "powerpoint_native_render_verified": False,
    "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [TEMPLATE, HERE / "data/metrics_comparison.csv", HERE / "data/final_model_report.json", HERE / "deck_config.json", HERE / "speaker_notes.md", HERE / "defense_slides.py", HERE / "language_pilot_budget.json", OUT.with_suffix(".pptx"), OUT.with_suffix(".pdf")]},
}
(HERE / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({"pptx": str(OUT.with_suffix('.pptx')), "pdf": str(OUT.with_suffix('.pdf')),
                  "slides": len(PR.slides), "text_boxes_checked": len(LAYOUT_CHECKS), "overflow": len(bad)}, ensure_ascii=False))
