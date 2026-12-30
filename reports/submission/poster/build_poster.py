"""Fill the ICMLDE 2026 digital poster template with paper 1343 (camera-ready content).

The template is the organisers' ICMLDE2026_poster_3.pptx: one 48 x 24 in slide
(printed at 200%), Arial, 40 pt headings, 32 pt body, 24 pt captions. Every text
run is cloned from the template's own runs, so fonts, colours and bullets stay
the template's. The three figures are native (two charts and a shape diagram),
so they stay sharp at print size; the QR code points to the hosted demo.

Usage (project venv):
    python reports/submission/poster/build_poster.py <template.pptx> <out.pptx>

Numbers come from the camera-ready paper: catalog counts (Sec. 3.2), Table 4
NDCG@20, the signal-removal percentages already used and checked for the
conference presentation (reports/benchmarks/*_ablation.json, "factorial"),
and Table 5 latency.
"""
import io
import sys
from copy import deepcopy

import qrcode
from lxml import etree
from PIL import ImageFont
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import (XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION,
                             XL_TICK_LABEL_POSITION, XL_TICK_MARK)
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

TEMPLATE, OUT = sys.argv[1], sys.argv[2]
LOGO = "external_review/slides/logo.png"
DEMO_URL = "https://sanjay-pokee.github.io/Real-Time-Adaptive-Cross-Media-Recommendation-System/"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"

# Template palette.
NAVY, BLUE, GREY, MUTED, PALE, TINT, ROW, WHITE, BLACK = (
    "1F2A5C", "0000FF", "595959", "8C96A8", "DDE6FF", "F2F4F8", "F2F4F8", "FFFFFF", "000000")
MID = "4A63E7"      # between NAVY and BLUE, for a second data series
LIGHT = "A9B3CE"    # third data series

FONTS = {False: ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 200),
         True: ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 200)}
LINE = 1.17         # Arial single-spaced line height / font size

prs = Presentation(TEMPLATE)
slide = prs.slides[0]
REPORT = []


# ---------------------------------------------------------------- helpers
def shape(sid):
    for s in slide.shapes:
        if s.shape_id == sid:
            return s
    raise KeyError(sid)


def remove(sid):
    el = shape(sid)._element
    el.getparent().remove(el)


def width_pt(text, size, bold=False):
    return FONTS[bold].getlength(text) * size / 200


def n_lines(runs, size, width_in):
    """Greedy word wrap of a list of (text, opts) runs; returns the line count."""
    words = []
    for text, o in runs:
        sz = o.get("size", size) * (0.7 if o.get("sub") else 1)
        for i, w in enumerate(text.split(" ")):
            words.append((w, sz, o.get("bold", False), i > 0 or text.startswith(" ")))
    avail, lines, cur = width_in * 72, 1, 0.0
    for w, sz, b, space_before in words:
        add = width_pt(w, sz, b) + (width_pt(" ", sz, b) if space_before and cur else 0)
        if cur and cur + add > avail:
            lines, cur = lines + 1, width_pt(w, sz, b)
        else:
            cur += add
    return lines


def set_color(rPr, hexcolor):
    for f in rPr.findall(A + "solidFill"):
        rPr.remove(f)
    fill = etree.Element(A + "solidFill")
    etree.SubElement(fill, A + "srgbClr").set("val", hexcolor)
    rPr.insert(0, fill)


def make_run(tmpl_r, text, o):
    r = deepcopy(tmpl_r)
    rPr = r.find(A + "rPr")
    if "bold" in o:
        rPr.set("b", "1" if o["bold"] else "0")
    if o.get("italic"):
        rPr.set("i", "1")
    if o.get("sub"):
        rPr.set("baseline", "-25000")
    if o.get("sup"):
        rPr.set("baseline", "30000")
    if "size" in o:
        rPr.set("sz", str(int(o["size"] * 100)))
    if "color" in o:
        set_color(rPr, o["color"])
    r.find(A + "t").text = text
    return r


def fill(shp, paras, tmpl_map):
    """Rewrite a text shape. paras: list of (kind, runs) where kind keys tmpl_map,
    which maps to the index of the template paragraph to clone; runs is a str or a
    list of (text, opts)."""
    body = shp.text_frame._txBody
    ps = body.findall(A + "p")
    tmpls = {k: deepcopy(ps[i]) for k, i in tmpl_map.items()}
    for p in ps:
        body.remove(p)
    for kind, runs in paras:
        if isinstance(runs, str):
            runs = [(runs, {})]
        p = deepcopy(tmpls[kind])
        tmpl_r = p.find(A + "r")
        for r in p.findall(A + "r") + p.findall(A + "br"):
            p.remove(r)
        end = p.find(A + "endParaRPr")
        for text, o in runs:
            r = make_run(tmpl_r, text, o)
            if end is not None:
                end.addprevious(r)
            else:
                p.append(r)
        body.append(p)


def place(shp, x=None, y=None, w=None, h=None):
    if x is not None:
        shp.left = Inches(x)
    if y is not None:
        shp.top = Inches(y)
    if w is not None:
        shp.width = Inches(w)
    if h is not None:
        shp.height = Inches(h)


def text_height(paras, width_in, head=40, body=32, bullet_indent=0.618, spc_before=10):
    """Height in inches of a heading + bullet text box (0.1 in side insets, 0.05 in top/bottom)."""
    h = 0.1
    for kind, runs in paras:
        if isinstance(runs, str):
            runs = [(runs, {})]
        if kind == "head":
            h += head * LINE / 72
        else:
            lines = n_lines(runs, body, width_in - 0.2 - bullet_indent)
            h += (lines * body * LINE + spc_before) / 72
    return h


def section(sid, paras, y, width_in=14.8, body=32):
    """Fill a heading+bullets box at y (keeping x and width) and return its bottom."""
    shp = shape(sid)
    tmpl_map = {"head": 0, "item": 1}
    # Item runs are regular unless marked bold (some template items start with a bold run).
    extra = {"bold": False} if body == 32 else {"bold": False, "size": body}
    paras = [(k, [(t, {**extra, **o}) for t, o in (r if isinstance(r, list) else [(r, {})])])
             if k == "item" else (k, r) for k, r in paras]
    fill(shp, paras, tmpl_map)
    h = text_height(paras, width_in, body=body)
    place(shp, y=y, h=h)
    REPORT.append(f"{shp.name:32s} y={y:5.2f} bottom={y + h:5.2f}")
    return y + h


def caption(sid, text, x, y, w):
    shp = shape(sid)
    fill(shp, [("c", text)], {"c": 0})
    lines = n_lines([(text, {})], 24, w - 0.2)
    h = 0.1 + lines * 24 * LINE / 72
    place(shp, x=x, y=y, w=w, h=h)
    REPORT.append(f"{shp.name:32s} y={y:5.2f} bottom={y + h:5.2f} ({lines} lines)")
    return y + h


def style_chart(ch, size=24):
    ch.font.name = "Arial"
    ch.font.size = Pt(size)
    ch.font.color.rgb = RGBColor.from_string(BLACK)


def no_line(fmt):
    fmt.line.fill.background()


def arrow(group, x1, y1, x2, y2, color=NAVY, width=2.5):
    c = group.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = RGBColor.from_string(color)
    c.line.width = Pt(width)
    tail = etree.SubElement(c.line._get_or_add_ln(), A + "tailEnd")
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")
    return c


def segment(group, x1, y1, x2, y2, color=NAVY, width=2.5):
    c = group.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = RGBColor.from_string(color)
    c.line.width = Pt(width)
    return c


def box(group, x, y, w, h, title, sub=None, fill_hex=TINT, text_hex=BLACK, sub_hex=GREY,
        size=22, sub_size=20):
    b = group.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    b.adjustments[0] = 0.12
    b.fill.solid()
    b.fill.fore_color.rgb = RGBColor.from_string(fill_hex)
    b.line.color.rgb = RGBColor.from_string(NAVY)
    b.line.width = Pt(1.5)
    b.shadow.inherit = False
    tf = b.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for side in ("margin_left", "margin_right"):
        setattr(tf, side, Inches(0.08))
    tf.margin_top = tf.margin_bottom = Inches(0.04)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = title
    r.font.name, r.font.size, r.font.bold = "Arial", Pt(size), True
    r.font.color.rgb = RGBColor.from_string(text_hex)
    lines = n_lines([(title, {"bold": True})], size, w - 0.16)
    need = lines * size * LINE
    if sub:
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        r2 = p2.add_run()
        r2.text = sub
        r2.font.name, r2.font.size = "Arial", Pt(sub_size)
        r2.font.color.rgb = RGBColor.from_string(sub_hex)
        sub_lines = n_lines([(sub, {})], sub_size, w - 0.16)
        need += sub_lines * sub_size * LINE
    if need / 72 + 0.08 > h:
        REPORT.append(f"  ! diagram box '{title}' needs {need / 72 + 0.08:.2f} in, has {h:.2f}")
    return b


# ---------------------------------------------------------------- header
title = ("Real-Time Adaptive Cross-Media Recommendation Using Semantic Embeddings, "
         "Knowledge Graph Scoring, and Graph Collaborative Learning")
t = shape(55)
fill(t, [("t", [(title, {"size": 44})])], {"t": 0})
place(t, y=0.55, h=1.55)
REPORT.append(f"title lines at 44 pt: {n_lines([(title, {'bold': True})], 44, 28.8 - 0.6)}")

authors = shape(47)
names = [("Sanjay A. K., Eswara Raj M., Aditya Vijay, Himaneesh Reddy Jangalapalli, "
          "Bagavathi Sivakumar P.", {"size": 30}), ("*", {"size": 30}),
         (", Krishna Priya G.", {"size": 30}), ("*", {"size": 30})]
affil = ("Department of Computer Science and Engineering, Amrita School of Computing, Coimbatore, "
         "Amrita Vishwa Vidyapeetham, India")
mail = "*Corresponding authors: g_krishnapriya@cb.amrita.edu, pbsk@cb.amrita.edu"
fill(authors, [("n", names), ("a", [(affil, {"size": 26})]), ("a", [(mail, {"size": 26})])],
     {"n": 0, "a": 1})
place(authors, x=8.9, y=2.12, w=30.2, h=1.45)
bp = authors.text_frame._txBody.find(A + "bodyPr")
bp.set("tIns", "0")
bp.set("bIns", "0")
bp.set("lIns", "91440")
bp.set("rIns", "91440")
for label, runs, sz in (("names", [(t, {}) for t, _ in names], 30), ("affiliation", [(affil, {})], 26),
                        ("emails", [(mail, {})], 26)):
    REPORT.append(f"authors {label}: {n_lines(runs, sz, 30.0)} line(s)")

logo_box = shape(54)
lx, ly, lw, lh = (Emu(v).inches for v in (logo_box.left, logo_box.top, logo_box.width, logo_box.height))
remove(54)
pic_w = lw - 0.2
pic_h = pic_w * 568 / 1948
logo = slide.shapes.add_picture(LOGO, Inches(lx + 0.1), Inches(ly + (lh - pic_h) / 2), Inches(pic_w), Inches(pic_h))
logo.name = "Institution logo"

# ---------------------------------------------------------------- left column
COL1, COL2, COL3, COLW = 0.9, 16.6, 32.3, 14.8
FIGX = {1: 1.2, 2: 16.9, 3: 32.6}
FIGW = 14.2

y = section(58, [
    ("head", "Motivation & Problem"),
    ("item", "A user's interests span media, yet most recommenders stay inside one domain: "
             "films, tracks or books."),
    ("item", "Graph models are tested on one domain, semantic search ignores preference, "
             "and cross-domain methods mostly link two domains."),
    ("item", [("Question: ", {"bold": True}),
              ("can one real-time pipeline rank seven content types from one catalog, "
               "and does each ranking signal help?", {})]),
], 3.85)

y = section(59, [
    ("head", "Key Contributions"),
    ("item", [("Unified platform", {"bold": True}),
              (" \u2013 one catalog of 120,747 items in 7 content types, with semantic, "
               "creator and title search", {})]),
    ("item", [("Hybrid ranker", {"bold": True}),
              (" \u2013 semantic retrieval, per-event EMA, LightGCN and KG/profile scores, "
               "with explainable sub-scores", {})]),
    ("item", [("Evaluation", {"bold": True}),
              (" \u2013 all 16 signal combinations on 3 Amazon Reviews 2023 categories, "
               "plus latency and 17 live scenarios", {})]),
], y + 0.25)

# Figure 1: the unified catalog (native bar chart).
f1 = shape(60)
remove(60)
cap1 = ("Figure 1. One catalog: every source is mapped to one schema and one Sentence-BERT "
        "vector space, so one query ranks all seven types (navy: media, blue: product verticals).")
cap1_lines = n_lines([(cap1, {})], 24, FIGW - 0.2)
cap1_h = 0.1 + cap1_lines * 24 * LINE / 72
fig1_top, fig1_bottom = y + 0.35, 23.15 - cap1_h - 0.1
cd = CategoryChartData()
counts = [("Songs", 31133, NAVY), ("Movies", 23492, NAVY), ("Health products", 20000, MID),
          ("Industrial products", 20000, MID), ("Books", 12402, NAVY), ("TV shows", 10617, NAVY),
          ("Finance items", 3103, MID)]
cd.categories = [c for c, _, _ in counts]
cd.add_series("Items", [n for _, n, _ in counts])
gf = slide.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(FIGX[1]), Inches(fig1_top),
                            Inches(FIGW), Inches(fig1_bottom - fig1_top), cd)
gf.name = "Figure 1: catalog chart"
ch = gf.chart
style_chart(ch, 26)
ch.has_legend = False
ch.has_title = True
ch.chart_title.text_frame.text = "120,747 items, 7 content types, one catalog"
tr = ch.chart_title.text_frame.paragraphs[0].runs[0].font
tr.size, tr.bold, tr.name = Pt(30), True, "Arial"
tr.color.rgb = RGBColor.from_string(NAVY)
plot = ch.plots[0]
plot.gap_width = 35
plot.has_data_labels = True
dl = plot.data_labels
dl.number_format, dl.number_format_is_linked = "#,##0", False
dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size, dl.font.bold = Pt(26), True
for i, (_, _, col) in enumerate(counts):
    pt_ = plot.series[0].points[i]
    pt_.format.fill.solid()
    pt_.format.fill.fore_color.rgb = RGBColor.from_string(col)
ca, va = ch.category_axis, ch.value_axis
ca.reverse_order = True
ca.major_tick_mark = XL_TICK_MARK.NONE
ca.tick_labels.font.size = Pt(26)
ca.format.line.color.rgb = RGBColor.from_string(MUTED)
va.visible = False
va.has_major_gridlines = False
va.maximum_scale, va.minimum_scale = 37000, 0
REPORT.append(f"Figure 1 chart y={fig1_top:5.2f} bottom={fig1_bottom:5.2f}")
caption(61, cap1, FIGX[1], fig1_bottom + 0.1, FIGW)

# ---------------------------------------------------------------- middle column
shape(62).top = Inches(3.85)

# Figure 2: architecture, drawn natively (follows Fig. 1 of the paper).
remove(63)
g = slide.shapes.add_group_shape()
g.name = "Figure 2: system architecture"
X0, Y0, W = 16.9, 4.95, 13.7
gap = 0.36
H = [1.2, 0.85, 0.85, 1.2, 0.85, 0.85]
ys = [Y0]
for h in H[:-1]:
    ys.append(ys[-1] + h + gap)
r1w = (W - 3 * 0.25) / 4
srcs = [("Movies, TV shows", "TMDb"), ("Books", "Open Library"), ("Music", "Spotify, Last.fm"),
        ("Health, industrial, finance", "Amazon Reviews 2023")]
src_cx = []
for k, (a, b) in enumerate(srcs):
    x = X0 + k * (r1w + 0.25)
    box(g, x, ys[0], r1w, H[0], a, b)
    src_cx.append(x + r1w / 2)
cat_x0, cat_x1 = 18.0, 29.6
box(g, cat_x0, ys[1], cat_x1 - cat_x0, H[1], "Unified catalog",
    "120,747 items \u00b7 7 content types \u00b7 one mapper per source")
for cx in src_cx:
    arrow(g, cx, ys[0] + H[0], cx, ys[1])
r4w = (W - 4 * 0.2) / 5
sig_cx = [X0 + k * (r4w + 0.2) + r4w / 2 for k in range(5)]
box(g, X0, ys[2], r4w, H[2], "Sentence-BERT", "384-d embeddings")
sql_x0, sql_x1 = 23.3, 30.0
box(g, sql_x0, ys[2], sql_x1 - sql_x0, H[2], "MySQL", "catalog and interaction log")
arrow(g, sig_cx[0], ys[1] + H[1], sig_cx[0], ys[2])
arrow(g, sig_cx[1], ys[1] + H[1], sig_cx[1], ys[3])
arrow(g, 25.0, ys[1] + H[1], 25.0, ys[2])
signals = [("Qdrant HNSW", "candidates"), ("Lexical match", "creators and titles"), ("EMA profile", "every event"),
           ("LightGCN", "periodic retraining"), ("KG and profile", "scores")]
for k, (a, b) in enumerate(signals):
    box(g, X0 + k * (r4w + 0.2), ys[3], r4w, H[3], a, b, fill_hex=PALE)
arrow(g, sig_cx[0], ys[2] + H[2], sig_cx[0], ys[3])
for k in (2, 3, 4):
    arrow(g, sig_cx[k], ys[2] + H[2], sig_cx[k], ys[3])
box(g, X0, ys[4], W, H[4], "Hybrid ranker S(i, u, q)",
    "eligible items only (age, domain) \u00b7 weighted sum of all signals \u00b7 every sub-score kept",
    fill_hex=NAVY, text_hex=WHITE, sub_hex=WHITE)
for cx in sig_cx:
    arrow(g, cx, ys[3] + H[3], cx, ys[4])
api_x0, api_w, ui_x0 = 20.0, 4.2, 25.4
box(g, api_x0, ys[5], api_w, H[5], "FastAPI", "JSON with sub-scores")
box(g, ui_x0, ys[5], api_w, H[5], "React frontend", "explained results")
arrow(g, api_x0 + api_w / 2, ys[4] + H[4], api_x0 + api_w / 2, ys[5])
arrow(g, api_x0 + api_w, ys[5] + H[5] / 2, ui_x0, ys[5] + H[5] / 2)
fb_x = X0 + W + 0.35
segment(g, ui_x0 + api_w, ys[5] + H[5] / 2, fb_x, ys[5] + H[5] / 2)
segment(g, fb_x, ys[5] + H[5] / 2, fb_x, ys[2] + H[2] / 2)
arrow(g, fb_x, ys[2] + H[2] / 2, sql_x1, ys[2] + H[2] / 2)
lab = g.shapes.add_textbox(Inches(fb_x + 0.02), Inches(ys[3]), Inches(0.42), Inches(ys[5] - ys[3]))
lab.text_frame.word_wrap = False
lab.text_frame.margin_left = lab.text_frame.margin_right = 0
bodyPr = lab.text_frame._txBody.find(A + "bodyPr")
bodyPr.set("vert", "vert270")
bodyPr.set("anchor", "ctr")
lp = lab.text_frame.paragraphs[0]
lp.alignment = PP_ALIGN.CENTER
lr = lp.add_run()
lr.text = "feedback"
lr.font.name, lr.font.size, lr.font.italic = "Arial", Pt(20), True
lr.font.color.rgb = RGBColor.from_string(NAVY)
fig2_bottom = ys[5] + H[5]
REPORT.append(f"Figure 2 diagram y={Y0:5.2f} bottom={fig2_bottom:5.2f}")
y = caption(64, "Figure 2. Offline, every source is mapped, embedded and indexed; per request, candidates "
                "are retrieved, reranked and explained, and feedback updates the user at once.",
            FIGX[2], fig2_bottom + 0.1, FIGW)

S_ = {"sub": True}
y = section(65, [
    ("head", "How it works"),
    ("item", [("Retrieve: ", {"bold": True}),
              ("creator and title matches first, then Sentence-BERT [1] candidates from Qdrant", {})]),
    ("item", [("Rerank: ", {"bold": True}), ("S = S", {}), ("sem", S_), (" + B", {}), ("pref", S_),
              (" + \u03bb", {}), ("g", S_), ("S", {}), ("graph", S_), (" + \u03bb", {}), ("e", S_),
              ("S", {}), ("ema", S_), (" + \u03bb", {}), ("k", S_), ("S", {}), ("kg", S_),
              (" + \u03bb", {}), ("p", S_), ("S", {}), ("profile", S_)]),
    ("item", [("Adapt: ", {"bold": True}),
              ("a like or skip moves the user's EMA profile in 0.05 ms; LightGCN [2] is "
               "retrained periodically", {})]),
], y + 0.25)

y = section(66, [
    ("head", "Data & Experimental Setup"),
    ("item", [("Datasets: ", {"bold": True}),
              ("Amazon Reviews 2023 [3]: Movies & TV, Health & Household, Industrial & Scientific "
               "(up to 50,000 users)", {})]),
    ("item", [("Baselines: ", {"bold": True}),
              ("popularity, each single signal, all 16 signal combinations", {})]),
    ("item", [("Metrics: ", {"bold": True}),
              ("Recall, NDCG, MAP, MRR at 10 and 20 over the full catalog; Wilcoxon test", {})]),
    ("item", [("Setup: ", {"bold": True}),
              ("last 2 items per user for test; weights tuned on 10,000 validation users", {})]),
], y + 0.25)

# ---------------------------------------------------------------- right column
shape(67).top = Inches(3.85)

tbl_shape = shape(68)
tbl = tbl_shape.table
tr_els = tbl._tbl.findall(A + "tr")
# 4 data rows in the template; one more baseline row is cloned from the second data row.
tr_els[2].addnext(deepcopy(tr_els[2]))
rows = [("Signals", "Movies & TV", "Health", "Industrial"),
        ("Popularity", "0.0097", "0.0115", "0.0147"),
        ("Semantic (S)", "0.0187", "0.0096", "0.0223"),
        ("KG overlap (K)", "0.0045", "0.0144", "0.0210"),
        ("S + LightGCN (G)", "0.0222", "0.0120", "0.0267"),
        ("Hybrid S+E+G+K", "0.0227", "0.0126", "0.0283")]
best = {(5, 1), (3, 2), (5, 3)}
ROW_H = 0.6
for i, row in enumerate(rows):
    tbl.rows[i].height = Inches(ROW_H)
    for j, val in enumerate(row):
        cell = tbl.cell(i, j)
        run = cell.text_frame.paragraphs[0].runs[0]
        for extra in cell.text_frame.paragraphs[0].runs[1:]:
            extra._r.getparent().remove(extra._r)
        run.text = val
        if i == 0:
            continue
        run.font.bold = (i, j) in best or i == 5
        if 1 <= i <= 4:
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor.from_string(ROW if i % 2 else WHITE)
place(tbl_shape, y=4.95, h=ROW_H * len(rows))
y = 4.95 + ROW_H * len(rows)
REPORT.append(f"table bottom={y:5.2f}")
y = caption(69, "Table 1. NDCG@20 on the test set, ranking the full catalog (best in bold). "
                "S semantic, E EMA, G LightGCN, K knowledge graph; weights tuned on validation users.",
            FIGX[3], y + 0.08, FIGW)

# Figure 3: signal removal (native column chart).
remove(70)
fig3_top = y + 0.2
fig3_h = 4.6
cd = CategoryChartData()
cd.categories = ["Semantic", "LightGCN", "KG", "EMA"]
cd.add_series("Movies & TV", (22.0, 13.4, 1.5, 0.7))
cd.add_series("Health & Household", (8.6, 21.9, 3.0, -0.5))
cd.add_series("Industrial & Scientific", (20.6, 19.6, 2.1, 2.7))
gf = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(FIGX[3]), Inches(fig3_top),
                            Inches(FIGW), Inches(fig3_h), cd)
gf.name = "Figure 3: signal removal chart"
ch = gf.chart
style_chart(ch, 24)
ch.has_title = False
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.TOP
ch.legend.include_in_layout = False
ch.legend.font.size = Pt(22)
plot = ch.plots[0]
plot.gap_width, plot.overlap = 55, 0
for s_, col in zip(plot.series, (NAVY, MID, LIGHT)):
    s_.format.fill.solid()
    s_.format.fill.fore_color.rgb = RGBColor.from_string(col)
    s_.invert_if_negative = False
plot.has_data_labels = True
dl = plot.data_labels
dl.number_format, dl.number_format_is_linked = "0.0", False
dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size = Pt(20)
ca, va = ch.category_axis, ch.value_axis
ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW
ca.major_tick_mark = XL_TICK_MARK.NONE
ca.tick_labels.font.size, ca.tick_labels.font.bold = Pt(24), True
ca.format.line.color.rgb = RGBColor.from_string(MUTED)
va.minimum_scale, va.maximum_scale, va.major_unit = -5, 25, 5
va.tick_labels.number_format, va.tick_labels.number_format_is_linked = "0", False
va.tick_labels.font.size = Pt(22)
va.major_tick_mark = XL_TICK_MARK.NONE
va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = RGBColor.from_string("DDE3F0")
no_line(va.format)
va.has_title = True
va.axis_title.text_frame.text = "NDCG@20 lost (%)"
at = va.axis_title.text_frame.paragraphs[0].runs[0].font
at.size, at.bold, at.name = Pt(22), False, "Arial"
REPORT.append(f"Figure 3 chart y={fig3_top:5.2f} bottom={fig3_top + fig3_h:5.2f}")
y = caption(71, "Figure 3. NDCG@20 lost when one signal is removed from the hybrid; every drop is "
                "significant (Wilcoxon, p < 0.01) except EMA on Health & Household.",
            FIGX[3], fig3_top + fig3_h + 0.08, FIGW)

y = section(72, [
    ("head", "Conclusion"),
    ("item", "The tuned hybrid is the best of all 16 combinations on 2 of 3 datasets: +21.6% and "
             "+26.9% NDCG@20 over the best single signal."),
    ("item", "Real time on a laptop: 363 ms median per request, 0.05 ms per feedback update."),
    ("item", "Limits: KG overlap alone wins on Health & Household; next, weights tuned per domain "
             "and an inverted title index."),
], y + 0.2)

# QR code and links, bottom-aligned with the other columns.
links = shape(74)
link_paras = [
    ("h", [("Live demo \u00b7 Code \u00b7 References", {})]),
    ("r", [("Demo (QR, current build): sanjay-pokee.github.io/Real-Time-Adaptive-Cross-Media-"
            "Recommendation-System", {})]),
    ("r", [("Code: github.com/sanjay-pokee/Real-Time-Adaptive-Cross-Media-Recommendation-System", {})]),
    # Non-breaking spaces keep each reference on one line.
    ("r", [("  ".join(ref.replace(" ", " ") for ref in (
        "[1] Reimers & Gurevych, EMNLP 2019", "[2] He et al., SIGIR 2020", "[3] Hou et al., arXiv 2024")),
        {})]),
]
fill(links, link_paras, {"h": 0, "r": 1})
lines = sum(n_lines(r, 24, 11.4 - 0.2) for _, r in link_paras[1:])
links_h = 0.1 + (32 * LINE + lines * 24 * LINE) / 72
links_top = 23.15 - links_h
place(links, y=links_top, h=links_h)
REPORT.append(f"links y={links_top:5.2f} bottom=23.15 ({lines} reference lines); conclusion bottom={y:5.2f}")
if y > links_top - 0.15:
    REPORT.append("  ! conclusion runs into the links block")

qr_box = shape(73)
qx, qw = Emu(qr_box.left).inches, Emu(qr_box.width).inches
remove(73)
qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, box_size=24, border=2)
qr.add_data(DEMO_URL)
qr.make(fit=True)
buf = io.BytesIO()
qr.make_image(fill_color="black", back_color="white").save(buf, format="PNG")
buf.seek(0)
qr_pic = slide.shapes.add_picture(buf, Inches(qx), Inches(23.15 - qw), Inches(qw), Inches(qw))
qr_pic.name = "QR code: live demo"

prs.save(OUT)
print("\n".join(REPORT))
print("saved", OUT)
