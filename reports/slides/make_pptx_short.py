# -*- coding: utf-8 -*-
"""Bộ slide thuyết trình ngắn (10 slide) cho đề tài so sánh DKT, GKT và AKT.

Mọi số liệu lấy từ reports/latex (chapters/*.tex, tables/*.tex, slides/numbers.tex).
Chạy:  python3 reports/slides/make_pptx_short.py
"""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
from lxml import etree
import os, re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LOGO = os.path.join(ROOT, "latex", "image", "logo.png")
OUT = os.path.join(HERE, "slides_DKT_GKT_AKT_10.pptx")

# ------------------------------------------------------------------ palette --
NAVY = RGBColor(0x14, 0x2B, 0x4F)      # nền bìa, tiêu đề
TEAL = RGBColor(0x0E, 0x9A, 0xA7)      # nhấn chính
ORANGE = RGBColor(0xE8, 0x6A, 0x2E)    # cảnh báo, hạn chế
GREEN = RGBColor(0x2E, 0x8B, 0x57)     # kết quả tốt
RED = RGBColor(0xC6, 0x28, 0x28)
CARD = RGBColor(0xF4, 0xF6, 0xF9)      # nền thẻ
CARD2 = RGBColor(0xE6, 0xF4, 0xF5)     # nền thẻ nhấn nhẹ
GRAY = RGBColor(0x6B, 0x72, 0x80)
LINE = RGBColor(0xD9, 0xDE, 0xE5)
INK = RGBColor(0x1F, 0x29, 0x37)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Arial"
SHORT = "Đánh giá và so sánh DKT, GKT và AKT"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
SW, SH = prs.slide_width, prs.slide_height
BLANK = prs.slide_layouts[6]
TITLES = []


# ------------------------------------------------------------------ helpers --
def run(p, text, size, bold=False, color=INK, italic=False):
    r = p.add_run(); r.text = text
    f = r.font; f.name = FONT; f.size = Pt(size); f.bold = bold; f.italic = italic
    f.color.rgb = color
    return r


def rich(p, text, size, color=INK, bold_color=None):
    for part in re.split(r"(\*\*.+?\*\*)", text):
        if not part:
            continue
        if part.startswith("**"):
            run(p, part[2:-2], size, bold=True, color=bold_color or color)
        else:
            run(p, part, size, color=color)


def tbox(slide, l, t, w, h, anchor=MSO_ANCHOR.TOP, margin=0.06):
    tb = slide.shapes.add_textbox(l, t, w, h)
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    return tf


def text(slide, s, l, t, w, h, size=18, color=INK, bold=False, italic=False,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, bold_color=None):
    tf = tbox(slide, l, t, w, h, anchor)
    lines = s.split("\n")
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if bold or italic:
            run(p, ln, size, bold=bold, italic=italic, color=color)
        else:
            rich(p, ln, size, color=color, bold_color=bold_color)
    return tf


def bullets(slide, items, l, t, w, h, size=18, gap=6, color=INK, marker_color=TEAL):
    tf = tbox(slide, l, t, w, h)
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        run(p, "▪  ", size, color=marker_color)
        rich(p, it, size, color=color)
    return tf


def rect(slide, l, t, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE, radius=None):
    sh = slide.shapes.add_shape(shape, l, t, w, h)
    if radius is not None:
        sh.adjustments[0] = radius
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line; sh.line.width = Pt(1)
    sh.shadow.inherit = False
    sh.text_frame.text = ""
    return sh


def card(slide, l, t, w, h, title=None, accent=TEAL, fill=CARD, title_size=18, title_color=NAVY):
    """Thẻ nền nhạt với thanh nhấn màu trên đỉnh. Trả về toạ độ vùng nội dung."""
    rect(slide, l, t, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    rect(slide, l + Inches(0.18), t, w - Inches(0.36), Inches(0.07), accent)
    y = t + Inches(0.18)
    if title:
        text(slide, title, l + Inches(0.15), y, w - Inches(0.3), Inches(0.45), size=title_size,
             bold=True, color=title_color)
        y += Inches(0.5)
    return l + Inches(0.15), y, w - Inches(0.3), t + h - y - Inches(0.1)


def tag(slide, s, l, t, color=TEAL):
    tf = tbox(slide, l, t, Inches(6), Inches(0.35), margin=0.0)
    run(tf.paragraphs[0], s.upper(), 12, bold=True, color=color)


def title(slide, s, section):
    TITLES.append(s)
    tag(slide, section, Inches(0.6), Inches(0.35))
    text(slide, s, Inches(0.55), Inches(0.6), Inches(12.2), Inches(0.8), size=30, bold=True, color=NAVY,
         anchor=MSO_ANCHOR.MIDDLE)
    rect(slide, Inches(0.6), Inches(1.42), Inches(1.6), Inches(0.06), TEAL)


def footer(slide, i, n):
    rect(slide, 0, SH - Inches(0.06), SW, Inches(0.06), NAVY)
    tf = tbox(slide, Inches(0.6), SH - Inches(0.45), Inches(8), Inches(0.35), margin=0)
    run(tf.paragraphs[0], SHORT, 11, color=GRAY)
    tf = tbox(slide, SW - Inches(2.1), SH - Inches(0.45), Inches(1.5), Inches(0.35), margin=0)
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.RIGHT
    run(p, f"{i} / {n}", 12, bold=True, color=NAVY)


def note(slide, s, t, l=Inches(0.6), w=Inches(12.1)):
    text(slide, s, l, t, w, Inches(0.4), size=14, color=GRAY, italic=True)


def table(slide, data, l, t, w, h, widths=None, size=18, styles=None, first_bold=True,
          center_from=1, head_fill=NAVY):
    rows, cols = len(data), len(data[0])
    gs = slide.shapes.add_table(rows, cols, l, t, w, h)
    tbl = gs.table
    tbl._tbl.tblPr.set("bandRow", "0"); tbl._tbl.tblPr.set("firstRow", "0")
    if widths:
        tot = sum(widths)
        for i, cw in enumerate(widths):
            tbl.columns[i].width = int(w * cw / tot)
    styles = styles or {}
    for r in range(rows):
        tbl.rows[r].height = int(h / rows)
        for c in range(cols):
            cell = tbl.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            st = styles.get((r, c), {})
            head = r == 0
            p = cell.text_frame.paragraphs[0]
            cell.text_frame.word_wrap = True
            color = WHITE if head else st.get("color", INK)
            bold = head or st.get("bold", False) or (first_bold and c == 0)
            run(p, str(data[r][c]), st.get("size", size), bold=bold, color=color)
            p.alignment = PP_ALIGN.CENTER if (head or c >= center_from) else PP_ALIGN.LEFT
            cell.fill.solid()
            cell.fill.fore_color.rgb = head_fill if head else (st.get("fill") or (CARD if r % 2 else WHITE))
    return gs


def arrow(slide, x1, y1, x2, y2, color=TEAL):
    c = slide.shapes.add_connector(1, x1, y1, x2, y2)
    c.line.color.rgb = color; c.line.width = Pt(2)
    ln = c.line._get_or_add_ln()
    tail = etree.SubElement(ln, qn("a:tailEnd"))
    tail.set("type", "triangle"); tail.set("w", "med"); tail.set("len", "med")


def stat(slide, l, t, w, h, big, label, color=TEAL):
    rect(slide, l, t, w, h, CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    rect(slide, l, t + Inches(0.15), Inches(0.07), h - Inches(0.3), color)
    text(slide, big, l + Inches(0.2), t + Inches(0.08), w - Inches(0.3), Inches(0.75), size=28, bold=True,
         color=color, anchor=MSO_ANCHOR.MIDDLE)
    text(slide, label, l + Inches(0.2), t + Inches(0.8), w - Inches(0.3), h - Inches(0.85), size=16,
         color=INK)


def new():
    return prs.slides.add_slide(BLANK)


# =============================================================================
# 1. BÌA
# =============================================================================
s = new(); TITLES.append("Trang bìa")
rect(s, 0, 0, SW, SH, NAVY)
rect(s, Inches(0.8), Inches(1.15), Inches(0.1), Inches(4.35), TEAL)
s.shapes.add_picture(LOGO, Inches(11.2), Inches(0.55), height=Inches(1.15))
text(s, "VIỆN SAU ĐẠI HỌC  •  TRƯỜNG ĐẠI HỌC QUỐC TẾ SÀI GÒN", Inches(1.15), Inches(0.75), Inches(9.5),
     Inches(0.4), size=14, bold=True, color=TEAL)
text(s, "BÁO CÁO ĐỀ TÀI MÔN HỌC", Inches(1.15), Inches(1.15), Inches(9.5), Inches(0.4), size=14,
     color=RGBColor(0xB8, 0xC4, 0xD6))
text(s, "Đánh giá và so sánh\ncác mô hình theo dõi tri thức\ndựa trên học sâu", Inches(1.15), Inches(1.7),
     Inches(10.5), Inches(2.6), size=40, bold=True, color=WHITE)
text(s, "DKT (2015)   ·   GKT (2019)   ·   AKT (2020)", Inches(1.15), Inches(4.35), Inches(10), Inches(0.6),
     size=24, color=TEAL, bold=True)
tf = tbox(s, Inches(1.15), Inches(5.25), Inches(5.6), Inches(1.6), margin=0)
for i, (k, v) in enumerate([("Học viên thực hiện", "Nông Văn Tình"), ("Mã học viên", "8480101250028"),
                            ("Chuyên ngành", "Khoa học Máy tính (Cao học)")]):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.space_after = Pt(4)
    run(p, k + ": ", 16, color=RGBColor(0xB8, 0xC4, 0xD6)); run(p, v, 16, bold=True, color=WHITE)
tf = tbox(s, Inches(7.0), Inches(5.25), Inches(5.8), Inches(1.6), margin=0)
p = tf.paragraphs[0]; p.space_after = Pt(4)
run(p, "Giảng viên hướng dẫn: ", 16, color=RGBColor(0xB8, 0xC4, 0xD6)); run(p, "TS. Trương Hải Bằng", 16, bold=True, color=WHITE)
p = tf.add_paragraph()
run(p, "Thành phố Hồ Chí Minh, tháng 8 năm 2026", 16, color=RGBColor(0xB8, 0xC4, 0xD6))
rect(s, 0, SH - Inches(0.08), SW, Inches(0.08), TEAL)

# =============================================================================
# 1b. MỤC LỤC
# =============================================================================
s = new()
title(s, "Nội dung trình bày", "Mục lục")
toc_items = [
    ("01", "Bối cảnh và mục tiêu nghiên cứu", "Bài toán theo dõi tri thức, khoảng trống, ba câu hỏi nghiên cứu", TEAL),
    ("02", "Ba thế hệ mô hình", "DKT (2015), GKT (2019) và AKT (2020): cơ chế, ưu điểm, hạn chế", TEAL),
    ("03", "Dữ liệu và phương pháp", "Bốn bộ dữ liệu, đường ống dùng chung, thước đo, giao thức thống kê", TEAL),
    ("04", "Kết quả chính", "So sánh AUC trên bốn bộ dữ liệu và kiểm định ý nghĩa", GREEN),
    ("05", "Phân tích ba câu hỏi nghiên cứu", "RQ1 độ dài chuỗi, RQ2 đồ thị khái niệm, RQ3 cơ chế chú ý", GREEN),
    ("06", "Chi phí và hạn chế", "Ba trục chi phí, giới hạn 4 GB VRAM, phạm vi đã điều chỉnh", ORANGE),
    ("07", "Kết luận và hướng phát triển", "Đóng góp chính, khuyến nghị chọn mô hình theo đặc thù dữ liệu", ORANGE),
]
for i, (num, head, sub, col) in enumerate(toc_items):
    col_i, row_i = i // 4, i % 4
    x = Inches(0.6) + Inches(6.2) * col_i
    yy = Inches(1.75) + Inches(1.25) * row_i
    rect(s, x, yy, Inches(5.95), Inches(1.1), CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1)
    rect(s, x, yy, Inches(1.0), Inches(1.1), col, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1)
    text(s, num, x, yy, Inches(1.0), Inches(1.1), size=24, bold=True, color=WHITE, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE)
    text(s, head, x + Inches(1.15), yy + Inches(0.1), Inches(4.7), Inches(0.45), size=18, bold=True, color=NAVY)
    text(s, sub, x + Inches(1.15), yy + Inches(0.55), Inches(4.7), Inches(0.5), size=14, color=GRAY)
rect(s, Inches(6.8), Inches(5.5), Inches(5.95), Inches(1.1), CARD2, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1)
text(s, "Mọi số liệu trên slide được lấy từ báo cáo và sinh tự động từ tệp kết quả thực nghiệm (306 lượt huấn luyện, 41,7 giờ GPU).",
     Inches(6.95), Inches(5.5), Inches(5.65), Inches(1.1), size=14, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)

# =============================================================================
# 2. BỐI CẢNH VÀ MỤC TIÊU
# =============================================================================
s = new()
title(s, "Bối cảnh và mục tiêu nghiên cứu", "Mở đầu")
l, y, w, h = card(s, Inches(0.6), Inches(1.7), Inches(6.1), Inches(2.75), "Bài toán theo dõi tri thức (Knowledge Tracing)")
text(s, "Từ lịch sử X₁:ₜ, ước lượng xác suất trả lời đúng câu kế tiếp:", l, y, w, Inches(0.4), size=15)
rect(s, l, y + Inches(0.42), w, Inches(0.55), WHITE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.15)
text(s, "ŷₜ₊₁ = P( aₜ₊₁ = 1  |  qₜ₊₁ , X₁:ₜ )", l, y + Inches(0.42), w, Inches(0.55), size=20, bold=True,
     color=NAVY, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
bullets(s, ["Mức thành thạo là biến **tiềm ẩn**, chỉ thấy qua đúng hoặc sai.",
            "Khái niệm **không độc lập**; chuỗi dài và lệch (trung vị 20 tới 634 tương tác)."],
        l, y + Inches(1.05), w, Inches(1.0), size=15, gap=3)
l, y, w, h = card(s, Inches(0.6), Inches(4.6), Inches(6.1), Inches(2.35), "Vì sao cần so sánh có kiểm soát", accent=ORANGE)
bullets(s, ["Ba cột mốc **DKT (2015), GKT (2019), AKT (2020)** thường chỉ được so bằng **con số công bố** từ các bài báo dùng giao thức khác nhau.",
            "pyKT (2022): nhiều công bố **rò rỉ dữ liệu** và **không tái lập được**.",
            "Chi phí thường chỉ báo cáo bằng **một trục** (số tham số)."],
        l, y, w, h, size=15, gap=3)
l, y, w, h = card(s, Inches(6.95), Inches(1.7), Inches(5.8), Inches(2.75), "Mục tiêu")
bullets(s, ["Cài đặt lại ba mô hình trên **một khung làm việc thống nhất**.",
            "Đo đối sánh **AUC, ACC, RMSE** cùng **thời gian, VRAM, số tham số**; nhiều seed, nhiều fold, có kiểm định.",
            "Ba thí nghiệm biến thiên: **thành phần nào tạo khác biệt, ở loại dữ liệu nào**."],
        l, y, w, h, size=15, gap=4)
l, y, w, h = card(s, Inches(6.95), Inches(4.6), Inches(5.8), Inches(2.35), "Ba câu hỏi nghiên cứu", accent=GREEN)
for i, (k, v) in enumerate([("RQ1", "Chất lượng phụ thuộc **độ dài lịch sử** tới đâu?"),
                            ("RQ2", "**Đồ thị khái niệm** đóng góp bao nhiêu vào GKT?"),
                            ("RQ3", "Thành phần nào của AKT (**nhúng Rasch**, **chú ý suy giảm**) tạo ra chất lượng?")]):
    yy = y + Inches(0.52) * i
    rect(s, l, yy + Inches(0.06), Inches(0.7), Inches(0.38), GREEN, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.3)
    text(s, k, l, yy + Inches(0.06), Inches(0.7), Inches(0.38), size=13, bold=True, color=WHITE,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, v, l + Inches(0.8), yy, w - Inches(0.8), Inches(0.5), size=15, anchor=MSO_ANCHOR.MIDDLE)

# =============================================================================
# 3. BA MÔ HÌNH
# =============================================================================
s = new()
title(s, "Ba thế hệ mô hình, ba giả định khác nhau", "Cơ sở lý thuyết")
models = [
    ("DKT", "Piech và cộng sự, 2015", TEAL,
     "Một mạng **LSTM** duy nhất; toàn bộ tri thức người học nén vào **một vector trạng thái** hₜ.",
     "Không cần khai báo cấu trúc tri thức trước.",
     "Các khái niệm bị dồn vào một trạng thái; **suy giảm trí nhớ** trên chuỗi dài.",
     "Quá khứ nén được vào vector cố định"),
    ("GKT", "Nakagawa và cộng sự, 2019", ORANGE,
     "Mạng nơ ron đồ thị: **một trạng thái riêng cho mỗi khái niệm**, truyền thông điệp trên đồ thị G = (V, E) rồi cập nhật bằng GRU.",
     "Nắm quan hệ tiền đề; giải thích tốt hơn.",
     "Ma trận kề là **đầu vào**; bộ nhớ **O(C)**; vòng lặp tuần tự.",
     "Đồ thị cho trước là đúng và hữu ích"),
    ("AKT", "Ghosh và cộng sự, 2020", GREEN,
     "Bỏ hồi quy, dùng **chú ý đơn điệu** suy giảm theo khoảng cách nhận biết ngữ cảnh; **nhúng Rasch** cho độ khó từng câu hỏi.",
     "Giữ toàn bộ quá khứ; xử lý chuỗi dài tốt.",
     "Bộ nhớ chú ý **O(L²)**; số tham số lớn hơn khoảng một bậc.",
     "Suy giảm “nhận biết ngữ cảnh” xứng với chi phí"),
]
cw = Inches(3.95)
for i, (nm, yr, col, mech, plus, minus, assume) in enumerate(models):
    x = Inches(0.6) + (cw + Inches(0.15)) * i
    l, y, w, h = card(s, x, Inches(1.7), cw, Inches(4.6), accent=col)
    text(s, nm, l, y - Inches(0.05), Inches(1.3), Inches(0.6), size=30, bold=True, color=col)
    text(s, yr, l + Inches(1.1), y + Inches(0.12), w - Inches(1.1), Inches(0.4), size=13, color=GRAY, italic=True)
    text(s, "Cơ chế", l, y + Inches(0.62), w, Inches(0.3), size=13, bold=True, color=GRAY)
    text(s, mech, l, y + Inches(0.87), w, Inches(1.45), size=16)
    text(s, "Ưu điểm", l, y + Inches(2.4), w, Inches(0.3), size=13, bold=True, color=GRAY)
    text(s, plus, l, y + Inches(2.65), w, Inches(0.6), size=16)
    text(s, "Hạn chế", l, y + Inches(3.32), w, Inches(0.3), size=13, bold=True, color=GRAY)
    text(s, minus, l, y + Inches(3.57), w, Inches(0.95), size=16)
# hàng giả định
rect(s, Inches(0.6), Inches(6.42), Inches(12.15), Inches(0.58), CARD2, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.2)
text(s, "**Giả định bị nghi ngờ →**   DKT: quá khứ nén được vào vector cố định (RQ1)   ·   GKT: đồ thị cho trước hữu ích (RQ2)   ·   AKT: suy giảm nhận biết ngữ cảnh xứng chi phí (RQ3)",
     Inches(0.75), Inches(6.42), Inches(11.9), Inches(0.58), size=14, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)

# =============================================================================
# 4. DỮ LIỆU VÀ PHƯƠNG PHÁP
# =============================================================================
s = new()
title(s, "Bốn bộ dữ liệu và phương pháp thực nghiệm", "Phương pháp")
data = [
    ["Bộ dữ liệu", "Học sinh", "Tương tác", "Khái niệm", "Câu hỏi", "Tỉ lệ đúng", "Trung vị chuỗi", "Đặc điểm"],
    ["ASSISTments2009", "3.884", "337.550", "123", "17.751", "0,6534", "26", "Ít lượt mỗi câu hỏi"],
    ["ASSISTments2017", "1.708", "942.785", "102", "3.162", "0,3727", "441", "Nhãn lệch về phía sai"],
    ["Statics2011", "333", "189.292", "98", "1.223", "0,7654", "634", "Chuỗi rất dài"],
    ["Junyi Academy *", "191.874", "25.853.389", "722", "2.835", "0,8288", "20", "Đồ thị chuyên gia"],
]
table(s, data, Inches(0.6), Inches(1.7), Inches(12.15), Inches(2.3),
      widths=[2.4, 1.2, 1.55, 1.3, 1.15, 1.3, 1.6, 2.6], size=15,
      styles={(2, 5): {"color": RED, "bold": True}, (4, 5): {"color": GREEN, "bold": True},
              (3, 6): {"bold": True, "color": TEAL}, (4, 6): {"bold": True, "color": TEAL}})
note(s, "* Thống kê toàn benchmark; huấn luyện trên mẫu con 20.000 học sinh vì giới hạn 4 GB VRAM. Tỉ lệ đúng trải từ 0,37 tới 0,83 nên ACC không so chéo được; AUC là thước đo chính.",
     Inches(4.05))
# ba thẻ phương pháp
l, y, w, h = card(s, Inches(0.6), Inches(4.6), Inches(3.95), Inches(2.3), "Đường ống dùng chung")
bullets(s, ["Chuỗi theo người học, cửa sổ **200 bước**.",
            "Chia **theo người học**: 20 % kiểm tra, còn lại **5 fold**, ghi ra tệp một lần.",
            "Ba mô hình qua **cùng một vòng lặp huấn luyện**."],
        l, y, w, h, size=15, gap=3)
l, y, w, h = card(s, Inches(4.7), Inches(4.6), Inches(3.95), Inches(2.3), "Thước đo", accent=GREEN)
bullets(s, ["**AUC** chính; **ACC** kèm mức đoán đa số; **RMSE**.",
            "Chi phí trên **ba trục riêng**: tham số, giây mỗi epoch, đỉnh VRAM.",
            "Chỉ tính trên bước thực, loại bước đệm."],
        l, y, w, h, size=15, gap=3)
l, y, w, h = card(s, Inches(8.8), Inches(4.6), Inches(3.95), Inches(2.3), "Giao thức chạy và thống kê", accent=ORANGE)
bullets(s, ["**3 seed × 5 fold** mỗi ô; siêu tham số theo bài báo gốc.",
            "Kiểm định **t ghép cặp và Wilcoxon**, hiệu chỉnh **Holm**, hệ số **dᵣ**.",
            "Một laptop, GPU **RTX 3050 Ti 4 GB**."],
        l, y, w, h, size=15, gap=3)

# =============================================================================
# 5. KẾT QUẢ CHÍNH
# =============================================================================
s = new()
title(s, "Kết quả chính trên bốn bộ dữ liệu", "Kết quả")
data = [
    ["Bộ dữ liệu", "DKT", "GKT *", "AKT", "ACC đoán đa số", "ΔAUC (AKT trừ DKT)", "dᵣ", "p (Holm)"],
    ["ASSISTments2009", "0,8200", "0,8257", "0,8228", "0,6661", "+0,0028", "1,21", "0,0009"],
    ["ASSISTments2017", "0,7214", "0,7391", "0,7413", "0,6272", "+0,0199", "19,06", "0,0002"],
    ["Statics2011", "0,7582", "0,7653", "0,8036", "0,7477", "+0,0455", "10,11", "0,0002"],
    ["Junyi Academy", "0,7912", "không chạy", "0,8058", "0,8323", "+0,0146", "17,50", "0,0002"],
]
table(s, data, Inches(0.6), Inches(1.7), Inches(12.15), Inches(2.45),
      widths=[2.3, 1.15, 1.35, 1.15, 1.6, 1.9, 1.0, 1.2], size=16,
      styles={(2, 3): {"bold": True, "color": GREEN}, (3, 3): {"bold": True, "color": GREEN},
              (4, 3): {"bold": True, "color": GREEN}, (4, 2): {"color": RED},
              (1, 6): {"bold": True, "color": RED}, (3, 5): {"bold": True, "color": GREEN}})
note(s, "AUC trên tập kiểm tra, trung bình qua các lượt chạy (DKT và AKT: 3 × 5; * GKT: 1 seed × 3 fold, không kiểm định). ACC tốt nhất trên Junyi (0,8545) chỉ hơn mức đoán đa số 2,2 điểm phần trăm. Nguồn: Bảng 4.2 và 4.3 của báo cáo.",
     Inches(4.17))
stat(s, Inches(0.6), Inches(4.95), Inches(3.95), Inches(1.95), "4 / 4 bộ dữ liệu",
     "AKT tốt hơn DKT; cả bốn khác biệt **có ý nghĩa thống kê** sau hiệu chỉnh Holm.", color=GREEN)
stat(s, Inches(4.7), Inches(4.95), Inches(3.95), Inches(1.95), "16,5 lần",
     "Khoảng cách chênh từ +0,0028 tới +0,0455 AUC; dᵣ trên ASSISTments2009 nhỏ hơn gần một bậc độ lớn.", color=ORANGE)
stat(s, Inches(8.8), Inches(4.95), Inches(3.95), Inches(1.95), "Chưa kết luận",
     "GKT cao nhất trên ASSISTments2009 nhưng chỉ có một seed, **không được coi là thắng**.", color=GRAY)

# =============================================================================
# 6. PHÂN TÍCH SÂU RQ1, RQ2, RQ3
# =============================================================================
s = new()
title(s, "Ba câu hỏi nghiên cứu: một xác nhận và hai kết quả âm", "Phân tích")
cw = Inches(3.95)


def rq_card(x, head, accent, tdata, widths, tnote, items, verdict, tsize=14):
    l, y, w, h = card(s, x, Inches(1.7), cw, Inches(5.2), head, accent=accent)
    th = Inches(0.4) * len(tdata)
    table(s, tdata, l, y, w, th, widths=widths, size=tsize, head_fill=accent)
    note(s, tnote, y + th + Inches(0.02), l, w)
    bullets(s, items, l, y + th + Inches(0.38), w, Inches(3.8) - th, size=14, gap=3)
    rect(s, l, Inches(6.2), w, Inches(0.55), CARD2, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.2)
    text(s, verdict, l + Inches(0.1), Inches(6.2), w - Inches(0.2), Inches(0.55), size=14, color=NAVY,
         anchor=MSO_ANCHOR.MIDDLE)


rq_card(Inches(0.6), "RQ1 · Độ dài lịch sử", TEAL,
        [["Bộ dữ liệu", "Δ DKT", "Δ AKT"], ["ASSIST2009", "+0,0057", "+0,0184"],
         ["Statics2011", "+0,0062", "+0,0341"], ["Junyi", "+0,0005", "+0,0023"]],
        [1.9, 1.0, 1.0], "Δ AUC: cửa sổ 200 so với 50 bước",
        ["AKT thu được từ lịch sử dài **gấp 3 đến 5,5 lần** DKT.",
         "Ở cửa sổ 50 bước, **DKT còn thắng AKT** trên ASSISTments2009 (0,8147 so với 0,8030).",
         "Statics2011: AKT suy giảm theo vị trí ít hơn DKT khoảng **45 %**."],
        "Ưu thế của AKT là ưu thế **có điều kiện**: chuỗi phải đủ dài.")
rq_card(Inches(4.7), "RQ2 · Đồ thị khái niệm", ORANGE,
        [["Bộ dữ liệu", "Mật độ ρ", "Δ AUC"], ["ASSIST2009", "0,26 → 0,99", "+0,0016"],
         ["Statics2011", "0,10 → 0,99", "+0,0016"]],
        [1.6, 1.4, 1.0], "GKT: đồ thị thưa so với dày; 0 nút cô lập",
        ["Mật độ tăng **hơn mười lần**, AUC chỉ dịch **0,0016**, nằm trong độ lệch chuẩn.",
         "GKT vẫn vượt DKT (+0,006 tới +0,018), nhưng phần đó đến từ **trạng thái riêng cho mỗi khái niệm**, không từ đồ thị.",
         "Nhánh đồ thị chuyên gia trên Junyi **chưa trả lời được**."],
        "**Kết quả âm 1:** truyền thông điệp vẫn chạy, chỉ không đóng góp.")
rq_card(Inches(8.8), "RQ3 · Cơ chế chú ý của AKT", GREEN,
        [["Bỏ thành phần", "ASSIST09", "ASSIST17", "Statics"],
         ["Nhúng Rasch", "−0,0063", "−0,0497", "−0,0533"],
         ["Suy giảm k.cách", "−0,0284", "−0,0242", "−0,0123"],
         ["Ngữ cảnh", "+0,0013", "+0,0153", "−0,0017"]],
        [1.45, 0.85, 0.85, 0.8], "Δ AUC so với AKT đầy đủ (3 × 5)",
        ["Nhúng Rasch: đóng góp **tỉ lệ thuận với số lượt trên mỗi câu hỏi**.",
         "Suy giảm theo khoảng cách: **hữu ích ở mọi bộ**.",
         "Khoảng cách nhận biết ngữ cảnh: thay bằng **vị trí thô** còn tốt hơn **+0,0153** trên ASSISTments2017."],
        "**Kết quả âm 2:** phần đắt nhất của AKT không xứng chi phí.", tsize=12)

# =============================================================================
# 7. CHI PHÍ VÀ HẠN CHẾ
# =============================================================================
s = new()
title(s, "Chi phí tính toán và phạm vi thực nghiệm đã điều chỉnh", "Chi phí và hạn chế")
l, y, w, h = card(s, Inches(0.6), Inches(1.7), Inches(6.4), Inches(5.2), "Ba trục chi phí xếp hạng ba mô hình khác nhau")
table(s, [["Mô hình", "Số tham số", "Giây / epoch", "Đỉnh VRAM (MiB)", "Phút / fold"],
          ["DKT", "118.124", "0,55", "190", "0,2"],
          ["GKT", "178.301", "156,19", "2.157", "79,1"],
          ["AKT", "2.122.353", "12,20", "865", "7,7"]],
      l, y, w, Inches(1.75), widths=[1.1, 1.5, 1.4, 1.7, 1.2], size=16,
      styles={(3, 1): {"bold": True, "color": RED}, (2, 2): {"bold": True, "color": RED},
              (2, 3): {"bold": True, "color": RED}})
note(s, "Trên ASSISTments2009. Nguồn: Bảng 4.4 của báo cáo.", y + Inches(1.78), l, w)
bullets(s, ["**Số tham số:** DKT < GKT ≪ AKT; AKT lớn hơn GKT khoảng **12 lần**.",
            "**Thời gian:** DKT < AKT ≪ GKT; GKT chậm hơn AKT khoảng **13 lần**.",
            "**Bộ nhớ:** DKT < AKT < GKT; trục quyết định mô hình có chạy được hay không.",
            "Nguyên nhân ở **hình dạng phép tính**: chú ý song song cả chuỗi, GKT lặp tuần tự 200 bước."],
        l, y + Inches(2.2), w, Inches(2.8), size=15, gap=4)
# hạn chế
l, y, w, h = card(s, Inches(7.25), Inches(1.7), Inches(5.5), Inches(5.2), "Hạn chế, phát biểu rõ", accent=ORANGE)
stat_items = [
    ("4 GB VRAM", "Một laptop RTX 3050 Ti; **306 lượt**, **41,7 giờ GPU** (AKT 24,6; GKT 16,4; DKT 0,7)."),
    ("GKT: 1 × 3", "Chỉ 1 seed × 3 fold ở mọi bộ; mọi phát biểu về GKT là **chiều hướng**, không kèm giá trị p."),
    ("GKT trên Junyi: bỏ", "722 khái niệm, bộ nhớ O(C); khoảng **15,6 giờ mỗi fold**, cả ô khoảng 78 giờ. Kéo theo mất **nhánh đồ thị chuyên gia của RQ2**."),
    ("Chưa đối chiếu pyKT", "AUC tuyệt đối không so được với số công bố do tiền xử lý khác; không quét siêu tham số; chỉ đánh giá ngoại tuyến."),
]
for i, (k, v) in enumerate(stat_items):
    yy = y + Inches(1.05) * i
    rect(s, l, yy + Inches(0.08), Inches(1.75), Inches(0.75), ORANGE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.15)
    text(s, k, l, yy + Inches(0.08), Inches(1.75), Inches(0.75), size=14, bold=True, color=WHITE,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, v, l + Inches(1.9), yy, w - Inches(1.9), Inches(1.0), size=14, anchor=MSO_ANCHOR.MIDDLE)

# =============================================================================
# 8. KẾT LUẬN, ĐÓNG GÓP VÀ HƯỚNG PHÁT TRIỂN
# =============================================================================
s = new()
title(s, "Kết luận, đóng góp và hướng phát triển", "Kết luận")
rect(s, Inches(0.6), Inches(1.7), Inches(12.15), Inches(1.0), NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.15)
text(s, "Khoảng cách giữa các mô hình theo dõi tri thức phụ thuộc **đặc điểm dữ liệu** mạnh hơn phụ thuộc **kiến trúc**. Hãy xem phân bố độ dài chuỗi và số lượt trả lời trên mỗi câu hỏi trước bảng xếp hạng.",
     Inches(0.85), Inches(1.7), Inches(11.65), Inches(1.0), size=17, color=WHITE, anchor=MSO_ANCHOR.MIDDLE,
     bold_color=RGBColor(0x7F, 0xDB, 0xE3))
cw = Inches(3.95)
l, y, w, h = card(s, Inches(0.6), Inches(2.9), cw, Inches(4.0), "Đóng góp chính", accent=TEAL)
bullets(s, ["**So sánh có kiểm soát** đầu tiên của ba thế hệ trên cùng đường ống, phép chia và phần cứng; **306 lượt** huấn luyện, số liệu sinh tự động.",
            "**Kết luận phụ thuộc dữ liệu:** AKT hơn DKT trên cả bốn bộ nhưng khoảng cách chênh **16 lần**.",
            "**Chi phí là một kết quả:** ba trục xếp hạng khác nhau; mô hình nhỏ hơn 12 lần lại chậm hơn 13 lần.",
            "**Hai kết quả âm** nhờ ablation ba bậc: đồ thị của GKT và khoảng cách ngữ cảnh của AKT."],
        l, y, w, h, size=14, gap=4)
l, y, w, h = card(s, Inches(4.7), Inches(2.9), cw, Inches(4.0), "Khuyến nghị chọn mô hình", accent=GREEN)
table(s, [["Đặc thù dữ liệu", "Chọn"],
          ["Chuỗi dài, trung vị ≥ 100", "AKT"],
          ["Chuỗi ngắn, trung vị ≤ 30", "DKT"],
          ["Nhiều lượt mỗi câu hỏi", "AKT, giữ Rasch"],
          ["Có đồ thị khái niệm", "GKT: chưa đủ lý do"],
          ["Nhiều khái niệm, GPU nhỏ", "Tránh GKT"]],
      l, y, w, Inches(2.3), widths=[2.05, 1.6], size=12, head_fill=GREEN,
      styles={(r, 1): {"bold": True, "color": NAVY} for r in range(1, 6)})
note(s, "Chỉ đo chi phí huấn luyện, chưa đo chi phí suy luận.", y + Inches(2.6), l, w)
l, y, w, h = card(s, Inches(8.8), Inches(2.9), cw, Inches(4.0), "Hướng phát triển", accent=ORANGE)
bullets(s, ["**Hoàn thành nhánh đồ thị chuyên gia của RQ2** trên GPU từ 12 GB, thêm biến thể **đồ thị rỗng**.",
            "**Kiểm chứng kết quả âm về khoảng cách ngữ cảnh** trên simpleKT, LPKT.",
            "**Dựng lại đối chiếu với pyKT** trên tiền xử lý khớp quy ước.",
            "Đo **chi phí suy luận**, hiệu chuẩn xác suất, tính công bằng; tiến tới thử nghiệm A/B thực tế."],
        l, y, w, h, size=14, gap=4)

# =============================================================================
# 10. CẢM ƠN
# =============================================================================
s = new(); TITLES.append("Cảm ơn và hỏi đáp")
rect(s, 0, 0, SW, SH, NAVY)
rect(s, Inches(0.8), Inches(2.0), Inches(0.1), Inches(3.0), TEAL)
s.shapes.add_picture(LOGO, Inches(11.2), Inches(0.55), height=Inches(1.15))
text(s, "Xin trân trọng cảm ơn", Inches(1.15), Inches(2.0), Inches(10), Inches(1.2), size=44, bold=True, color=WHITE)
text(s, "Kính mong nhận được câu hỏi và góp ý của Hội đồng, thầy cô và các bạn.", Inches(1.15), Inches(3.2),
     Inches(10.5), Inches(0.7), size=22, color=TEAL)
text(s, "Đánh giá và so sánh các mô hình theo dõi tri thức dựa trên học sâu (DKT, GKT, AKT)\n"
        "Học viên: Nông Văn Tình   ·   Mã học viên: 8480101250028\n"
        "Giảng viên hướng dẫn: TS. Trương Hải Bằng   ·   Thành phố Hồ Chí Minh, tháng 8 năm 2026",
     Inches(1.15), Inches(4.1), Inches(11), Inches(1.6), size=16, color=RGBColor(0xB8, 0xC4, 0xD6))
text(s, "Mã nguồn, dữ liệu đã xử lý và toàn bộ tệp kết quả được lưu trong kho mã nguồn của đề tài.",
     Inches(1.15), Inches(5.8), Inches(11), Inches(0.5), size=14, color=RGBColor(0x8A, 0x9B, 0xB5), italic=True)
rect(s, 0, SH - Inches(0.08), SW, Inches(0.08), TEAL)

# ------------------------------------------------------------------ footer ---
n = len(prs.slides)
for i, sl in enumerate(prs.slides, 1):
    if i in (1, n):
        continue
    footer(sl, i, n)
prs.save(OUT)
print("Đã lưu:", OUT, "| số slide:", n)
for i, t in enumerate(TITLES, 1):
    print(f"{i:2d}. {t}")
