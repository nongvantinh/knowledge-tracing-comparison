# -*- coding: utf-8 -*-
"""Dựng bộ slide thuyết trình (.pptx) cho đề tài so sánh DKT, GKT và AKT.

Mọi số liệu lấy từ reports/latex (chapters/*.tex, tables/*.tex, slides/numbers.tex).
Chạy:  python3 reports/slides/make_pptx.py
"""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
import os, re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ASSETS = os.path.join(HERE, "pptx_assets")
FIG = os.path.join(ROOT, "figures")
LOGO = os.path.join(ROOT, "latex", "image", "logo.png")
OUT = os.path.join(HERE, "slides_DKT_GKT_AKT.pptx")

# ---------------------------------------------------------------- màu sắc ----
NAVY = RGBColor(0x1F, 0x38, 0x64)
BLUE = RGBColor(0x2E, 0x75, 0xB6)
GRAY = RGBColor(0x59, 0x59, 0x59)
LIGHT = RGBColor(0xF2, 0xF2, 0xF2)
LINE = RGBColor(0xBF, 0xBF, 0xBF)
RED = RGBColor(0xC0, 0x00, 0x00)
GREEN = RGBColor(0x2E, 0x7D, 0x32)
ORANGE = RGBColor(0xC5, 0x5A, 0x11)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLACK = RGBColor(0x20, 0x20, 0x20)
FONT = "Arial"

SHORT_TITLE = "Đánh giá và so sánh DKT, GKT và AKT"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
SW, SH = prs.slide_width, prs.slide_height

TITLES = []  # để in mục lục cuối cùng


# ---------------------------------------------------------------- tiện ích ---
def _run(par, text, size, bold=False, color=BLACK, italic=False):
    r = par.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    return r


def add_rich(par, text, size, color=BLACK, bold_all=False):
    """Đoạn văn với các phần **đậm**."""
    parts = re.split(r"(\*\*.+?\*\*)", text)
    for p in parts:
        if not p:
            continue
        if p.startswith("**") and p.endswith("**"):
            _run(par, p[2:-2], size, bold=True, color=color)
        else:
            _run(par, p, size, bold=bold_all, color=color)


def textbox(slide, left, top, width, height, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.08)
    tf.margin_top = tf.margin_bottom = Inches(0.04)
    return tb, tf


def add_title(slide, title, sub=None):
    TITLES.append(title)
    # thanh màu bên trái tiêu đề
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.45), Inches(0.38),
                                 Inches(0.12), Inches(0.75))
    bar.fill.solid(); bar.fill.fore_color.rgb = BLUE; bar.line.fill.background()
    tb, tf = textbox(slide, Inches(0.7), Inches(0.28), Inches(12.2), Inches(0.95),
                     anchor=MSO_ANCHOR.MIDDLE)
    p = tf.paragraphs[0]
    _run(p, title, 30, bold=True, color=NAVY)
    if sub:
        p2 = tf.add_paragraph()
        _run(p2, sub, 18, color=GRAY, italic=True)
    ln = slide.shapes.add_connector(1, Inches(0.45), Inches(1.25), SW - Inches(0.45), Inches(1.25))
    ln.line.color.rgb = LINE
    ln.line.width = Pt(1)


def add_footer(slide, idx, total):
    tb, tf = textbox(slide, Inches(0.45), SH - Inches(0.45), Inches(8), Inches(0.35))
    _run(tf.paragraphs[0], SHORT_TITLE, 11, color=GRAY)
    tb2, tf2 = textbox(slide, SW - Inches(2.0), SH - Inches(0.45), Inches(1.55), Inches(0.35))
    p = tf2.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    _run(p, f"{idx} / {total}", 12, color=GRAY)


def bullets(slide, items, left, top, width, height, size=18, gap=6, color=BLACK):
    """items: chuỗi hoặc (chuỗi, cấp). Cấp 0 dùng chấm tròn, cấp 1 dùng gạch ngang ngắn."""
    tb, tf = textbox(slide, left, top, width, height)
    first = True
    for it in items:
        text, lvl = (it, 0) if isinstance(it, str) else it
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(gap)
        indent = "      " * lvl
        marker = "▪ " if lvl == 0 else "– "
        marker = "▪ " if lvl == 0 else "◦ "
        _run(p, indent + marker, size - (2 if lvl else 0), color=BLUE if lvl == 0 else GRAY)
        add_rich(p, text, size - (2 if lvl else 0), color=color)
    return tb


def para(slide, text, left, top, width, height, size=18, color=BLACK, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, bold=False, italic=False):
    tb, tf = textbox(slide, left, top, width, height, anchor=anchor)
    p = tf.paragraphs[0]
    p.alignment = align
    if bold or italic:
        _run(p, text, size, bold=bold, color=color, italic=italic)
    else:
        add_rich(p, text, size, color=color)
    return tb


def callout(slide, text, left, top, width, height, size=18, fill=LIGHT, border=BLUE,
            color=BLACK, bold=False):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    sh.adjustments[0] = 0.08
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = border; sh.line.width = Pt(1.5)
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.15)
    tf.margin_top = tf.margin_bottom = Inches(0.08)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    add_rich(p, text, size, color=color, bold_all=bold)
    return sh


def box(slide, text, left, top, width, height, size=16, fill=LIGHT, border=NAVY, color=BLACK,
        bold_first=True, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    sh = slide.shapes.add_shape(shape, left, top, width, height)
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = 0.1
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = border; sh.line.width = Pt(1.25)
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.08)
    tf.margin_top = tf.margin_bottom = Inches(0.05)
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        add_rich(p, ln, size, color=color, bold_all=(bold_first and i == 0))
    return sh


def arrow(slide, x1, y1, x2, y2, color=NAVY):
    c = slide.shapes.add_connector(1, x1, y1, x2, y2)
    c.line.color.rgb = color
    c.line.width = Pt(2)
    # đầu mũi tên
    ln = c.line._get_or_add_ln()
    from pptx.oxml.ns import qn
    from lxml import etree
    tail = etree.SubElement(ln, qn("a:tailEnd"))
    tail.set("type", "triangle"); tail.set("w", "med"); tail.set("len", "med")
    return c


def table(slide, data, left, top, width, height, col_widths=None, size=18,
          header=True, first_col_bold=False, align_num=True, styles=None, row_heights=None):
    """data: list các hàng (list chuỗi). styles: dict {(r,c): {'bold':..,'color':..}}"""
    rows, cols = len(data), len(data[0])
    gs = slide.shapes.add_table(rows, cols, left, top, width, height)
    tbl = gs.table
    # bỏ style mặc định có dải màu
    tblPr = tbl._tbl.tblPr
    tblPr.set("bandRow", "0"); tblPr.set("firstRow", "0")
    if col_widths:
        tot = sum(col_widths)
        for i, w in enumerate(col_widths):
            tbl.columns[i].width = int(width * w / tot)
    styles = styles or {}
    for r in range(rows):
        if row_heights:
            tbl.rows[r].height = row_heights[r] if isinstance(row_heights, list) else row_heights
        for c in range(cols):
            cell = tbl.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            txt = str(data[r][c])
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            st = styles.get((r, c), {})
            is_head = header and r == 0
            color = WHITE if is_head else st.get("color", BLACK)
            bold = is_head or st.get("bold", False) or (first_col_bold and c == 0)
            sz = st.get("size", size)
            add_rich(p, txt, sz, color=color) if not bold else _run(p, txt, sz, bold=True, color=color)
            if is_head:
                p.alignment = PP_ALIGN.CENTER
            elif c > 0 and align_num:
                p.alignment = PP_ALIGN.CENTER
            cell.fill.solid()
            if is_head:
                cell.fill.fore_color.rgb = NAVY
            elif st.get("fill"):
                cell.fill.fore_color.rgb = st["fill"]
            else:
                cell.fill.fore_color.rgb = LIGHT if r % 2 == 0 else WHITE
    return gs


def picture(slide, path, left, top, width=None, height=None):
    return slide.shapes.add_picture(path, left, top, width=width, height=height)


def source(slide, text, top=None):
    top = top or SH - Inches(0.85)
    para(slide, text, Inches(0.5), top, Inches(12.3), Inches(0.4), size=14, color=GRAY, italic=True)


def new_slide():
    return prs.slides.add_slide(BLANK)


# =============================================================================
#  1. BÌA
# =============================================================================
s = new_slide()
TITLES.append("Trang bìa")
# dải màu trên
top = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, Inches(0.25))
top.fill.solid(); top.fill.fore_color.rgb = NAVY; top.line.fill.background()
bot = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, SH - Inches(0.25), SW, Inches(0.25))
bot.fill.solid(); bot.fill.fore_color.rgb = NAVY; bot.line.fill.background()

picture(s, LOGO, Inches(6.1), Inches(0.45), height=Inches(1.05))
para(s, "VIỆN SAU ĐẠI HỌC\nTRƯỜNG ĐẠI HỌC QUỐC TẾ SÀI GÒN", Inches(1), Inches(1.55), Inches(11.33),
     Inches(0.9), size=20, color=NAVY, align=PP_ALIGN.CENTER, bold=True)
para(s, "BÁO CÁO ĐỀ TÀI MÔN HỌC", Inches(1), Inches(2.45), Inches(11.33), Inches(0.45),
     size=18, color=GRAY, align=PP_ALIGN.CENTER)
ln = s.shapes.add_connector(1, Inches(1.5), Inches(2.95), SW - Inches(1.5), Inches(2.95))
ln.line.color.rgb = BLUE; ln.line.width = Pt(1.5)
para(s, "ĐÁNH GIÁ VÀ SO SÁNH CÁC MÔ HÌNH\nTHEO DÕI TRI THỨC DỰA TRÊN HỌC SÂU\n(DKT, GKT, AKT)",
     Inches(0.8), Inches(3.0), Inches(11.73), Inches(1.75), size=32, color=NAVY,
     align=PP_ALIGN.CENTER, bold=True, anchor=MSO_ANCHOR.MIDDLE)
ln = s.shapes.add_connector(1, Inches(1.5), Inches(4.8), SW - Inches(1.5), Inches(4.8))
ln.line.color.rgb = BLUE; ln.line.width = Pt(1.5)

# thông tin hành chính, hai cột
tb, tf = textbox(s, Inches(1.6), Inches(5.0), Inches(5.2), Inches(1.7))
for i, (k, v) in enumerate([("Học viên thực hiện", "Nông Văn Tình"),
                            ("Mã học viên", "8480101250028"),
                            ("Chuyên ngành", "Khoa học Máy tính"),
                            ("Chương trình", "Cao học")]):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.space_after = Pt(4)
    _run(p, k + ": ", 18, bold=True, color=NAVY); _run(p, v, 18)
tb, tf = textbox(s, Inches(7.0), Inches(5.0), Inches(5.2), Inches(1.7))
p = tf.paragraphs[0]; p.space_after = Pt(4)
_run(p, "Giảng viên hướng dẫn: ", 18, bold=True, color=NAVY); _run(p, "TS. Trương Hải Bằng", 18)
p = tf.add_paragraph(); p.space_after = Pt(4)
_run(p, "Môn học: ", 18, bold=True, color=NAVY); _run(p, "Báo cáo đề tài môn học", 18)
para(s, "Thành phố Hồ Chí Minh, tháng 8 năm 2026", Inches(1), Inches(6.7), Inches(11.33),
     Inches(0.45), size=18, color=GRAY, align=PP_ALIGN.CENTER, italic=True)

# =============================================================================
#  2. NỘI DUNG TRÌNH BÀY
# =============================================================================
s = new_slide()
add_title(s, "Nội dung trình bày")
left_items = [
    ("**Phần 1. Mở đầu**", 0),
    ("Lý do chọn đề tài và mục tiêu nghiên cứu", 1),
    ("**Phần 2. Cơ sở lý thuyết và tổng quan**", 0),
    ("Bài toán theo dõi tri thức", 1),
    ("Ba thế hệ mô hình DKT, GKT và AKT", 1),
    ("Khoảng trống và câu hỏi nghiên cứu", 1),
    ("**Phần 3. Phương pháp nghiên cứu**", 0),
    ("Quy trình tổng thể, bốn bộ dữ liệu", 1),
    ("Tiền xử lý, chia tập, đồ thị khái niệm", 1),
    ("Thiết kế thực nghiệm, thước đo, phạm vi", 1),
]
right_items = [
    ("**Phần 4. Kết quả thực nghiệm**", 0),
    ("Kết quả so sánh chính và kiểm định", 1),
    ("RQ1: độ dài chuỗi", 1),
    ("RQ2: đồ thị khái niệm", 1),
    ("RQ3: cơ chế chú ý của AKT", 1),
    ("Chi phí tính toán", 1),
    ("**Phần 5. Thảo luận và kết luận**", 0),
    ("Khuyến nghị chọn mô hình, đóng góp", 1),
    ("Hạn chế, hướng phát triển, kết luận", 1),
    ("Tài liệu tham khảo, hỏi đáp", 1),
]
bullets(s, left_items, Inches(0.6), Inches(1.5), Inches(6.0), Inches(5.3), size=20, gap=5)
bullets(s, right_items, Inches(6.8), Inches(1.5), Inches(6.0), Inches(5.3), size=20, gap=5)

# =============================================================================
#  3. LÝ DO CHỌN ĐỀ TÀI VÀ MỤC TIÊU
# =============================================================================
s = new_slide()
add_title(s, "Lý do chọn đề tài và mục tiêu nghiên cứu")
para(s, "Lý do chọn đề tài", Inches(0.6), Inches(1.4), Inches(6.2), Inches(0.4), size=20, color=BLUE, bold=True)
bullets(s, [
    "Theo dõi tri thức là thành phần cốt lõi của hệ thống dạy học thông minh: dự đoán xác suất trả lời đúng câu hỏi kế tiếp từ lịch sử làm bài.",
    "Mười năm qua có ba cột mốc kiến trúc: **DKT** (2015, mạng hồi quy), **GKT** (2019, mạng nơ ron đồ thị) và **AKT** (2020, cơ chế chú ý kết hợp mô hình Rasch).",
    "Ba mô hình hầu như chỉ được so sánh bằng cách đối chiếu con số công bố giữa các bài báo dùng giao thức khác nhau; pyKT (Liu và cộng sự, 2022) chỉ ra nhiều công bố bị rò rỉ dữ liệu và không tái lập được.",
    "Còn thiếu một **so sánh có kiểm soát**: cùng đường ống, cùng phép chia, cùng phần cứng, báo cáo cả chất lượng lẫn chi phí.",
], Inches(0.6), Inches(1.85), Inches(6.3), Inches(4.8), size=18, gap=8)
para(s, "Mục tiêu nghiên cứu", Inches(7.1), Inches(1.4), Inches(5.8), Inches(0.4), size=20, color=BLUE, bold=True)
callout(s, "**Tổng quát:** hệ thống hoá lý thuyết ba thế hệ mô hình và đánh giá đối sánh bằng thực nghiệm có kiểm soát trên bốn bộ dữ liệu chuẩn, theo hai trục chất lượng dự đoán và chi phí tính toán.",
        Inches(7.1), Inches(1.85), Inches(5.7), Inches(1.6), size=17)
bullets(s, [
    "**Mục tiêu 1.** Cài đặt lại DKT, GKT và AKT trên một khung làm việc thống nhất với hợp đồng giao diện chung.",
    "**Mục tiêu 2.** Đo đối sánh AUC, ACC, RMSE cùng thời gian, bộ nhớ GPU và số tham số; nhiều seed, nhiều fold, có kiểm định thống kê.",
    "**Mục tiêu 3.** Ba thí nghiệm biến thiên trả lời ba câu hỏi nghiên cứu: thành phần nào tạo ra khác biệt, trong điều kiện dữ liệu nào.",
], Inches(7.1), Inches(3.6), Inches(5.8), Inches(3.2), size=17, gap=8)

# =============================================================================
#  4. BÀI TOÁN THEO DÕI TRI THỨC
# =============================================================================
s = new_slide()
add_title(s, "Bài toán theo dõi tri thức (Knowledge Tracing)")
callout(s, "Mỗi tương tác tại bước t là cặp  xₜ = (qₜ, aₜ),  với qₜ là câu hỏi (hoặc khái niệm) và aₜ ∈ {0, 1} là kết quả trả lời.\n"
           "Bài toán: ước lượng    ŷₜ₊₁ = P( aₜ₊₁ = 1 | qₜ₊₁, X₁:ₜ )    từ lịch sử X₁:ₜ = (x₁, …, xₜ).",
        Inches(0.6), Inches(1.45), Inches(12.1), Inches(1.35), size=19)
para(s, "Ba đặc thù khiến bài toán khác chuỗi thời gian thông thường", Inches(0.6), Inches(3.0),
     Inches(12), Inches(0.4), size=20, color=BLUE, bold=True)
w = Inches(3.9); y = Inches(3.5); h = Inches(2.2)
box(s, "Biến cần dự đoán là tiềm ẩn\nMức thành thạo không bao giờ được quan sát trực tiếp, chỉ thấy qua kết quả đúng hoặc sai. Mọi so sánh mô hình đều là so sánh gián tiếp qua dự đoán câu trả lời kế tiếp.",
    Inches(0.6), y, w, h, size=16)
box(s, "Các khái niệm không độc lập\nThành thạo phép nhân ảnh hưởng tới khả năng làm phép chia. Số khái niệm C nhỏ hơn nhiều số câu hỏi Q (Junyi: 722 so với 2.835).",
    Inches(4.7), y, w, h, size=16)
box(s, "Chuỗi rất dài và rất lệch\nTrung vị độ dài chuỗi trải từ 20 tới 634 tương tác giữa bốn bộ dữ liệu, cực đại lên tới 22.067.",
    Inches(8.8), y, w, h, size=16)
bullets(s, [
    "Câu hỏi kế tiếp qₜ₊₁ nằm trong phần điều kiện: mô hình biết câu hỏi nào sắp được hỏi. Chi tiết này dễ cài đặt sai và là một nguồn rò rỉ dữ liệu.",
    "Ứng dụng: chọn bài kế tiếp, phát hiện lỗ hổng kiến thức, cá nhân hoá lộ trình học.",
], Inches(0.6), Inches(5.85), Inches(12.1), Inches(1.0), size=17, gap=4)

# =============================================================================
#  5. BA THẾ HỆ MÔ HÌNH
# =============================================================================
s = new_slide()
add_title(s, "Ba thế hệ mô hình: DKT (2015), GKT (2019), AKT (2020)")
data = [
    ["Tiêu chí", "DKT (Piech, 2015)", "GKT (Nakagawa, 2019)", "AKT (Ghosh, 2020)"],
    ["Kiến trúc lõi", "LSTM", "Mạng nơ ron đồ thị kết hợp GRU", "Chú ý nhiều đầu, đơn điệu"],
    ["Trạng thái tri thức", "Một vector hₜ cho cả người học", "Một vector riêng cho mỗi khái niệm", "Không có trạng thái tường minh; truy hồi từ toàn bộ quá khứ"],
    ["Quan hệ khái niệm", "Ngầm định, học qua trạng thái chung", "Tường minh, cho trước bằng đồ thị A", "Ngầm định, học qua trọng số chú ý"],
    ["Độ khó từng câu hỏi", "Không mô hình hoá", "Không mô hình hoá", "Có, qua nhúng Rasch"],
    ["Xử lý chuỗi dài", "Kém: nén vào trạng thái cố định", "Kém: hồi quy theo bước", "Tốt: truy cập mọi bước, suy giảm theo khoảng cách"],
    ["Độ phức tạp thời gian", "O(L·d²), tuần tự theo L", "O(L·|E|·d), tuần tự theo L", "O(L²·d), song song theo L"],
    ["Bộ nhớ huấn luyện", "O(L·d)", "O(L·C·d)", "O(L² + L·d)"],
]
table(s, data, Inches(0.5), Inches(1.45), Inches(12.33), Inches(4.4),
      col_widths=[2.3, 3.2, 3.3, 3.5], size=16, first_col_bold=True)
callout(s, "Mỗi thế hệ khắc phục một hạn chế của thế hệ trước: DKT nén mọi khái niệm vào một trạng thái; GKT tách trạng thái theo khái niệm và truyền thông điệp trên đồ thị; AKT bỏ hồi quy, giữ toàn bộ quá khứ và thêm độ khó câu hỏi theo Rasch.",
        Inches(0.5), Inches(6.0), Inches(12.33), Inches(0.85), size=16)

# =============================================================================
#  6. KHOẢNG TRỐNG VÀ CÂU HỎI NGHIÊN CỨU
# =============================================================================
s = new_slide()
add_title(s, "Khoảng trống nghiên cứu và câu hỏi nghiên cứu")
para(s, "Bốn khoảng trống", Inches(0.6), Inches(1.4), Inches(6), Inches(0.4), size=20, color=BLUE, bold=True)
bullets(s, [
    "**Thiếu so sánh có kiểm soát** giữa ba thế hệ trên cùng đường ống, cùng phép chia, cùng phần cứng; khác biệt giao thức lẫn vào khác biệt kiến trúc.",
    "**Chi phí chỉ báo cáo bằng một trục**, thường là số tham số.",
    "**Đóng góp của đồ thị trong GKT chưa được cô lập** khỏi cơ chế truyền thông điệp.",
    "**Ablation của AKT chỉ ở dạng bật và tắt**, gộp hai câu hỏi khác nhau vào một biến thể.",
], Inches(0.6), Inches(1.85), Inches(6.1), Inches(4.9), size=17, gap=8)
para(s, "Ba câu hỏi nghiên cứu", Inches(6.95), Inches(1.4), Inches(6), Inches(0.4), size=20, color=BLUE, bold=True)
callout(s, "**RQ1 (độ dài lịch sử).** Chất lượng mỗi mô hình phụ thuộc thế nào vào lượng lịch sử được đọc? Mô hình nào thu được nhiều hơn khi mở rộng cửa sổ, và độ chính xác thay đổi ra sao theo vị trí bước?",
        Inches(6.95), Inches(1.85), Inches(5.9), Inches(1.55), size=16)
callout(s, "**RQ2 (cấu trúc đồ thị).** Đồ thị khái niệm đóng góp bao nhiêu vào chất lượng của GKT? Mật độ và cách xây đồ thị ảnh hưởng thế nào?",
        Inches(6.95), Inches(3.5), Inches(5.9), Inches(1.4), size=16)
callout(s, "**RQ3 (cơ chế chú ý).** Trong hai đóng góp của AKT, nhúng Rasch và chú ý đơn điệu có suy giảm theo khoảng cách, thành phần nào thực sự tạo ra chất lượng, trên loại dữ liệu nào?",
        Inches(6.95), Inches(5.0), Inches(5.9), Inches(1.55), size=16)

# =============================================================================
#  7. QUY TRÌNH TỔNG THỂ
# =============================================================================
s = new_slide()
add_title(s, "Quy trình thực nghiệm: một đường ống, ba mô hình")
bw, bh = Inches(2.75), Inches(1.35)
y1 = Inches(1.6)
xs = [Inches(0.55), Inches(3.7), Inches(6.85), Inches(10.0)]
steps = [
    ("1. Nạp dữ liệu thô", "Khung chuẩn 6 cột dùng chung cho bốn bộ", RGBColor(0xE7, 0xE6, 0xE6)),
    ("2. Tiền xử lý", "Chuỗi theo người học, cắt cửa sổ L = 200", RGBColor(0xDE, 0xEB, 0xF7)),
    ("3. Chia theo người học", "80/20 và 5 fold, ghi ra tệp một lần", RGBColor(0xDE, 0xEB, 0xF7)),
    ("4. Dựng đồ thị khái niệm", "dense, transition, prerequisite (chỉ GKT dùng)", RGBColor(0xDE, 0xEB, 0xF7)),
]
for (t, d, f), x in zip(steps, xs):
    box(s, f"{t}\n{d}", x, y1, bw, bh, size=15, fill=f)
for i in range(3):
    arrow(s, xs[i] + bw, y1 + bh // 2, xs[i + 1], y1 + bh // 2)
# hàng 2
y2 = Inches(3.75)
train = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), y2, Inches(8.5), Inches(2.05))
train.adjustments[0] = 0.06
train.fill.solid(); train.fill.fore_color.rgb = RGBColor(0xFA, 0xFA, 0xFA)
train.line.color.rgb = NAVY; train.line.width = Pt(1.25)
train.text_frame.text = ""
para(s, "5. Vòng lặp huấn luyện dùng chung: cùng hàm mất mát, cùng dừng sớm theo AUC kiểm định, cùng bộ đo chi phí",
     Inches(0.7), y2 + Inches(1.35), Inches(8.2), Inches(0.6), size=15, color=NAVY, align=PP_ALIGN.CENTER, bold=True)
for name, x in zip(["DKT", "GKT", "AKT"], [Inches(1.2), Inches(3.9), Inches(6.6)]):
    box(s, name, x, y2 + Inches(0.3), Inches(1.9), Inches(0.9), size=20, fill=RGBColor(0xFB, 0xE5, 0xD6), border=ORANGE)
box(s, "6. Đánh giá\nAUC, ACC, RMSE cùng giây/epoch, đỉnh VRAM, số tham số", Inches(10.0), y2 + Inches(0.35),
    bw, bh, size=15, fill=RGBColor(0xE2, 0xF0, 0xD9))
arrow(s, xs[2] + bw // 2, y1 + bh, Inches(4.8), y2)
arrow(s, xs[3] + bw // 2, y1 + bh, Inches(7.55), y2 + Inches(0.3))
para(s, "chỉ GKT", Inches(8.55), Inches(3.05), Inches(1.2), Inches(0.35), size=14, color=GRAY, italic=True)
arrow(s, Inches(9.05), y2 + Inches(1.0), Inches(10.0), y2 + Inches(1.0))
bullets(s, [
    "Biến độc lập **duy nhất** là kiến trúc; dữ liệu, tiền xử lý, phép chia, thước đo và phần cứng giữ cố định.",
    "Bước 3 chạy **trước** bước 5 và ghi ra tệp, nên ba mô hình đọc đúng cùng một phân hoạch.",
], Inches(0.55), Inches(6.0), Inches(12.3), Inches(0.9), size=16, gap=3)

# =============================================================================
#  8. BỐN BỘ DỮ LIỆU
# =============================================================================
s = new_slide()
add_title(s, "Bốn bộ dữ liệu: chọn để trải rộng các chiều mà ba RQ quan tâm")
data = [
    ["Bộ dữ liệu", "Học sinh", "Tương tác", "Khái niệm", "Câu hỏi", "Tỉ lệ đúng", "Trung vị chuỗi", "Tối đa"],
    ["ASSISTments2009", "3.884", "337.550", "123", "17.751", "0,6534", "26", "1.295"],
    ["ASSISTments2017", "1.708", "942.785", "102", "3.162", "0,3727", "441", "3.057"],
    ["Statics2011", "333", "189.292", "98", "1.223", "0,7654", "634", "1.181"],
    ["Junyi Academy †", "191.874", "25.853.389", "722", "2.835", "0,8288", "20", "22.067"],
]
table(s, data, Inches(0.5), Inches(1.45), Inches(12.33), Inches(2.6),
      col_widths=[2.6, 1.3, 1.7, 1.3, 1.3, 1.4, 1.6, 1.3], size=17, first_col_bold=True,
      styles={(2, 5): {"color": RED, "bold": True}, (4, 5): {"color": GREEN, "bold": True},
              (3, 6): {"bold": True}, (4, 7): {"bold": True}})
bullets(s, [
    "**ASSISTments2009:** benchmark phổ biến nhất; rất nhiều câu hỏi trên ít khái niệm, tức ít lượt trả lời trên mỗi câu hỏi (bất lợi cho nhúng Rasch, biến của RQ3).",
    "**ASSISTments2017:** chuỗi dài, nhãn lệch về phía trả lời sai; bộ duy nhất có mức đoán theo đa số dưới 0,5.",
    "**Statics2011:** chuỗi rất dài trên rất ít người học; phép thử sạch duy nhất cho RQ1.",
    "**Junyi Academy:** lớn nhất, nhiều khái niệm nhất, và **duy nhất** có đồ thị tiền đề do chuyên gia biên soạn (nhánh prerequisite của RQ2).",
    "Tỉ lệ đúng trải từ 0,37 tới 0,83, nên **ACC không so chéo được**; AUC là thước đo chính, ACC luôn in kèm mức đoán theo đa số.",
], Inches(0.5), Inches(4.2), Inches(12.33), Inches(2.5), size=16, gap=4)
source(s, "† Thống kê trên toàn bộ benchmark; thực nghiệm huấn luyện trên mẫu con lấy theo học sinh (20.000 học sinh) vì giới hạn 4 GB VRAM. Nguồn: Bảng 3.1 của báo cáo.")

# =============================================================================
#  9. TIỀN XỬ LÝ VÀ CHIA TẬP
# =============================================================================
s = new_slide()
add_title(s, "Tiền xử lý và chia tập theo người học, chống rò rỉ dữ liệu")
para(s, "Năm bước tiền xử lý", Inches(0.6), Inches(1.4), Inches(6), Inches(0.4), size=20, color=BLUE, bold=True)
bullets(s, [
    "**Loại bản ghi không có nhãn khái niệm**, tránh tạo khái niệm giả “không rõ”.",
    "**Tách câu hỏi đa kỹ năng** thành nhiều tương tác (quy ước pyKT, chỉ ASSISTments2009 bật).",
    "**Đánh chỉ số lại** khái niệm và câu hỏi thành số nguyên liên tiếp.",
    "**Dựng chuỗi theo người học**, sắp theo thời gian; loại chuỗi ngắn hơn 3 tương tác.",
    "**Cắt chuỗi dài thành nhiều cửa sổ 200 bước** thay vì bỏ phần đuôi; thước đo chỉ tính trên bước thực, không tính bước đệm.",
], Inches(0.6), Inches(1.85), Inches(6.2), Inches(4.9), size=16, gap=7)
para(s, "Giao thức chia tập", Inches(7.0), Inches(1.4), Inches(6), Inches(0.4), size=20, color=BLUE, bold=True)
bullets(s, [
    "Phân hoạch trên **tập người học**, không bao giờ trên tập tương tác.",
    "Trộn danh sách người học với seed cố định; **20 %** làm tập kiểm tra; **80 %** còn lại chia thành **5 fold**.",
    "Fold k là tập kiểm định cho dừng sớm; bốn fold còn lại là tập huấn luyện.",
    "Tệp phép chia lưu cả danh sách người học và danh sách hàng chuỗi, nên không người học nào nằm ở hai phần.",
], Inches(7.0), Inches(1.85), Inches(5.9), Inches(3.1), size=16, gap=6)
callout(s, "**Vì sao chia theo tương tác làm AUC tăng giả:** cùng một người học xuất hiện ở cả hai tập, mô hình học đặc điểm riêng của người học thay vì khả năng tổng quát hoá sang người học mới, tức đại lượng duy nhất có ý nghĩa với hệ thống dạy học thực tế.",
        Inches(7.0), Inches(5.0), Inches(5.9), Inches(1.75), size=15, border=RED)

# =============================================================================
#  10. ĐỒ THỊ KHÁI NIỆM CHO GKT
# =============================================================================
s = new_slide()
add_title(s, "Đồ thị khái niệm cho GKT: bốn cách dựng, một biến thiết kế")
callout(s, "GKT nhận ma trận kề A như **đầu vào**, không phải tham số học được. Mật độ đồ thị  ρ = |E| / |V|²  bằng 1 khi mọi cặp được nối và tiến về 0 khi đồ thị càng thưa.",
        Inches(0.5), Inches(1.45), Inches(12.33), Inches(0.95), size=17)
data = [
    ["Biến thể", "Cách dựng", "Áp dụng", "Vai trò"],
    ["dense", "Nối mọi cặp khái niệm", "Cả bốn bộ", "Đối chứng “không có cấu trúc”: tách đóng góp của cơ chế truyền thông điệp khỏi quan hệ cụ thể"],
    ["transition", "Ước lượng P(kế tiếp = j | hiện tại = i) từ các cặp tương tác liên tiếp", "Cả bốn bộ", "Phương án bài báo GKT đề xuất khi không có đồ thị chuyên gia"],
    ["prerequisite", "Bản đồ tri thức của Junyi, cạnh từ bài tiên quyết sang bài phụ thuộc", "Chỉ Junyi", "Đồ thị chuyên gia; phủ 742/837 bài tập, không trọng số"],
    ["prerequisite_annotated", "Gán nhãn đám đông 1.954 cặp bài tập, thang 1 đến 9 quy về [0, 1]", "Chỉ Junyi", "Đồ thị chuyên gia có trọng số liên tục; phủ hẹp hơn (369 bài tập)"],
]
table(s, data, Inches(0.5), Inches(2.55), Inches(12.33), Inches(2.9),
      col_widths=[2.6, 4.0, 1.5, 4.2], size=15, first_col_bold=True, align_num=False)
callout(s, "**Nút cô lập là ràng buộc thật:** tại khái niệm không có cạnh đi ra, GKT không nhận thông điệp và **thoái hoá đúng về DKT theo từng khái niệm**. Trên Junyi, đồ thị prerequisite để lại 235/722 khái niệm (33 %) cô lập, đồ thị prerequisite_annotated để lại 371/722 (51 %). Mọi bảng RQ2 phải in kèm số nút cô lập.",
        Inches(0.5), Inches(5.6), Inches(12.33), Inches(1.2), size=15, border=ORANGE)

# =============================================================================
#  11. THIẾT KẾ THỰC NGHIỆM VÀ THƯỚC ĐO
# =============================================================================
s = new_slide()
add_title(s, "Thiết kế thực nghiệm và thước đo đánh giá")
col_w = Inches(3.95)
para(s, "Thước đo chất lượng", Inches(0.5), Inches(1.4), col_w, Inches(0.4), size=19, color=BLUE, bold=True)
bullets(s, [
    "**AUC** là thước đo chính: không phụ thuộc ngưỡng và mức cân bằng nhãn, mức cơ sở luôn là 0,50.",
    "**ACC** tại ngưỡng 0,5, luôn in kèm mức đoán theo đa số của từng bộ.",
    "**RMSE** phạt cả mức tự tin sai.",
    "Chỉ tính trên bước thực, loại bước đệm bằng mặt nạ.",
], Inches(0.5), Inches(1.85), col_w, Inches(3.2), size=15, gap=5)
para(s, "Ba trục chi phí", Inches(4.7), Inches(1.4), col_w, Inches(0.4), size=19, color=BLUE, bold=True)
bullets(s, [
    "**Số tham số** học được.",
    "**Giây mỗi epoch** trên phần cứng thực.",
    "**Đỉnh bộ nhớ GPU** (MiB), trục quyết định mô hình có chạy được hay không.",
    "Báo cáo **riêng từng trục**, không gộp thành một điểm số.",
], Inches(4.7), Inches(1.85), col_w, Inches(3.2), size=15, gap=5)
para(s, "Quy trình chạy và thống kê", Inches(8.9), Inches(1.4), col_w, Inches(0.4), size=19, color=BLUE, bold=True)
bullets(s, [
    "Mỗi ô: **3 seed × 5 fold** = 15 lượt (trừ ô bị cắt giảm).",
    "Adam, tốc độ học 10⁻³, cắt gradient 10, tối đa 200 epoch, **dừng sớm theo AUC kiểm định**, kiên nhẫn 10.",
    "Siêu tham số **theo bài báo gốc**, không quét.",
    "Kiểm định **t ghép cặp và Wilcoxon** theo (seed, fold), hiệu chỉnh **Holm**, lấy p xấu hơn; báo cáo thêm **hệ số ảnh hưởng dᵣ**.",
], Inches(8.9), Inches(1.85), col_w, Inches(3.4), size=15, gap=5)
para(s, "Ba thí nghiệm biến thiên", Inches(0.5), Inches(5.15), Inches(12), Inches(0.4), size=19, color=BLUE, bold=True)
box(s, "RQ1\nQuét cửa sổ lịch sử 50, 100, 200 bước (DKT, AKT); chấm lại AUC theo dải vị trí 1 đến 20, 21 đến 100, 101 đến 200",
    Inches(0.5), Inches(5.6), Inches(3.95), Inches(1.25), size=14)
box(s, "RQ2\nGKT với đồ thị transition (thưa) so với dense (nối mọi cặp); đọc theo mật độ ρ và số nút cô lập",
    Inches(4.7), Inches(5.6), Inches(3.95), Inches(1.25), size=14)
box(s, "RQ3\nAblation ba bậc của AKT: bỏ nhúng Rasch; bỏ suy giảm khoảng cách; giữ suy giảm nhưng dùng khoảng cách vị trí thô",
    Inches(8.9), Inches(5.6), Inches(3.95), Inches(1.25), size=14)

# =============================================================================
#  12. HẠN CHẾ PHẦN CỨNG VÀ PHẠM VI
# =============================================================================
s = new_slide()
add_title(s, "Hạn chế phần cứng và phạm vi thực nghiệm đã điều chỉnh")
bullets(s, [
    "Toàn bộ thực nghiệm chạy trên **một laptop** với GPU NVIDIA RTX 3050 Ti **4 GB VRAM**, CPU Intel Core i7, 38 GB RAM.",
    "**306 lượt huấn luyện**, **41,7 giờ GPU** đo được: AKT 24,6 giờ, GKT 16,4 giờ, DKT 0,7 giờ.",
    "Một lượt GKT đắt hơn một lượt AKT từ **12 đến 40 lần**, nên ma trận thí nghiệm **không cân xứng** một cách có chủ ý.",
    "Kích thước lô buộc phải khác nhau: DKT 64, AKT 24, GKT 16 (GKT trên Junyi: 8, trạng thái ẩn 32).",
], Inches(0.5), Inches(1.45), Inches(6.6), Inches(3.4), size=16, gap=7)
data = [
    ["Mô hình", "ASSIST2009", "ASSIST2017", "Statics2011", "Junyi"],
    ["DKT", "3 × 5", "3 × 5", "3 × 5", "3 × 5"],
    ["GKT", "1 × 3 *", "1 × 3 *", "1 × 3 *", "không chạy"],
    ["AKT", "3 × 5", "3 × 5", "3 × 5", "3 × 5"],
]
table(s, data, Inches(7.4), Inches(1.5), Inches(5.45), Inches(1.9), col_widths=[1.3, 1.5, 1.5, 1.5, 1.4],
      size=16, first_col_bold=True,
      styles={(2, 1): {"color": ORANGE}, (2, 2): {"color": ORANGE}, (2, 3): {"color": ORANGE},
              (2, 4): {"color": RED, "bold": True}})
para(s, "Phạm vi thực thi (seed × fold). * ô ít lượt hơn 3 × 5, được đánh dấu tự động trong mọi bảng.",
     Inches(7.4), Inches(3.45), Inches(5.45), Inches(0.7), size=13, color=GRAY, italic=True)
callout(s, "**Ô bị bỏ hoàn toàn: GKT trên Junyi.** Với 696 khái niệm, GKT phải giữ trạng thái (lô × khái niệm × ẩn) suốt 200 bước; ở quy mô 64 hết bộ nhớ, thu về 32 vẫn mất 27,5 phút mỗi epoch, tức khoảng **15,6 giờ cho một fold** và khoảng **78 giờ** cho ma trận chính cộng RQ2, nhiều hơn toàn bộ phần còn lại. Dòng GKT trên Junyi vì vậy là **vắng mặt**, không phải nhỏ.",
        Inches(0.5), Inches(4.95), Inches(12.33), Inches(1.3), size=15, border=RED)
callout(s, "**Hệ quả lên phát biểu:** chỉ so sánh DKT với AKT được kiểm định thống kê; mọi so sánh có GKT chỉ phát biểu về chiều hướng. Số lượt chạy của mỗi ô được đọc từ đĩa, nên một ô cắt giảm không thể in ra như ô đầy đủ.",
        Inches(0.5), Inches(6.35), Inches(12.33), Inches(0.75), size=14)

# =============================================================================
#  13. KẾT QUẢ CHÍNH
# =============================================================================
s = new_slide()
add_title(s, "Kết quả chính: AUC trên tập kiểm tra (trung bình ± độ lệch chuẩn)")
data = [
    ["Bộ dữ liệu", "DKT (3 × 5)", "GKT (1 × 3) *", "AKT (3 × 5)", "ACC đoán đa số"],
    ["ASSISTments2009", "0,8200 ± 0,0006", "0,8257 ± 0,0004", "0,8228 ± 0,0019", "0,6661"],
    ["ASSISTments2017", "0,7214 ± 0,0007", "0,7391 ± 0,0003", "0,7413 ± 0,0012", "0,6272"],
    ["Statics2011", "0,7582 ± 0,0014", "0,7653 ± 0,0008", "0,8036 ± 0,0036", "0,7477"],
    ["Junyi Academy", "0,7912 ± 0,0005", "không chạy", "0,8058 ± 0,0007", "0,8323"],
]
table(s, data, Inches(0.5), Inches(1.45), Inches(12.33), Inches(2.6),
      col_widths=[2.6, 2.5, 2.5, 2.5, 2.2], size=17, first_col_bold=True,
      styles={(2, 3): {"bold": True, "color": GREEN}, (3, 3): {"bold": True, "color": GREEN},
              (4, 3): {"bold": True, "color": GREEN}, (4, 2): {"color": RED}})
bullets(s, [
    "**AKT tốt hơn DKT trên cả bốn bộ**, nhưng khoảng cách chênh nhau 16 lần: từ +0,0028 (ASSISTments2009) tới +0,0455 (Statics2011).",
    "Thứ tự trung bình đúng như trình tự lịch sử: AKT, rồi GKT, rồi DKT.",
    "**GKT cao nhất trên ASSISTments2009 (0,8257) nhưng không được kết luận là thắng:** ô chỉ có một seed, độ lệch chuẩn bỏ sót biến thiên do khởi tạo.",
    "**ACC trên Junyi gần như không mang thông tin:** mức đoán đa số 0,8323 so với ACC tốt nhất 0,8545, trong khi AUC vẫn phân biệt rõ hai mô hình.",
], Inches(0.5), Inches(4.2), Inches(12.33), Inches(2.5), size=16, gap=5)
source(s, "In đậm: tốt nhất trên bộ đó và cách mô hình thứ hai hơn một độ lệch chuẩn. * ô cắt giảm. Nguồn: Bảng 4.2 của báo cáo.")

# =============================================================================
#  14. KIỂM ĐỊNH
# =============================================================================
s = new_slide()
add_title(s, "Kiểm định thống kê: “có ý nghĩa” không đồng nghĩa với “đáng kể”")
data = [
    ["Bộ dữ liệu", "ΔAUC (AKT trừ DKT)", "AKT thắng", "dᵣ", "p (Holm)", "Ý nghĩa"],
    ["ASSISTments2009", "+0,0028", "13/15", "1,21", "0,0009", "có"],
    ["ASSISTments2017", "+0,0199", "15/15", "19,06", "0,0002", "có"],
    ["Statics2011", "+0,0455", "15/15", "10,11", "0,0002", "có"],
    ["Junyi Academy", "+0,0146", "15/15", "17,50", "0,0002", "có"],
]
table(s, data, Inches(0.5), Inches(1.45), Inches(12.33), Inches(2.6),
      col_widths=[2.6, 2.6, 1.6, 1.4, 1.6, 1.4], size=17, first_col_bold=True,
      styles={(1, 3): {"color": RED, "bold": True}, (3, 1): {"color": GREEN, "bold": True}})
bullets(s, [
    "Ghép cặp theo **(seed, fold)**: hai mô hình cùng thấy đúng một tập kiểm tra, loại bỏ biến thiên do học sinh nào rơi vào tập kiểm tra.",
    "Cả bốn khác biệt **có ý nghĩa thống kê** sau hiệu chỉnh Holm (lấy p xấu hơn giữa kiểm định t và Wilcoxon).",
    "Nhưng **dᵣ trên ASSISTments2009 nhỏ hơn ba bộ còn lại gần một bậc độ lớn**: cải thiện có thật nhưng nhỏ, trong khi AKT tốn thời gian gấp khoảng 31 lần mỗi fold.",
    "**Không có dòng GKT:** mỗi ô GKT chỉ có 3 cặp trên một seed, dưới ngưỡng mà thống kê hạng có dấu đạt được mức 0,05.",
], Inches(0.5), Inches(4.2), Inches(12.33), Inches(2.5), size=16, gap=5)
source(s, "Nguồn: Bảng 4.3 của báo cáo. dᵣ là mức chênh trung bình chia cho độ lệch chuẩn của chính nó.")

# =============================================================================
#  15. RQ1
# =============================================================================
s = new_slide()
add_title(s, "RQ1: Chất lượng phụ thuộc độ dài lịch sử tới đâu?")
picture(s, os.path.join(ASSETS, "fig_rq1_window.png"), Inches(0.4), Inches(1.45), width=Inches(7.6))
para(s, "AUC theo độ dài cửa sổ lịch sử (50, 100, 200 bước); điều cần đọc là độ dốc Δ.",
     Inches(0.4), Inches(4.55), Inches(7.6), Inches(0.4), size=13, color=GRAY, italic=True)
data = [
    ["Bộ dữ liệu", "Δ DKT", "Δ AKT", "Tỉ lệ"],
    ["ASSISTments2009", "+0,0057", "+0,0184", "3,2 lần"],
    ["Statics2011", "+0,0062", "+0,0341", "5,5 lần"],
    ["Junyi Academy", "+0,0005", "+0,0023", "4,6 lần"],
]
table(s, data, Inches(8.2), Inches(1.45), Inches(4.65), Inches(1.9), col_widths=[2.2, 1.2, 1.2, 1.1],
      size=15, first_col_bold=True, styles={(2, 2): {"bold": True, "color": GREEN}})
para(s, "Δ = AUC ở cửa sổ 200 trừ AUC ở cửa sổ 50 (1 seed × 3 fold).", Inches(8.2), Inches(3.35),
     Inches(4.65), Inches(0.4), size=13, color=GRAY, italic=True)
bullets(s, [
    "**AKT thu được từ lịch sử dài gấp 3 đến 5,5 lần DKT**; DKT gần như không phản ứng với cửa sổ dài hơn.",
    "Mức tăng tỉ lệ thuận với độ dài chuỗi thực của bộ dữ liệu: lớn nhất ở Statics2011 (trung vị 634), gần bằng không ở Junyi (trung vị 20).",
    "**Ở cửa sổ 50 bước, DKT thắng AKT trên ASSISTments2009** (0,8147 so với 0,8030).",
], Inches(8.2), Inches(3.8), Inches(4.7), Inches(3.0), size=15, gap=5)
callout(s, "**Theo vị trí bước (Statics2011, phép thử sạch duy nhất):** mức sụt AUC từ dải giữa sang dải cuối là DKT −0,0298, GKT −0,0251, AKT −0,0162; AKT suy giảm ít hơn DKT khoảng 45 %. Kết luận: ưu thế của AKT là ưu thế **có điều kiện**, điều kiện là dữ liệu có lịch sử đủ dài.",
        Inches(0.4), Inches(5.0), Inches(7.6), Inches(1.85), size=15, border=GREEN)

# =============================================================================
#  16. RQ2
# =============================================================================
s = new_slide()
add_title(s, "RQ2: Đồ thị khái niệm đóng góp bao nhiêu vào GKT?")
picture(s, os.path.join(ASSETS, "fig_rq2_density.png"), Inches(0.4), Inches(1.45), height=Inches(3.6))
data = [
    ["Bộ dữ liệu", "Đồ thị", "Mật độ ρ", "AUC", "Nút cô lập"],
    ["ASSISTments2009", "transition", "0,2608", "0,8257 ± 0,0004", "0"],
    ["ASSISTments2009", "dense", "0,9919", "0,8273 ± 0,0015", "0"],
    ["Statics2011", "transition", "0,0960", "0,7653 ± 0,0008", "0"],
    ["Statics2011", "dense", "0,9898", "0,7669 ± 0,0014", "0"],
]
table(s, data, Inches(6.1), Inches(1.45), Inches(6.75), Inches(2.5), col_widths=[2.3, 1.4, 1.2, 2.2, 1.3],
      size=15, first_col_bold=True)
para(s, "Mọi ô GKT: 1 seed × 3 fold. Nguồn: Bảng 4.6 của báo cáo.", Inches(6.1), Inches(3.95),
     Inches(6.75), Inches(0.4), size=13, color=GRAY, italic=True)
bullets(s, [
    "Mật độ tăng **hơn mười lần** (Statics2011) và gần bốn lần (ASSISTments2009) chỉ dịch AUC **+0,0016**, nằm trong độ lệch chuẩn của cả hai ô.",
    "Cả bốn ô có **0 nút cô lập**: cơ chế truyền thông điệp vẫn hoạt động trên toàn đồ thị, nó chỉ không đóng góp gì.",
], Inches(6.1), Inches(4.4), Inches(6.75), Inches(2.0), size=15, gap=5)
callout(s, "**Kết quả âm thứ nhất.** GKT vẫn vượt DKT (+0,0057; +0,0177; +0,0071 AUC) nhưng khoảng cách đó **không thể đến từ cấu trúc đồ thị**; nó đến từ việc GKT giữ **một trạng thái riêng cho mỗi khái niệm**. Đây là suy luận, chưa phải phép đo: cần thêm biến thể đồ thị rỗng. Nhánh đồ thị chuyên gia trên Junyi **chưa trả lời được**.",
        Inches(0.4), Inches(5.2), Inches(5.5), Inches(1.65), size=13, border=ORANGE)

# =============================================================================
#  17. RQ3
# =============================================================================
s = new_slide()
add_title(s, "RQ3: Thành phần nào của AKT xứng với chi phí?")
picture(s, os.path.join(ASSETS, "fig_rq3_ablation.png"), Inches(0.4), Inches(1.45), height=Inches(3.35))
para(s, "ΔAUC khi bỏ từng thành phần: âm nghĩa là thành phần có ích, dương nghĩa là bỏ đi lại tốt hơn.",
     Inches(0.4), Inches(4.8), Inches(6.9), Inches(0.4), size=13, color=GRAY, italic=True)
data = [
    ["Biến thể (ΔAUC so với AKT đầy đủ)", "ASSIST2009\n19 lượt/câu", "ASSIST2017\n298 lượt/câu", "Statics2011\n155 lượt/câu"],
    ["AKT đầy đủ (AUC)", "0,8228", "0,7413", "0,8036"],
    ["Bỏ nhúng Rasch", "−0,0063", "−0,0497", "−0,0533"],
    ["Bỏ suy giảm khoảng cách (chú ý thường)", "−0,0284", "−0,0242", "−0,0123"],
    ["Bỏ ngữ cảnh (dùng khoảng cách vị trí thô)", "+0,0013", "+0,0153", "−0,0017"],
]
table(s, data, Inches(7.5), Inches(1.45), Inches(5.35), Inches(2.9), col_widths=[2.9, 1.3, 1.3, 1.3],
      size=13, first_col_bold=True,
      styles={(4, 2): {"bold": True, "color": RED}, (2, 3): {"bold": True, "color": GREEN}, (2, 2): {"bold": True, "color": GREEN}})
para(s, "Mọi ô 3 seed × 5 fold. Nguồn: Bảng 4.7 của báo cáo.", Inches(7.5), Inches(4.35),
     Inches(5.35), Inches(0.35), size=12, color=GRAY, italic=True)
bullets(s, [
    "**Nhúng Rasch** đóng góp tỉ lệ thuận với số lượt trả lời trên mỗi câu hỏi: mất 0,0063 ở bộ có 19 lượt, mất 0,05 ở bộ có 155 đến 298 lượt.",
    "**Suy giảm theo khoảng cách** hữu ích trên mọi bộ (mất 0,012 tới 0,028 khi bỏ).",
], Inches(7.5), Inches(4.7), Inches(5.4), Inches(2.1), size=14, gap=4)
callout(s, "**Kết quả âm thứ hai.** Khoảng cách **nhận biết ngữ cảnh**, phần đắt hơn về tính toán, không xứng chi phí: thay bằng khoảng cách vị trí thô cho kết quả không phân biệt được trên hai bộ và **tốt hơn +0,0153 AUC trên ASSISTments2017**. Bậc này bài báo gốc không báo cáo; ablation bật tắt hai bậc sẽ bỏ lỡ nó.",
        Inches(0.4), Inches(5.25), Inches(6.9), Inches(1.6), size=14, border=RED)

# =============================================================================
#  18. CHI PHÍ TÍNH TOÁN
# =============================================================================
s = new_slide()
add_title(s, "Chi phí tính toán: ba trục xếp hạng ba mô hình khác nhau")
data = [
    ["Mô hình", "Số tham số", "Giây / epoch", "Đỉnh VRAM (MiB)", "Phút / fold"],
    ["DKT", "118.124", "0,55", "190", "0,2"],
    ["GKT", "178.301", "156,19", "2.157", "79,1"],
    ["AKT", "2.122.353", "12,20", "865", "7,7"],
]
table(s, data, Inches(0.5), Inches(1.45), Inches(6.4), Inches(1.9), col_widths=[1.3, 1.6, 1.5, 1.8, 1.3],
      size=16, first_col_bold=True,
      styles={(3, 1): {"color": RED, "bold": True}, (2, 2): {"color": RED, "bold": True}, (2, 3): {"color": RED, "bold": True}})
para(s, "Trên ASSISTments2009. Nguồn: Bảng 4.4 của báo cáo.", Inches(0.5), Inches(3.35), Inches(6.4),
     Inches(0.35), size=13, color=GRAY, italic=True)
picture(s, os.path.join(FIG, "fig_cost_axes.png"), Inches(7.1), Inches(1.45), width=Inches(5.8))
para(s, "Mỗi trục chuẩn hoá theo mô hình rẻ nhất, thang logarit.", Inches(7.1), Inches(3.95),
     Inches(5.8), Inches(0.35), size=13, color=GRAY, italic=True)
bullets(s, [
    "**Số tham số:** DKT 118 K < GKT 178 K ≪ AKT 2,12 M. AKT lớn hơn GKT khoảng **12 lần**.",
    "**Giây mỗi epoch:** DKT 0,55 < AKT 12,2 ≪ GKT 156. GKT chậm hơn AKT khoảng **13 lần**, chậm hơn DKT 284 lần.",
    "**Đỉnh VRAM:** DKT 190 < AKT 865 < GKT 2.157 MiB. Chính trục này buộc bỏ ô GKT trên Junyi.",
    "Nguyên nhân ở **hình dạng phép tính**: chú ý xử lý cả chuỗi song song trong vài kernel lớn, GKT phải lặp tuần tự 200 bước.",
], Inches(0.5), Inches(3.85), Inches(12.33), Inches(2.3), size=15, gap=4)
callout(s, "**Hệ quả thực tiễn:** một báo cáo chọn một trục duy nhất, thường là số tham số, sẽ xếp hạng ngược với thực tế triển khai. Với dữ liệu hiện có, không tồn tại bộ nào mà GKT thắng đồng thời trên cả trục chất lượng và trục thời gian.",
        Inches(0.5), Inches(6.05), Inches(12.33), Inches(0.85), size=14, border=RED)

# =============================================================================
#  19. THẢO LUẬN: MÔ HÌNH NÀO PHÙ HỢP NGỮ CẢNH NÀO
# =============================================================================
s = new_slide()
add_title(s, "Thảo luận: mô hình nào phù hợp với ngữ cảnh dữ liệu nào?")
data = [
    ["Đặc thù dữ liệu / ràng buộc", "Khuyến nghị", "Cơ sở đo được"],
    ["Chuỗi dài (trung vị khoảng 100 bước trở lên)", "AKT", "Statics2011: AKT vượt DKT 0,0455 AUC, khai thác lịch sử dài gấp 5,5 lần DKT (RQ1)"],
    ["Chuỗi ngắn (trung vị khoảng 30 bước trở xuống)", "DKT", "Mức vượt của AKT co còn +0,0028 (dᵣ = 1,21) với chi phí gấp 31 lần; ở cửa sổ 50 bước DKT còn thắng"],
    ["Nhiều lượt trả lời trên mỗi câu hỏi (trên 100)", "AKT, giữ nhúng Rasch", "Bỏ nhúng Rasch mất 0,05 AUC, thành phần đóng góp lớn nhất (RQ3)"],
    ["Ít lượt trả lời trên mỗi câu hỏi (dưới 20)", "Không kỳ vọng nhiều ở Rasch", "Chỉ mất 0,0063 trên ASSISTments2009; độ khó là tham số ước lượng từ dữ liệu"],
    ["Có sẵn đồ thị khái niệm", "Chưa đủ lý do chọn GKT", "Mật độ đổi mười lần chỉ dịch AUC 0,0016 (RQ2); cân nhắc DKVMN nếu cần biểu diễn theo khái niệm"],
    ["Nhiều khái niệm (trên 500), GPU nhỏ", "Tránh GKT", "Bộ nhớ O(C): 722 khái niệm không vừa 4 GB ở quy mô gốc, 15,6 giờ mỗi fold sau khi thu hẹp"],
    ["Ràng buộc tài nguyên chặt", "DKT", "Rẻ nhất trên cả ba trục ở mọi bộ dữ liệu"],
]
table(s, data, Inches(0.5), Inches(1.45), Inches(12.33), Inches(4.5), col_widths=[3.6, 2.4, 6.3],
      size=14, first_col_bold=False, align_num=False,
      styles={(r, 1): {"bold": True, "color": NAVY} for r in range(1, 8)})
callout(s, "**Khuyến nghị bao trùm:** khoảng cách giữa các mô hình phụ thuộc đặc điểm dữ liệu mạnh hơn kiến trúc. Hãy xem **phân bố độ dài chuỗi** và **số lượt trả lời trên mỗi câu hỏi** của chính dữ liệu trước bảng xếp hạng; hai đại lượng này tính được mà không cần huấn luyện. Lưu ý: đề tài chỉ đo chi phí huấn luyện, chưa đo chi phí suy luận.",
        Inches(0.5), Inches(6.05), Inches(12.33), Inches(0.9), size=14, border=GREEN)

# =============================================================================
#  20. ĐÓNG GÓP
# =============================================================================
s = new_slide()
add_title(s, "Đóng góp của đề tài")
items = [
    ("So sánh có kiểm soát ba thế hệ mô hình", "Cùng đường ống, cùng phép chia, cùng phần cứng; 306 lượt huấn luyện; mọi con số trong báo cáo và slide đều sinh tự động từ tệp kết quả."),
    ("Kết luận phụ thuộc dữ liệu, không phải bảng xếp hạng tuyệt đối", "AKT tốt hơn DKT trên cả bốn bộ nhưng khoảng cách chênh nhau 16 lần; RQ1 cho thấy ưu thế đó chỉ xuất hiện khi chuỗi đủ dài."),
    ("Chi phí là một kết quả, không phải chú thích", "Ba trục số tham số, thời gian và bộ nhớ xếp hạng ba mô hình theo thứ tự khác nhau."),
    ("Hai kết quả âm nhờ ablation ba bậc", "Mật độ đồ thị của GKT gần như không ảnh hưởng; khoảng cách nhận biết ngữ cảnh của AKT không xứng chi phí, thay bằng vị trí thô còn tốt hơn trên một benchmark."),
    ("Khuyến nghị chọn mô hình theo đặc thù dữ liệu", "Phát biểu ở mức chặt chẽ đúng với dữ liệu đã có, không suy rộng."),
]
y = Inches(1.5)
for i, (h, d) in enumerate(items):
    num = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.6), y + Inches(0.12), Inches(0.7), Inches(0.7))
    num.fill.solid(); num.fill.fore_color.rgb = NAVY; num.line.fill.background()
    tf = num.text_frame; tf.margin_left = tf.margin_right = 0
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    _run(p, str(i + 1), 20, bold=True, color=WHITE)
    tb, tf = textbox(s, Inches(1.5), y, Inches(11.3), Inches(1.0), anchor=MSO_ANCHOR.MIDDLE)
    p = tf.paragraphs[0]; _run(p, h, 18, bold=True, color=NAVY)
    p = tf.add_paragraph(); _run(p, d, 16)
    y += Inches(1.05)

# =============================================================================
#  21. HẠN CHẾ VÀ HƯỚNG PHÁT TRIỂN
# =============================================================================
s = new_slide()
add_title(s, "Hạn chế của nghiên cứu và hướng phát triển")
para(s, "Hạn chế (phát biểu rõ, không che giấu)", Inches(0.5), Inches(1.4), Inches(6.2), Inches(0.4), size=19, color=RED, bold=True)
bullets(s, [
    "**GKT chỉ có 1 seed × 3 fold** và **không có số liệu trên Junyi**; mọi phát biểu về GKT là chiều hướng, không kèm giá trị p.",
    "**Nhánh đồ thị chuyên gia của RQ2 không chạy được**, đúng nhánh mà Junyi được đưa vào để trả lời. Đây là nhượng bộ lớn nhất.",
    "**Chưa đối chiếu được với pyKT**: AUC tuyệt đối không so được với số công bố do tiền xử lý khác (tỉ lệ mục tiêu lặp lại giải thích phần lớn khác biệt).",
    "**Không quét siêu tham số**; so sánh ở cấu hình bài báo gốc, không ở cấu hình tốt nhất.",
    "Junyi dùng mẫu con 20.000 học sinh; Statics2011 dùng bản phân phối cộng đồng thiếu khoảng 2,9 % tương tác; chỉ đánh giá ngoại tuyến, chưa đo chi phí suy luận.",
], Inches(0.5), Inches(1.85), Inches(6.2), Inches(5.0), size=15, gap=6)
para(s, "Hướng phát triển (theo thứ tự ưu tiên)", Inches(6.95), Inches(1.4), Inches(6), Inches(0.4), size=19, color=GREEN, bold=True)
bullets(s, [
    "**Hoàn thành nhánh đồ thị chuyên gia của RQ2** trên GPU từ 12 GB: GKT trên Junyi với hai đồ thị tiền đề, thêm biến thể **đồ thị rỗng** để tách dứt điểm phân rã trạng thái khỏi quan hệ.",
    "**Kiểm chứng kết quả âm về khoảng cách ngữ cảnh** trên các mô hình chú ý khác (simpleKT, LPKT).",
    "**Dựng lại đối chiếu với pyKT** trên tiền xử lý khớp quy ước; không cần thêm phần cứng.",
    "**Mở rộng đánh giá:** chi phí suy luận trên mỗi lượt, hiệu chuẩn xác suất, tính công bằng giữa nhóm người học, tiến tới thử nghiệm A/B trên hệ thống thực.",
    "Nâng mọi ô GKT lên 3 × 5 và thực hiện quét siêu tham số khi ngân sách cho phép.",
], Inches(6.95), Inches(1.85), Inches(5.9), Inches(5.0), size=15, gap=6)

# =============================================================================
#  22. KẾT LUẬN
# =============================================================================
s = new_slide()
add_title(s, "Kết luận")
callout(s, "**Khoảng cách giữa các mô hình theo dõi tri thức phụ thuộc đặc điểm dữ liệu mạnh hơn phụ thuộc kiến trúc.** Phân bố độ dài chuỗi và số lượt trả lời trên mỗi câu hỏi là hai đại lượng cần xem trước bảng xếp hạng.",
        Inches(0.5), Inches(1.45), Inches(12.33), Inches(1.15), size=18, fill=RGBColor(0xDE, 0xEB, 0xF7), border=NAVY)
w3 = Inches(3.95)
box(s, "RQ1: độ dài lịch sử\nPhụ thuộc mạnh và khác nhau giữa mô hình. Mở rộng cửa sổ 50 lên 200 bước cho AKT thêm 0,018 tới 0,034 AUC, DKT chỉ thêm 0,006. Ưu thế của AKT là ưu thế có điều kiện: ở cửa sổ 50 bước DKT còn thắng trên ASSISTments2009.",
    Inches(0.5), Inches(2.8), w3, Inches(2.5), size=14)
box(s, "RQ2: đồ thị khái niệm\nGần như không đóng góp. Mật độ tăng hơn mười lần chỉ dịch AUC 0,0016. Lợi thế của GKT so với DKT đến từ phân rã trạng thái theo khái niệm, không từ quan hệ được mã hoá. Câu hỏi về đồ thị chuyên gia chưa trả lời được.",
    Inches(4.69), Inches(2.8), w3, Inches(2.5), size=14)
box(s, "RQ3: cơ chế chú ý của AKT\nNhúng Rasch đóng góp tỉ lệ thuận với số lượt trên mỗi câu hỏi; suy giảm theo khoảng cách hữu ích ở mọi bộ; nhưng khoảng cách nhận biết ngữ cảnh không xứng chi phí, thay bằng vị trí thô tốt hơn +0,0153 trên ASSISTments2017.",
    Inches(8.88), Inches(2.8), w3, Inches(2.5), size=14)
bullets(s, [
    "**Mức độ đạt mục tiêu:** mục tiêu 1 đạt một phần (chưa đối chiếu pyKT); mục tiêu 2 đạt; mục tiêu 3 đạt với RQ1 và RQ3, đạt một phần với RQ2.",
    "**Hai phát hiện chắc chắn nhất:** khoảng cách mô hình phụ thuộc dữ liệu hơn kiến trúc; thành phần đắt nhất không phải thành phần tạo ra chất lượng dự đoán.",
], Inches(0.5), Inches(5.45), Inches(12.33), Inches(1.4), size=15, gap=5)

# =============================================================================
#  23. TÀI LIỆU THAM KHẢO CHÍNH
# =============================================================================
s = new_slide()
add_title(s, "Tài liệu tham khảo chính")
refs = [
    "Piech, C. và cộng sự (2015). Deep Knowledge Tracing. Advances in Neural Information Processing Systems (NeurIPS).",
    "Nakagawa, H., Iwasawa, Y., Matsuo, Y. (2019). Graph-based Knowledge Tracing: Modeling Student Proficiency Using Graph Neural Network. IEEE/WIC/ACM International Conference on Web Intelligence (WI).",
    "Ghosh, A., Heffernan, N., Lan, A. S. (2020). Context-Aware Attentive Knowledge Tracing. Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.",
    "Liu, Z. và cộng sự (2022). pyKT: A Python Library to Benchmark Deep Learning based Knowledge Tracing Models. Advances in Neural Information Processing Systems (NeurIPS).",
    "Corbett, A. T., Anderson, J. R. (1994). Knowledge Tracing: Modeling the Acquisition of Procedural Knowledge. User Modeling and User-Adapted Interaction.",
    "Rasch, G. (1960). Probabilistic Models for Some Intelligence and Attainment Tests. Danmarks Paedagogiske Institut.",
    "Demšar, J. (2006). Statistical Comparisons of Classifiers over Multiple Data Sets. Journal of Machine Learning Research.",
]
tb, tf = textbox(s, Inches(0.6), Inches(1.5), Inches(12.1), Inches(5.2))
for i, r in enumerate(refs):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.space_after = Pt(9)
    _run(p, f"[{i + 1}]  ", 16, bold=True, color=NAVY)
    _run(p, r, 16)
source(s, "Danh mục đầy đủ gồm các công trình khác (BKT, DKVMN, SAKT, SAINT, simpleKT, LPKT, EdNet, …) nằm trong phần Tài liệu tham khảo của báo cáo.")

# =============================================================================
#  24. CẢM ƠN VÀ HỎI ĐÁP
# =============================================================================
s = new_slide()
TITLES.append("Cảm ơn và hỏi đáp")
top = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, Inches(0.25))
top.fill.solid(); top.fill.fore_color.rgb = NAVY; top.line.fill.background()
bot = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, SH - Inches(0.25), SW, Inches(0.25))
bot.fill.solid(); bot.fill.fore_color.rgb = NAVY; bot.line.fill.background()
picture(s, LOGO, Inches(6.15), Inches(1.0), height=Inches(1.0))
para(s, "XIN TRÂN TRỌNG CẢM ƠN", Inches(1), Inches(2.4), Inches(11.33), Inches(0.9), size=36, color=NAVY,
     align=PP_ALIGN.CENTER, bold=True)
para(s, "Kính mong nhận được câu hỏi và góp ý của Hội đồng, thầy cô và các bạn.", Inches(1), Inches(3.35),
     Inches(11.33), Inches(0.6), size=22, color=GRAY, align=PP_ALIGN.CENTER)
ln = s.shapes.add_connector(1, Inches(3), Inches(4.2), SW - Inches(3), Inches(4.2))
ln.line.color.rgb = BLUE; ln.line.width = Pt(1.5)
para(s, "Đề tài: Đánh giá và so sánh các mô hình theo dõi tri thức dựa trên học sâu (DKT, GKT, AKT)\n"
        "Học viên: Nông Văn Tình, mã học viên 8480101250028\n"
        "Giảng viên hướng dẫn: TS. Trương Hải Bằng\n"
        "Mã nguồn, dữ liệu đã xử lý và toàn bộ tệp kết quả được lưu trong kho mã nguồn của đề tài.",
     Inches(1), Inches(4.45), Inches(11.33), Inches(2.2), size=17, color=BLACK, align=PP_ALIGN.CENTER)

# ---------------------------------------------------------------- footer ----
total = len(prs.slides)
for i, sl in enumerate(prs.slides, 1):
    if i in (1, total):
        continue
    add_footer(sl, i, total)

prs.save(OUT)
print("Đã lưu:", OUT)
print("Số slide:", total)
for i, t in enumerate(TITLES, 1):
    print(f"{i:2d}. {t}")
