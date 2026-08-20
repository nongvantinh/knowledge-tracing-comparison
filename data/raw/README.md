# Dữ liệu thô

Không có gì trong thư mục này được commit vào git (xem `.gitignore`).

```bash
uv run python scripts/download_data.py --status              # bộ nào đã sẵn sàng
uv run python scripts/download_data.py --check               # SHA256 + số dòng từng file
uv run python scripts/download_data.py --dataset assist2009  # tải tự động (chỉ bộ này)
```

## Trạng thái truy cập — cập nhật 20/08/2026

| Bộ dữ liệu | Tải tự động? | Rào cản | Trạng thái |
|---|:---:|---|---|
| `assist2009` | ✅ | không | **Đã tải** |
| `assist2017` | ❌ | form đăng ký, link gửi qua e-mail | **Đã tải** |
| `statics2011` | ❌ | tài khoản CMU DataShop | **Đã tải** (bản cộng đồng) |
| `junyi` | ❌ | tài khoản CMU DataShop | **Đã tải** (20/08) |

> **Lưu ý quan trọng.** pyKT **không** tự host dữ liệu thô. Trang "download the
> dataset from here" trong tài liệu pyKT chỉ trỏ về đúng các link gốc dưới đây.
> Google Drive trong README pyKT
> (`https://drive.google.com/drive/folders/1MWYXj73Ke3zC6bm3enu1gxQQKAHb37hz`)
> chỉ chứa *kết quả tinh chỉnh siêu tham số*, không phải CSV gốc.
> **Junyi Academy không nằm trong bộ sưu tập pyKT** (pyKT có: Statics2011,
> ASSISTments2009/2012/2015/2017, Algebra2005, Bridge2006, Ednet, NIPS34, POJ).

## Nguồn tham khảo từ tài liệu đề tài

File `Du Lieu thu nghiem.pdf` liệt kê hai cách lấy dữ liệu:

| Cách | Mô tả | Ghi chú cho đề tài |
|------|--------|-------------------|
| **Cách 1 — pyKT Drive** | CSV đã xử lý sẵn cho PyTorch | **Không dùng** cho pipeline này: ta tự tiền xử lý từ nguồn gốc để so sánh công bằng và ghi rõ quyết định |
| **Cách 2 — Nguồn gốc** | ASSISTments, PSLC DataShop, Kaggle | **Đang dùng** — khớp với `loader.py` |

Link ngoài hữu ích (theo PDF + tài liệu pyKT):

- pyKT GitHub: <https://github.com/pykt-team/pykt-toolkit>
- pyKT docs (datasets): <https://pykt-toolkit.readthedocs.io/en/latest/datasets.html>
- ASSISTments (trang chủ dữ liệu): <https://sites.google.com/site/assistmentsdata/home>
- PSLC DataShop: <https://pslcdatashop.web.cmu.edu/>
- Junyi trên Kaggle (schema **khác** DataShop #1198): tìm *Junyi Academy Learning Process Dataset* — chỉ tham khảo, **không** thay cho bộ DataShop nếu cần đồ thị tiền đề chuyên gia

## Nguồn gốc và điều khoản sử dụng

### `assist2009` — ASSISTments 2009-2010 skill builder ✅

Bản **đã sửa trùng lặp** (`corrected_collapsed`). Bản gốc trên trang chủ có bản ghi
trùng lặp; trang chủ ASSISTments khuyến nghị dùng bản sửa này.

| | |
|---|---|
| Trang gốc | <https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010> |
| Link tải | Google Drive id `1NNXHFRxcArrU0ZJSb9BIL56vmUt5FhlE` |
| Điều khoản | <http://www.assistmentstestbed.org/the-data/termsofusefordata> |
| Ngày tải | 2026-08-19 |
| Tệp | `skill_builder_data_corrected_collapsed.csv` |
| Vị trí | `data/raw/assist2009/skill_builder_data_corrected_collapsed.csv` |
| Kích thước | 64.412.812 byte (61,4 MiB) |
| SHA256 | `162ef8d2d28bcbfea6591a282994062bd8d5eaa00636544292a0d268dca6e5da` |
| Số dòng | 346.860 tương tác (khớp con số công bố trong bài báo pyKT) |
| Ghi chú | Một dòng / một cặp (học sinh, câu hỏi). Câu hỏi gắn nhiều kỹ năng được gộp thành `skill1_skill2` trong cùng một dòng. |

**Kiểm tra sau khi tải:**

```bash
uv run python scripts/download_data.py --check
# hoặc chỉ bộ này:
uv run python scripts/download_data.py --dataset assist2009
```

### `assist2017` — ASSISTments 2017 Data Mining Competition ❌ (ưu tiên 1)

Truy cập **miễn phí nhưng phải đăng ký**: link tải được gửi qua e-mail.
Cần cho **RQ1** (chuỗi dài hơn 2009).

| | |
|---|---|
| Trang dataset | <https://sites.google.com/view/assistmentsdatamining/dataset> |
| Form đăng ký | Cùng trang — nút *sign up* / form Google (link tải về e-mail trong vài phút) |
| Trang pyKT | <https://pykt.org/assist2017> (mô tả, không host file) |
| Tệp cần lưu | `anonymized_full_release_competition_dataset.csv` |
| Vị trí | `data/raw/assist2017/anonymized_full_release_competition_dataset.csv` |
| Kích thước kỳ vọng | ~150–250 MiB (942.816 tương tác theo pyKT) |

**Các bước thủ công:**

1. Mở <https://sites.google.com/view/assistmentsdatamining/dataset>
2. Điền form đăng ký (họ tên, e-mail, mục đích nghiên cứu). Chấp nhận Terms of Use.
3. Kiểm tra hộp thư (cả **Spam**) — e-mail chứa link tải trực tiếp.
4. Tải file huấn luyện (tên thường gặp: `anonymized_full_release_competition_dataset.csv`).
   Nếu tên khác, **đổi tên** cho khớp cột trên trước khi preprocess.
5. Đặt file vào `data/raw/assist2017/` đúng tên ở bảng trên.
6. Chạy `uv run python scripts/download_data.py --check` — cột `present` phải là `True`, ghi lại SHA256.

Cột dùng trong `src/data/loader.py`: `studentId`, `problemId`, `skill`, `correct`, `startTime`.
Nếu bản tải về đặt tên cột khác, sửa `_read_assist2017` trong `loader.py`.

**Sau khi có file:**

```bash
uv run python scripts/preprocess.py  --dataset assist2017
uv run python scripts/build_graph.py --dataset assist2017
```

### `statics2011` — OLI Engineering Statics, Fall 2011 ❌ (ưu tiên 2)

CMU DataShop, dataset id **507**. Cần tài khoản. Hữu ích cho ma trận thí nghiệm
và tái hiện pyKT trên bộ không phải ASSISTments.

| | |
|---|---|
| Trang dataset | <https://pslcdatashop.web.cmu.edu/DatasetInfo?datasetId=507> |
| Đăng ký | <https://pslcdatashop.web.cmu.edu/> → *Log in* → *create account* (miễn phí) |
| Tab tải | **Export** → chọn export *student-step* (tab-separated) |
| Tệp cần lưu | `AllData_student_step_2011F.csv` |
| Vị trí | `data/raw/statics2011/AllData_student_step_2011F.csv` |
| Kích thước kỳ vọng | ~30–80 MiB (194.947 tương tác theo pyKT) |

**Các bước thủ công:**

1. Tạo tài khoản tại <https://pslcdatashop.web.cmu.edu/>.
2. Mở <https://pslcdatashop.web.cmu.edu/DatasetInfo?datasetId=507>.
3. Nếu dataset bị *restricted*, bấm **Request access** và chờ phê duyệt (thường 1–2 ngày làm việc).
4. Tab **Export** → chọn:
   - Primary / default transaction export
   - Định dạng: tab-separated (`.txt` hoặc `.csv`)
   - Mức: *student-step*
5. Tải về, đổi tên thành `AllData_student_step_2011F.csv` nếu cần.
6. Đặt vào `data/raw/statics2011/`.
7. `uv run python scripts/download_data.py --check`

Cột dùng: `Anon Student Id`, `Problem Name`, `Step Name`, `KC (F2011)`, `First Attempt`,
`Step Start Time`. Theo quy ước pyKT, một câu hỏi = `Problem Name` + `Step Name`.
Tên cột KC phụ thuộc mô hình KC được chọn khi export — kiểm tra header và sửa
`_read_statics2011` nếu cần.

**Sau khi có file:**

```bash
uv run python scripts/preprocess.py  --dataset statics2011
uv run python scripts/build_graph.py --dataset statics2011
```

### `junyi` — Junyi Academy Math Practicing Log ✅

> **Vì sao bộ này quan trọng:** đây là bộ **duy nhất** trong bốn bộ có đồ thị tiền đề
> do chuyên gia biên soạn, tức là bộ duy nhất cho phép chạy biến thể `prerequisite` của
> **RQ2**. Không có nó, RQ2 chỉ so được `dense` / `transition` / các mức tỉa cạnh — trả
> lời được câu hỏi về *mật độ*, nhưng không trả lời được "đồ thị chuyên gia có tốt hơn
> đồ thị học từ dữ liệu hay không".

CMU DataShop, dataset id **1198** (Chang, Hsu & Chen, 2015). Cần tài khoản. Bản tải về
là bộ gốc của nhóm tác giả, gồm `README.txt`, log làm bài (đóng gói `.zip`), bảng bài
tập và hai file gán nhãn quan hệ (train + test).

| | |
|---|---|
| Trang dataset | <https://pslcdatashop.web.cmu.edu/DatasetInfo?datasetId=1198> |
| Trích dẫn bắt buộc | Chang, Hsu & Chen, *Modeling Exercise Relationships in E-Learning: A Unified Approach*, EDM 2015 |
| Điều khoản | **Cấm mọi hình thức dùng cho mục đích thương mại** (`README.txt`, mục I) |
| Ngày tải | 2026-08-20 |
| Vị trí | `data/raw/junyi/` |

| Tệp | Vai trò | Kích thước | Số dòng | SHA256 (8 ký tự đầu) |
|---|---|---:|---:|---|
| `junyi_ProblemLog_original.csv` | log làm bài (bắt buộc) | 2.544,9 MiB | 25.925.992 | `a7c99ede` |
| `junyi_Exercise_table.csv` | bảng bài tập + **bản đồ tri thức** | 0,13 MiB | 837 | `13292cc2` |
| `relationship_annotation_training.csv` | gán nhãn quan hệ (train) | 0,14 MiB | 1.131 | `f9b10bc1` |
| `relationship_annotation_testing.csv` | gán nhãn quan hệ (test) | 0,07 MiB | 823 | `5dee0a30` |

> **Cả hai file gán nhãn đều được dùng và gộp làm một đồ thị.** Phép chia
> train/test của chúng thuộc về bài toán *dự đoán quan hệ bài tập* trong bài báo gốc;
> ở pipeline này nhãn là **đầu vào** để dựng đồ thị, không phải nhãn học, nên giữ lại
> một nửa chỉ làm đồ thị thưa đi. Hai file cùng schema, **0 cặp trùng nhau**; gộp lại
> cho 1.954 cặp và giảm số khái niệm cô lập từ 497 xuống 371. Nếu về sau có mô hình
> **học** đồ thị rồi chấm điểm dựa trên các nhãn này thì phải khôi phục phép chia.

**Các bước thủ công (nếu tải lại):**

1. Đăng nhập DataShop (như trên).
2. Mở <https://pslcdatashop.web.cmu.edu/DatasetInfo?datasetId=1198> → tab **Files**.
3. Tải cả bộ, giải nén `junyi_ProblemLog_original.zip` (596 MiB → 2,5 GiB).
4. Đặt cả 4 file trực tiếp trong `data/raw/junyi/` (không lồng thư mục con).
5. `uv run python scripts/download_data.py --check`

**Cột được dùng** (`src/data/loader.py`):

| File | Cột | Ánh xạ sang khung chuẩn |
|---|---|---|
| log | `user_id` | `learner_id` |
| log | `exercise` | `concept_id` — **và** là nút của mọi đồ thị tiền đề |
| log | `exercise` + `problem_type` | `question_id`, ghép thành `exercise--problem_type` |
| log | `correct` | `response` (`true`/`false` → 1/0) |
| log | `time_done` | `order` (micro-giây) và `timestamp` (giây) |
| bảng bài tập | `name`, `prerequisites` | đồ thị `prerequisite` (cạnh: tiên quyết → phụ thuộc) |
| gán nhãn (cả 2 file) | `Exercise_A`, `Exercise_B`, `Prerequisite_avg` | đồ thị `prerequisite_annotated` (thang 1–9 → [0, 1]) |

> ⚠️ **Ba cạm bẫy riêng của bộ này** — đều đã xử lý trong code, ghi lại để khỏi
> tái phạm khi thêm bộ dữ liệu mới:
>
> 1. **Không tách khái niệm theo `_`.** Mã khái niệm là *tên bài tập*
>    (`telling_time_0.5`, `multiplication_1`). Quy tắc `skill1_skill2` của
>    ASSISTments2009 áp vào đây sẽ bịa ra hàng chục khái niệm rác. Nay mỗi bộ tự
>    khai báo `multi_skill_separator` trong `DatasetSpec`; Junyi để `None`.
> 2. **Tên cột file gán nhãn là `Exercise_A` / `Exercise_B` / `Prerequisite_avg`**,
>    không phải `exercise1` / `exercise2` / `prerequisite`; điểm số nằm trên thang
>    ý kiến **1–9** nên phải quy về [0, 1] trước khi so ngưỡng.
> 3. **`junyi_Exercise_table.csv` mở đầu bằng BOM UTF-8**, nên phải đọc với
>    `encoding="utf-8-sig"` — nếu không, cột `name` sẽ mang tên `\ufeffname`.

> **Cảnh báo dung lượng.** Log gốc là **2,5 GB / 25,9 triệu tương tác**. Reader đọc
> theo lô 2 triệu dòng để giữ RAM quanh 3 GB; đọc một lần chiếm hơn 10 GB. Với phần
> cứng của đề tài (GPU 4 GB), huấn luyện dùng mẫu con theo **học sinh** và
> **phải ghi rõ tỉ lệ lấy mẫu trong báo cáo**:
>
> ```bash
> uv run python scripts/preprocess.py --dataset junyi --max-learners 20000
> ```

## Cấu trúc thư mục mong đợi

```
data/raw/
├── assist2009/                                          ✅
│   └── skill_builder_data_corrected_collapsed.csv
├── assist2017/                                          ✅
│   └── anonymized_full_release_competition_dataset.csv
├── statics2011/                                         ⚠️ bản cộng đồng
│   ├── STATICS_train.csv          ← dùng
│   ├── STATICS_test.csv           ← dùng
│   ├── STATICS_qid_sid_sname      ← dùng (question -> skill)
│   ├── STATICS_train1..5.csv      ← bỏ qua (fold của train)
│   ├── STATICS_valid1..5.csv      ← bỏ qua (fold của train)
│   ├── Qmatrix.csv                ← chưa dùng
│   └── AllData_student_step_2011F.csv   ← đặt bản chính thức vào đây để được ưu tiên
└── junyi/                                               ✅
    ├── README.txt                        ← điều khoản + mô tả trường
    ├── junyi_ProblemLog_original.csv     ← dùng (2,5 GB)
    ├── junyi_Exercise_table.csv          ← dùng (bản đồ tri thức)
    ├── relationship_annotation_training.csv  ← dùng (gán nhãn đám đông)
    └── relationship_annotation_testing.csv   ← dùng (gộp cùng file train)
```

## Bản KHÔNG dùng, và lý do

`DB.zip` còn chứa hai thứ mà đề tài **không** dùng:

| Nội dung | Lý do bỏ |
|---|---|
| `DB/Assistment2009/skill_builder_data.csv` (525.534 dòng) | Đây là **bản gốc chưa sửa trùng lặp**. Ta đã có bản `corrected_collapsed` (346.860 dòng) mà chính trang chủ ASSISTments khuyến nghị. |
| `DB/Assistment2012/assistment2012.csv` (3,0 GB) | ASSISTments2012 không nằm trong phạm vi đề tài. |

## Kiểm tra nhanh toàn bộ

```bash
uv run python scripts/download_data.py --check
```

Kết quả mong đợi khi **chỉ mới có assist2009**:

- `assist2009` → `present=True`, SHA256 khớp bảng trên, ~346.860 dòng
- 3 bộ còn lại → `present=False`

Sau khi đặt tệp vào đúng chỗ:

```bash
uv run python scripts/preprocess.py  --dataset <key>
uv run python scripts/build_graph.py --dataset <key>
```
