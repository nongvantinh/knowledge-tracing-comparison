# KẾ HOẠCH THỰC HIỆN CHI TIẾT

**Đề tài:** Đánh giá và so sánh các mô hình Theo dõi Tri thức dựa trên Học sâu (DKT, GKT, AKT)

**Tổng thời gian:** 14 tuần · **Framework:** pyKT + PyTorch · **Package manager:** uv

---

## Tổng quan lộ trình

| Giai đoạn | Nội dung công việc | Thời gian | Sản phẩm đầu ra |
|:---------:|--------------------|:---------:|-----------------|
| **1** | Thiết lập dự án, tổng quan tài liệu, chuẩn bị & tiền xử lý dữ liệu chuẩn | Tuần 1–3 | Bộ dữ liệu đã chuẩn hóa + khung dự án |
| **2** | Cài đặt và kiểm thử 3 mô hình DKT, GKT, AKT trên PyTorch | Tuần 4–8 | Mã nguồn hoàn chỉnh |
| **3** | Chạy thực nghiệm, đánh giá biến thiên tham số và so sánh | Tuần 9–11 | Bảng số liệu & biểu đồ |
| **4** | Tổng hợp kết quả, viết báo cáo nghiên cứu (LaTeX) | Tuần 12–14 | Báo cáo đề tài |

```
Tuần:  1  2  3  4  5  6  7  8  9  10 11 12 13 14
GĐ1:  ███████████
GĐ2:              ████████████████████
GĐ3:                                  ███████████
GĐ4:                                             ███████████
```

---

# GIAI ĐOẠN 1 — Thiết lập & Tiền xử lý dữ liệu

> **Thời gian:** Tuần 1 – 3
> **Mục tiêu:** Có được khung dự án hoàn chỉnh, hiểu rõ 3 thuật toán ở mức toán học,
> và 4 bộ dữ liệu đã được chuẩn hóa về **cùng một định dạng chuỗi tương tác**.

## 1.1. Công việc cụ thể

### Tuần 1 — Thiết lập dự án & tổng quan tài liệu

| # | Công việc | Ghi chú |
|:-:|-----------|---------|
| 1.1.1 | Khởi tạo repository, cấu trúc thư mục, `pyproject.toml` quản lý bằng `uv init` / `uv add` | ✅ **Đã hoàn thành** |
| 1.1.2 | Ghim Python 3.11, cài `torch`, `torch-geometric`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `pyyaml`, `tqdm`, `tensorboard` | ✅ **Đã hoàn thành** |
| 1.1.3 | Thiết lập chuẩn mã nguồn: `ruff`, `black`, `isort`, `mypy`, `pytest`, `pre-commit` | ✅ **Đã hoàn thành** |
| 1.1.4 | Dựng khung báo cáo LaTeX theo cấu trúc báo cáo NCKH chuẩn Việt Nam | ✅ **Đã hoàn thành** |
| 1.1.5 | Đọc và tóm tắt 3 bài báo gốc: Piech et al. (2015), Nakagawa et al. (2019), Ghosh et al. (2020) | Ghi chú vào `docs/notes/` |
| 1.1.6 | Đọc bài báo pyKT (Liu et al., 2022) — nắm quy ước tiền xử lý & giao thức đánh giá chuẩn | Rất quan trọng: pyKT chỉ ra nhiều kết quả công bố trước đó không tái lập được do rò rỉ dữ liệu (data leakage) |
| 1.1.7 | Khảo sát các nghiên cứu so sánh/benchmark KT liên quan để xác định khoảng trống nghiên cứu | Nguồn: Google Scholar, ACM DL, IEEE Xplore |

**Đầu ra chi tiết của phần tổng quan tài liệu:** bảng tổng hợp ≥ 20 tài liệu
(tác giả – năm – mô hình – bộ dữ liệu – AUC báo cáo – hạn chế), lưu tại
`docs/notes/literature_matrix.md` và `reports/latex/references.bib`.

### Tuần 2 — Thu thập & khảo sát dữ liệu (EDA)

| # | Công việc | Ghi chú |
|:-:|-----------|---------|
| 1.2.1 | Viết `src/data/loader.py` + `scripts/download_data.py` tải 4 bộ dữ liệu về `data/raw/<dataset>/` | ✅ **Đã hoàn thành — đủ 4/4 bộ.** `assist2009` tự động; `assist2017`, `statics2011`, `junyi` người dùng tải thủ công (20/08) |
| 1.2.2 | Ghi lại nguồn gốc, giấy phép và điều khoản sử dụng từng bộ dữ liệu | ✅ **Đã hoàn thành** — `data/raw/README.md` (kèm SHA256 và hướng dẫn tải thủ công) |
| 1.2.3 | Notebook EDA cho từng bộ | ✅ **Đủ 4/4** — `01_assist2009`, `02_assist2017`, `03_statics2011`, `04_junyi`, dùng chung `src/analysis/eda.py`. Riêng `04_junyi` có thêm mục 5.2/5.3 cho hai đồ thị tiền đề |
| 1.2.4 | Xử lý các đặc thù riêng: ASSISTments2009 có bản ghi trùng lặp & `skill_name` rỗng; ASSISTments2017 có chuỗi cực dài; Statics2011 định dạng DataShop; Junyi Academy có file quan hệ tiền đề riêng | ✅ **Đã hoàn thành.** Riêng Junyi có ba đặc thù đắt giá → mục 1.7 |
| 1.2.5 | Lập bảng thống kê mô tả các bộ dữ liệu (Bảng 3.1 của báo cáo) | ✅ **Hoàn thành cả hai bản.** Markdown: `docs/notes/dataset_comparison.md`; LaTeX: `scripts/make_dataset_table.py` → `reports/latex/tables/dataset_stats.tex`, Chương 3 `\input` trực tiếp nên không thể lệch khỏi `data/processed/` |

### Tuần 3 — Pipeline tiền xử lý & đồ thị khái niệm

| # | Công việc | Ghi chú |
|:-:|-----------|---------|
| 1.3.1 | `src/data/preprocessor.py`: log thô → chuỗi `(learner_id, [concept], [question], [response], [timestamp])` | ✅ **Đã hoàn thành** — khung dữ liệu chuẩn (canonical frame) dùng chung cho cả 3 mô hình |
| 1.3.2 | Áp dụng quy ước pyKT: loại bản ghi thiếu nhãn, **bung** multi-skill, cắt/đệm chuỗi theo `max_seq_len = 200`, đánh chỉ số lại khái niệm/câu hỏi | ✅ **Đã hoàn thành.** Chuỗi dài được **cắt thành nhiều cửa sổ** thay vì chặt bỏ phần đuôi, để RQ1 đo mô hình chứ không đo tiền xử lý |
| 1.3.3 | `split_by_learner()` trong `preprocessor.py`: chia **theo học sinh** 80/20, trong tập train chia 5-fold | ✅ **Đã hoàn thành + có test tự động.** Mọi cửa sổ của cùng một học sinh luôn nằm cùng một phía |
| 1.3.4 | `src/data/dataset.py`: `torch.utils.data.Dataset` + `collate_fn` trả về tensor đã đệm kèm mask | ✅ **Đã hoàn thành + có test.** `KTBatch` là một kiểu batch duy nhất cho cả 3 mô hình; `build_bundle()` đọc `splits.json` thay vì tự chia lại nên không thể rò rỉ học sinh |
| 1.3.5 | `src/data/graph_builder.py`: dựng đồ thị khái niệm cho GKT theo **4** phương án — (a) *dense*, (b) *transition*, (c) *prerequisite* = bản đồ tri thức chuyên gia, (d) *prerequisite_annotated* = gán nhãn đám đông (c, d chỉ có ở Junyi) | ✅ **Đã hoàn thành + có test.** Kèm `prune()` / `density()` / `describe()` để quét mật độ cho RQ2 |
| 1.3.6 | `src/utils/`: `paths.py`, `plotting.py`, `config.py`, `seed.py`, `logging.py` | ✅ **Đã hoàn thành cả 5.** `config.py` nạp YAML phân tầng và **từ chối** cấu hình sai trước khi chạm dữ liệu; `seed.py` cố định cả Python/NumPy/Torch |
| 1.3.7 | Unit test cho tiền xử lý và chia tập (kiểm tra không rò rỉ học sinh) | ✅ **214 test pass** — `tests/test_loader.py`, `test_preprocessor.py`, `test_graph_builder.py`; bổ sung reader Junyi, lấy mẫu con và hai đồ thị tiền đề |
| 1.3.8 | Lưu dữ liệu đã xử lý ra `data/processed/<dataset>/` kèm `meta.json` | ✅ **Đã hoàn thành** — `sequences.npz`, `splits.json`, `concept_vocab.json`, `question_vocab.json`, `meta.json`, `graph_*.npz`, `graph_stats.json` |

## 1.2. Sản phẩm đầu ra Giai đoạn 1

1. **Khung dự án hoàn chỉnh**: cấu trúc thư mục, `pyproject.toml` + `uv.lock`, chuẩn mã nguồn, khung LaTeX.
2. **Bộ dữ liệu đã chuẩn hóa**: cùng định dạng, kèm `meta.json`. → ✅ `assist2009` xong; 3 bộ còn lại chờ tải thủ công.
3. **Ma trận đồ thị khái niệm** cho GKT trong `data/processed/<dataset>/graph_*.npz`. → ✅ `assist2009`: `dense` (ρ = 0,9919) và `transition` (ρ = 0,2608).
4. **Bảng thống kê mô tả dữ liệu** (`reports/latex/tables/dataset_stats.tex`).
5. **Tổng quan tài liệu**: `docs/notes/literature_matrix.md` + `references.bib` (≥ 20 mục).
6. **Notebook EDA** cho từng bộ dữ liệu kèm biểu đồ phân bố độ dài chuỗi.

## 1.3. Công cụ sử dụng

| Nhóm | Công cụ |
|------|---------|
| Quản lý môi trường | `uv` (Python 3.11), `uv.lock` |
| Xử lý dữ liệu | `pandas`, `numpy`, `scipy.sparse` (ma trận kề đồ thị) |
| Khảo sát dữ liệu | `jupyterlab`, `matplotlib`, `seaborn` |
| Tham chiếu tiền xử lý | `pykt-toolkit` (`uv sync --extra pykt`) |
| Chất lượng mã | `ruff`, `black`, `isort`, `mypy`, `pytest`, `pre-commit`, `nbstripout` |
| Tài liệu | Markdown, LaTeX (TeX Live / Overleaf), Zotero → BibTeX |

## 1.4. Rủi ro & phương án dự phòng

| Rủi ro | Trạng thái thực tế | Phương án |
|--------|--------------------|-----------|
| Link tải dữ liệu gốc bị chết (thường gặp với ASSISTments) | ⚠️ **Đã xảy ra một phần.** Trang chủ ASSISTments2009 vẫn sống nhưng bản mirror `users.wpi.edu` trả 404 | Dùng link Google Drive bản đã sửa trùng lặp (đã tải thành công, có ghi SHA256) |
| 3/4 bộ dữ liệu bị chặn sau đăng ký | ⚠️ **Đã xảy ra, đã giải quyết 2/3** (20/08) — xem mục 1.5, 1.6 | Người dùng tải thủ công `assist2017` + `statics2011`; `loader.py` báo hướng dẫn thay vì lỗi HTTP mờ mịt |
| Junyi Academy quá lớn cho phần cứng hiện có | ⚠️ **Đã xảy ra, đã giải quyết một nửa** (20/08) — log thật là **2,5 GB / 25,9 triệu tương tác**, lớn hơn dự đoán. Đọc theo lô đã hạ RAM từ >10 GB xuống ~3,7 GB, nhưng **huấn luyện** vẫn quá nặng cho GPU 4 GB | `preprocess.py --max-learners N` lấy mẫu con **theo học sinh** (không theo tương tác); tỉ lệ ghi vào `meta.json` và phải nêu trong Chương 3 |
| Không có đồ thị tiền đề cho ASSISTments/Statics | ✅ **Đã xác nhận** — chỉ Junyi có | Dùng đồ thị *transition* học từ dữ liệu — đúng như GKT gốc đề xuất; đồ thị *dense* làm nhóm đối chứng |
| Tên cột của các bộ chưa tải về có thể khác dự đoán | ⚠️ **Đã xảy ra với `statics2011`** — bản nhận được ở định dạng triplet DKT, không phải bảng DataShop. `assist2017` khớp dự đoán | `_read_statics2011` tự phát hiện định dạng và **ưu tiên bản chính thức** nếu có; mỗi bộ chỉ cần sửa một hàm `_read_*` |

## 1.5. Rủi ro MỚI phát hiện khi tải dữ liệu (19/08/2026)

Ba phát hiện này khác với giả định ban đầu của đề cương và cần ghi vào báo cáo:

**1. pyKT không phân phối dữ liệu thô.** Đề cương giả định có thể lấy dữ liệu "theo pyKT".
Thực tế trang tài liệu pyKT chỉ liệt kê **link gốc**; link Google Drive trong README của
pyKT chứa *kết quả tinh chỉnh siêu tham số*, không phải dữ liệu. Không có mirror nào của
pyKT để tải nhanh 4 bộ.

**2. Junyi Academy không nằm trong bộ sưu tập của pyKT.** pyKT hỗ trợ: Statics2011,
ASSISTments2009/2012/2015/2017, Algebra2005, Bridge2006, Ednet, NIPS34, POJ.
→ **Hệ quả:** với Junyi ta không có quy ước tiền xử lý pyKT để đối chiếu, nên phần
tái hiện kết quả ở Giai đoạn 2 chỉ so sánh được trên 3 bộ còn lại. Cần nêu rõ giới hạn
này trong Chương 3 và Chương 5.

**3. Chỉ 1/4 bộ tải được tự động.**

| Bộ | Rào cản | Trạng thái 20/08/2026 |
|---|---|---|
| `assist2009` | không | ✅ **tải tự động + preprocess + graph + EDA** |
| `assist2017` | form đăng ký, link gửi e-mail | ✅ **người dùng tải thủ công + preprocess + graph + EDA** |
| `statics2011` | tài khoản CMU DataShop | ⚠️ **bản cộng đồng** + preprocess + graph + EDA — xem mục 1.6 |
| `junyi` | tài khoản CMU DataShop | ✅ **người dùng tải thủ công + preprocess + graph + EDA** — xem mục 1.7 |

Hướng dẫn từng bước: `data/raw/README.md`. Kiểm tra file trên đĩa:

```bash
uv run python scripts/download_data.py --check
```

`scripts/download_data.py` in ra hướng dẫn thủ công khi gặp bộ bị chặn.

**Phương án dự phòng theo số bộ thực tế có được**

| Số bộ | Bộ giữ lại | RQ1 (độ dài chuỗi) | RQ2 (mật độ đồ thị) | RQ3 (AKT ablation) | Tái hiện pyKT |
|:-----:|------------|--------------------|----------------------|---------------------|---------------|
| **4** (mục tiêu) | 2009 + 2017 + statics + junyi | So sánh 2009 vs 2017 (chuỗi ngắn/dài) | 3 loại đồ thị trên Junyi; dense/transition trên cả 4 | Đủ 4 bộ | 3 bộ trong pyKT + Junyi ngoài phạm vi |
| **3** (không Junyi) | 2009 + 2017 + statics | Giữ nguyên RQ1 | Chỉ `dense` vs `transition` (không `prerequisite`) | 3 bộ | ✅ đủ 3 bộ pyKT |
| **2** (tối thiểu) | 2009 + 2017 | RQ1 thu hẹp: 2 bộ ASSISTments | RQ2 chỉ trên 2009/2017, 2 loại đồ thị | 2 bộ | ⚠️ chỉ 2/3 bộ pyKT — ghi rõ hạn chế |

**Quyết định đã chốt (19/08/2026):** giữ **pandas 3.x**; ưu tiên lấy `assist2017` → `statics2011`;
Junyi để sau hoặc bỏ nếu không lấy được. Phần tái hiện pyKT Giai đoạn 2 **chỉ so sánh
trên các bộ có trong pyKT** (assist2009/2017, statics2011).

**Cập nhật (20/08/2026):** đã có **đủ 4/4** bộ → chạy theo phương án **4 bộ**. Phần tái
hiện pyKT vẫn chỉ trên 3 bộ có trong pyKT; Junyi đóng vai trò khác — nó là bộ duy nhất
trả lời được nhánh `prerequisite` của RQ2.

## 1.6. Rủi ro phát hiện khi kiểm chứng dữ liệu người dùng cung cấp (20/08/2026)

**4. Bảng số liệu của pyKT cho `assist2017` trộn hai bản phân phối khác nhau.**
pyKT ghi *"942.816 tương tác, 686 học sinh, 102 câu hỏi"*. Kiểm chứng trực tiếp:

| | Released Full Dataset (ta dùng) | Competition Training Set |
|---|---|---|
| Tương tác | **942.816** ✓ khớp pyKT | — |
| Học sinh | **1.709** | **686** = 514 + 172 ✓ khớp pyKT |
| Kỹ năng | 102 | — |
| Câu hỏi | 3.162 | — |
| Bài toán | Knowledge Tracing | dự đoán `isSTEM` |

Con số "102 câu hỏi" của pyKT thực chất là **102 kỹ năng**.
→ **Hệ quả:** ở Giai đoạn 2 khi đối chiếu AUC với pyKT phải nêu rõ dùng bản Full Dataset.
Nếu AUC lệch nhiều, nghi vấn đầu tiên là **khác bản phân phối**, không phải cài đặt sai.

**5. `statics2011` hiện là bản phân phối cộng đồng, không phải export chính thức DataShop.**
Định dạng triplet DKT (3 dòng/học sinh), đã qua tiền xử lý của bên thứ ba, **đã chia
train/test sẵn**, và **không có mã học sinh**. Số tương tác 189.297 so với **194.947**
trong tài liệu — thiếu ~2,9%.

Phương án đã áp dụng:
- Ghép `STATICS_train.csv` + `STATICS_test.csv` về đủ 333 học sinh rồi **tự chia lại** theo
  giao thức chung. Đã kiểm chứng `train_i + valid_i = train` với mọi `i`, nên các file
  `train1..5`/`valid1..5` bị bỏ qua để không đếm trùng.
- Sinh mã học sinh nhân tạo từ tên tệp + vị trí khối; hợp lệ **chỉ vì** mỗi khối là chuỗi
  hoàn chỉnh của một học sinh.
- `loader.py` tự phát hiện định dạng và **ưu tiên bản chính thức** nếu sau này có — không
  phải sửa code.

→ **Phải công bố giới hạn này trong Chương 3.** Khuyến nghị vẫn lấy bản DataShop chính
thức cho báo cáo cuối.

**6. Ba bộ hiện có nằm ở ba chế độ rất khác nhau — thuận lợi ngoài dự kiến.**

| Bộ | Học sinh | Tương tác | Trung vị độ dài | Tỉ lệ đúng | ρ `transition` |
|---|---:|---:|---:|---:|---:|
| `assist2009` | 3.884 | 337.550 | 26 | 0,6534 | 0,2608 |
| `assist2017` | 1.708 | 942.785 | **441** | **0,3727** | **0,5487** |
| `statics2011` | 333 | 189.292 | **634** | **0,7654** | **0,0960** |

→ **Ba hệ quả bắt buộc cho thiết kế thí nghiệm:**

1. **RQ1 không được gộp 3 bộ vào một con số trung bình.** Cùng `max_seq_len = 200` ảnh
   hưởng tới 10,2% học sinh của `assist2009` nhưng gần như toàn bộ `assist2017` và
   `statics2011`. Phải báo cáo RQ1 **riêng từng bộ**.
2. **ACC tuyệt đối không so sánh chéo được.** Baseline đoán-luôn-đa-số: 0,6534 /
   0,6273 / 0,7654. Trên `assist2017` baseline phải đoán **sai** mà vẫn đạt 0,6273.
   → AUC là thước đo chính; mọi bảng ACC phải in kèm baseline của bộ đó.
3. **RQ2 đã có sẵn ba mức mật độ rất khác nhau trước khi tỉa cạnh** (0,096 / 0,261 /
   0,549). `statics2011` thưa nhất vì là khoá học tuyến tính có cấu trúc chặt → dự đoán
   GKT có lợi thế lớn nhất ở đây, ít nhất ở `assist2017`.

Ngoài ra `statics2011` có độ chính xác **giảm** theo vị trí trong chuỗi (0,790 → 0,750)
trong khi `assist2009` **tăng** (0,645 → 0,671). Mô hình nào chỉ học "xu hướng tiến bộ
đơn điệu" sẽ sai hệ thống trên `statics2011`.

Chi tiết: `docs/notes/dataset_comparison.md`.

**Bản KHÔNG dùng.** `DB.zip` còn chứa `Assistment2009/skill_builder_data.csv` (525.534
dòng — **bản gốc chưa sửa trùng lặp**, ta đã có bản corrected 346.860 dòng) và
`Assistment2012/assistment2012.csv` (3,0 GB — ngoài phạm vi đề tài).

## 1.7. Junyi Academy — bộ thứ tư, và bốn phát hiện khi tích hợp (20/08/2026)

Người dùng cung cấp bộ gốc của Chang, Hsu & Chen (2015). Kết quả sau khi chạy
`preprocess.py` + `build_graph.py`:

| Chỉ số | Giá trị |
|---|---:|
| Dòng thô | 25.925.992 |
| Dòng bị loại khi làm sạch | **0** (không thiếu nhãn, không thiếu mốc thời gian) |
| Học sinh (sau `min_seq_len = 3`) | 191.874 / 247.606 |
| Chuỗi sau khi cắt cửa sổ | 281.183 |
| Tương tác | 25.853.389 |
| Khái niệm / câu hỏi | 722 / 2.835 |
| Tỉ lệ đúng | 0,8288 |
| Thời gian tiền xử lý | 4 phút 56 giây, đỉnh RAM 4,7 GB |

**Phát hiện 1 — quy tắc bung multi-skill của ASSISTments2009 suýt phá hỏng Junyi.**
Mã khái niệm của Junyi là *tên bài tập* (`telling_time_0.5`, `multiplication_1`).
`preprocessor.py` trước đây tách mọi `concept_id` chứa `_`, tức là sẽ bung 722 bài tập
thành hàng chục "khái niệm" rác như `telling`, `time`, `0.5`. → Đã chuyển quy tắc này
thành thuộc tính khai báo theo từng bộ (`DatasetSpec.multi_skill_separator`); chỉ
`assist2009` đặt `"_"`, ba bộ còn lại để `None`. Đã kiểm chứng `assist2017` và
`statics2011` không có mã khái niệm nào chứa `_`, nên dữ liệu đã xử lý của hai bộ đó
**không đổi**.

**Phát hiện 2 — Junyi có hai nguồn tiền đề, không phải một.** Đề cương chỉ nhắc tới
file gán nhãn quan hệ. Thực tế `junyi_Exercise_table.csv` còn chứa **bản đồ tri thức**
của chính nền tảng (cột `prerequisites`), phủ 742/837 bài tập — dày hơn nhiều so với
1.954 cặp gán nhãn đám đông chỉ phủ 369 bài tập. → `graph_builder.py` nay dựng **bốn**
biến thể; `prerequisite` là bản đồ tri thức, `prerequisite_annotated` là gán nhãn đám
đông. Tên cột thật là `Exercise_A` / `Exercise_B` / `Prerequisite_avg` (không phải
`exercise1` / `exercise2` / `prerequisite` như code cũ giả định), và điểm nằm trên thang
ý kiến **1–9** nên phải quy về [0, 1] trước khi so ngưỡng. Cả hai file gán nhãn
(`training` + `testing`, 1.954 cặp, 0 cặp trùng) đều được gộp: phép chia train/test đó
thuộc về bài toán dự đoán quan hệ của bài báo gốc, còn ở đây nhãn là **đầu vào** chứ
không phải nhãn học. Gộp cả hai giảm số nút cô lập từ 497 xuống 371.

**Phát hiện 3 — số nút cô lập là ràng buộc thật của RQ2.**

| Biến thể | Số cạnh | ρ | Nút cô lập / 722 |
|---|---:|---:|---:|
| `dense` | 520.562 | 0,9986 | 0 |
| `transition` | 169.970 | 0,3261 | 1 |
| `prerequisite` | 899 | 0,0017 | **235 (33%)** |
| `prerequisite_annotated` | 979 | 0,0019 | **371 (51%)** |

Ở một khái niệm không có cạnh ra, GKT không nhận thông điệp nào và **thoái hoá đúng về
DKT**. Kết quả trên `prerequisite_annotated` vì thế phải đọc là *"GKT trên 31% khái niệm
+ DKT trên phần còn lại"*. → **Bảng RQ2 bắt buộc phải in kèm cột `isolated_nodes`**, nếu
không người đọc sẽ quy nhầm chênh lệch AUC cho chất lượng đồ thị.

**Phát hiện 4 — Junyi là bộ *lệch* nhất, không phải bộ *dài* nhất.** Trung vị độ dài
chuỗi chỉ **20** (ngắn hơn `assist2009`), nhưng P95 = 617 và cực đại **22.067**; trung
bình 134,7 không mô tả đúng nhóm học sinh nào. → RQ1 trên bộ này phải phân tích theo
**phân vị độ dài**, không theo trung bình.

**Việc còn treo: chốt quy mô huấn luyện.** Bản đã xử lý giữ toàn bộ 25,9 triệu tương
tác để Bảng 3.1 báo cáo đúng con số thật. GPU của đề tài là **RTX 3050 Ti Laptop, 4 GB**
— không chạy nổi 3 mô hình × 5 fold ở quy mô đó, và GKT với 722 khái niệm là mô hình tốn
bộ nhớ nhất. Trước khi bắt đầu Giai đoạn 2 phải chốt số học sinh lấy mẫu:

```bash
uv run python scripts/preprocess.py --dataset junyi --max-learners 20000
uv run python scripts/build_graph.py --dataset junyi
```

Lấy mẫu **theo học sinh**, không theo tương tác — bỏ tương tác lẻ sẽ rút ngắn mọi chuỗi
và làm sai lệch đúng biến mà RQ1 đo. Tỉ lệ được ghi vào `meta.json`
(`config.subsample_learners`) và **phải nêu trong Chương 3**.

---

# GIAI ĐOẠN 2 — Cài đặt & Kiểm thử 3 mô hình

> **Thời gian:** Tuần 4 – 8
> **Mục tiêu:** Ba mô hình chạy được trên **cùng một khung huấn luyện**, và kết quả
> tái hiện **sai lệch AUC ≤ 0.01** so với con số công bố trong bài báo pyKT.

## 2.1. Công việc cụ thể

### Tuần 4 — Hạ tầng huấn luyện dùng chung

| # | Công việc | Ghi chú |
|:-:|-----------|---------|
| 2.1.1 | `src/models/base.py`: lớp trừu tượng `BaseKTModel` với hợp đồng thống nhất `forward(concepts, responses, questions=None, mask=None) -> predictions` | ✅ **Đã hoàn thành.** Kèm `assert_causal()` — phép thử dùng chung bắt mô hình nhìn trộm tương lai, lỗi mà đường cong loss **không** bao giờ lộ ra |
| 2.1.2 | `src/models/registry.py`: tra cứu `tên → lớp mô hình`, điều khiển bằng YAML | ✅ **Đã hoàn thành.** Đăng ký bằng decorator; trùng tên bị **từ chối** thay vì ghi đè âm thầm |
| 2.1.3 | `src/training/trainer.py`: vòng lặp epoch, validation, early stopping (patience 10 theo AUC), lưu checkpoint tốt nhất, khôi phục khi gián đoạn | ✅ **Đã hoàn thành + có test đầu-cuối.** Checkpoint mang cả optimizer + trạng thái early stopping nên resume là **chính xác**; tập test chỉ được chấm **một lần** sau khi đã chọn epoch |
| 2.1.4 | `src/training/loss.py`: BCE có mask trên các bước thời gian hợp lệ; thêm số hạng chính quy hóa riêng của AKT | ✅ **Đã hoàn thành.** Chuẩn hoá theo **số bước hợp lệ**, không theo kích thước tensor; `shift_for_next_step()` gom phép lệch-một-bước về một chỗ. Phạt riêng của AKT vào qua `BaseKTModel.regularisation()` |
| 2.1.5 | `src/evaluation/metrics.py`: AUC, ACC, RMSE tính đúng trên bước hợp lệ | ✅ **Đã hoàn thành.** Luôn trả kèm `majority_baseline` — trên Junyi mức này là 0,8288 nên ACC đứng một mình vô nghĩa |
| 2.1.6 | `src/evaluation/profiler.py`: đo giây/epoch, `torch.cuda.max_memory_allocated()`, đếm tham số | ✅ **Đã hoàn thành.** Có `torch.cuda.synchronize()` trước khi bấm giờ — thiếu nó là đo thời gian *xếp hàng* kernel chứ không phải thời gian chạy |
| 2.1.7 | Cấu hình YAML mẫu trong `experiments/configs/` | ✅ **Đã hoàn thành.** Phân tầng `_base` → `datasets/<bộ>` → `<model>_<bộ>`; đủ 4 file DKT + GKT/AKT trên assist2009. 6 file còn lại theo mô hình ở Tuần 6–7 |

**Trạng thái Tuần 4 (20/08/2026): xong toàn bộ 2.1.1–2.1.7.** Khung huấn luyện chạy
đầu-cuối; chỉ còn thiếu chính ba mô hình. Kiểm chứng bằng một mô hình GRU tí hon dựng
riêng trong `tests/test_trainer.py` (**không** phải DKT, không đăng ký tên thật) — mục
đích là chứng minh vòng lặp đúng *trước khi* có mô hình, để sau này nếu một mô hình cho
kết quả kém thì vòng lặp không còn nằm trong diện nghi vấn.

Bốn quyết định thiết kế ảnh hưởng tới số liệu, ghi lại để khỏi phải suy lại:

1. **Early stopping theo `valid_auc`, không theo loss.** Tỉ lệ đúng trải 0,37–0,83 giữa
   bốn bộ nên loss và AUC **không** đạt đỉnh cùng epoch. AUC là thứ Chương 4 so sánh nên
   AUC phải là thứ chọn epoch.
2. **Trọng số được khôi phục là của epoch tốt nhất**, không phải epoch cuối. Huấn luyện
   vẫn chạy thêm `patience` epoch sau đỉnh; chấm điểm trọng số cuối là báo cáo một mô
   hình không ai chọn.
3. **Tập test chỉ được chấm một lần**, sau khi early stopping đã chọn xong epoch. Chấm
   mỗi epoch là biến nó thành tập validation thứ hai.
4. **`responses` dưới padding mang giá trị 0, không phải −1.** Sentinel −1 của
   preprocessor sẽ tràn chỉ số ngay lần đầu ai đó quên mask; `mask` là nguồn sự thật duy
   nhất về bước nào là thật.

Ngoài ra `data/processed/junyi_sub20000/` (15.477 học sinh · 2.114.702 tương tác · 695
khái niệm) được dựng song song với bản đầy đủ: bản đầy đủ phục vụ Bảng 3.1, bản mẫu con
phục vụ huấn luyện, và `scripts/train.py` **từ chối chạy** nếu cấu hình và `meta.json`
bất đồng về tỉ lệ lấy mẫu.

### Tuần 5 — DKT (Piech et al., 2015)

| # | Công việc |
|:-:|-----------|
| 2.2.1 | Cài `src/models/dkt.py`: nhúng one-hot/embedding tương tác `x_t = (q_t, a_t)` với `2C` chiều → LSTM → lớp tuyến tính `C` đầu ra → sigmoid |
| 2.2.2 | Tùy chọn biến thể RNN/GRU/LSTM để so sánh phụ |
| 2.2.3 | Kiểm thử tính đúng: overfit chủ ý một batch nhỏ (loss → ~0), kiểm tra hình dạng tensor, kiểm tra mask |
| 2.2.4 | Chạy baseline trên ASSISTments2009, đối chiếu AUC với pyKT (kỳ vọng ≈ 0.74–0.76) |

### Tuần 6 — GKT (Nakagawa et al., 2019)

| # | Công việc |
|:-:|-----------|
| 2.3.1 | Cài `src/models/gkt.py`: khối *aggregate* (gộp trạng thái khái niệm đang tương tác), *update* (MLP/GRU cập nhật nút), *predict* (dự đoán từ trạng thái nút) |
| 2.3.2 | Lan truyền thông điệp trên đồ thị bằng `torch-geometric` (`MessagePassing`) hoặc nhân ma trận kề thưa |
| 2.3.3 | Hỗ trợ nạp cả 3 biến thể đồ thị từ Giai đoạn 1 (dense / transition / prerequisite) |
| 2.3.4 | Kiểm thử: đồ thị đơn vị (identity) phải cho hành vi tương đương DKT theo từng khái niệm — phép thử tính đúng quan trọng |
| 2.3.5 | Tối ưu bộ nhớ: GKT có chi phí `O(C²)`; áp dụng ma trận thưa và giới hạn bậc nút nếu cần |

### Tuần 7 — AKT (Ghosh et al., 2020)

| # | Công việc |
|:-:|-----------|
| 2.4.1 | Cài `src/models/akt.py`: nhúng Rasch `q̃ = c_q + μ_q · d_c` (khái niệm + độ khó nhân biến thiên) |
| 2.4.2 | Cơ chế **monotonic attention** với suy giảm theo khoảng cách theo ngữ cảnh: `α ∝ exp(−θ · d(t, τ))` |
| 2.4.3 | Kiến trúc 2 khối encoder (câu hỏi, tri thức) + 1 khối knowledge retriever, có masking nhân quả (causal mask) |
| 2.4.4 | Kiểm thử: khẳng định attention **không nhìn về tương lai**; xác nhận tham số `θ` học được > 0 |
| 2.4.5 | Xử lý bộ dữ liệu không có `question_id` (chỉ có khái niệm) → chạy chế độ *concept-only* và ghi rõ trong báo cáo |

### Tuần 8 — Kiểm thử tích hợp & tái hiện kết quả

| # | Công việc |
|:-:|-----------|
| 2.5.1 | Bộ kiểm thử hồi quy: mỗi mô hình × mỗi bộ dữ liệu chạy 1 epoch trên tập con nhỏ (smoke test trong CI) |
| 2.5.2 | Đối chiếu chéo với `pykt-toolkit` trên cùng phần chia dữ liệu → xác nhận sai lệch AUC ≤ 0.01 |
| 2.5.3 | Kiểm tra tái lập: cùng seed → cùng kết quả; 3 seed khác nhau → báo cáo trung bình ± độ lệch chuẩn |
| 2.5.4 | Hoàn thiện `scripts/train.py`, `scripts/evaluate.py`, `scripts/run_all_experiments.sh` |
| 2.5.5 | Chốt lại 12 file cấu hình cơ sở (3 mô hình × 4 bộ dữ liệu) trong `experiments/configs/` |

## 2.2. Sản phẩm đầu ra Giai đoạn 2

1. **Mã nguồn hoàn chỉnh** của 3 mô hình sau một giao diện thống nhất (`src/models/`).
2. **Khung huấn luyện & đánh giá** dùng chung (`src/training/`, `src/evaluation/`).
3. **Bộ kiểm thử** (unit + smoke test) đảm bảo tính đúng và không rò rỉ dữ liệu.
4. **Bảng xác nhận tái hiện**: AUC của ta so với AUC công bố (pyKT) trên ASSISTments2009 — `reports/latex/tables/reproduction_check.tex`.
5. **12 file cấu hình cơ sở** đã kiểm chứng.
6. **Script CLI**: `train.py`, `evaluate.py`, `run_all_experiments.sh`.

## 2.3. Công cụ sử dụng

| Nhóm | Công cụ |
|------|---------|
| Mô hình | `torch` (LSTM, Transformer primitives), `torch-geometric` (MessagePassing) |
| Tham chiếu | `pykt-toolkit` (đối chiếu kết quả), mã nguồn gốc của 3 bài báo trên GitHub |
| Theo dõi thí nghiệm | `tensorboard`, `wandb` (tùy chọn) |
| Cấu hình | `pyyaml` |
| Kiểm thử | `pytest`, `pytest-cov` |
| Đo hiệu năng | `torch.cuda` memory API, `time.perf_counter`, `torch.profiler` |

## 2.4. Tiêu chí hoàn thành (Definition of Done)

- [ ] Cả 3 mô hình chạy trên **các bộ dữ liệu thực tế có được** (mục tiêu 4, tối thiểu 2) không lỗi.
- [ ] Sai lệch AUC so với pyKT ≤ 0.01 trên ASSISTments2009 **và các bộ pyKT khác đã tải**.
- [ ] Độ phủ kiểm thử (`pytest --cov=src`) ≥ 60 %.
- [ ] Không có học sinh nào xuất hiện đồng thời ở train và test (test tự động).

---

# GIAI ĐOẠN 3 — Thực nghiệm so sánh

> **Thời gian:** Tuần 9 – 11
> **Mục tiêu:** Sinh ra toàn bộ số liệu định lượng và biểu đồ trả lời 3 câu hỏi nghiên cứu
> về độ dài chuỗi, mật độ đồ thị và cơ chế chú ý.

## 3.1. Công việc cụ thể

### Tuần 9 — Thí nghiệm chính & tối ưu siêu tham số

| # | Công việc | Ghi chú |
|:-:|-----------|---------|
| 3.1.1 | Tìm siêu tham số trên tập validation cho từng cặp (mô hình, dữ liệu) | Grid/random search: learning rate, kích thước ẩn, dropout, số lớp/số đầu attention |
| 3.1.2 | Chạy **ma trận chính 3 × 4 = 12 cấu hình**, mỗi cấu hình **3 seed** → 36 lượt huấn luyện | `scripts/run_all_experiments.sh` |
| 3.1.3 | Ghi nhận AUC, ACC, RMSE (trung bình ± độ lệch chuẩn) trên tập test | `experiments/results/main_results.csv` |
| 3.1.4 | Đo song song: giây/epoch, peak GPU memory, số tham số | `src/evaluation/profiler.py` |
| 3.1.5 | Kiểm định ý nghĩa thống kê khác biệt giữa các mô hình | Paired t-test hoặc Wilcoxon signed-rank trên các seed/fold |

### Tuần 10 — Ba nghiên cứu biến thiên (ablation / sensitivity)

| Câu hỏi nghiên cứu | Thiết kế thí nghiệm | Kỳ vọng |
|--------------------|---------------------|---------|
| **RQ1. Độ dài chuỗi làm bài ảnh hưởng thế nào?** | Huấn luyện/đánh giá với `max_seq_len ∈ {50, 100, 200, 500}`; phân tích AUC theo **vị trí bước thời gian**. **Cần `assist2017`** (chuỗi dài) cạnh `assist2009` (chuỗi ngắn). Nếu chỉ có 2009: RQ1 thu hẹp thành ablation `max_seq_len` trên một bộ. | DKT suy giảm rõ trên chuỗi dài; AKT giữ ổn định nhờ attention |
| **RQ2. Mật độ đồ thị tri thức ảnh hưởng thế nào tới GKT?** | 4 loại đồ thị × tỉa cạnh: `dense` / `transition` trên cả 4 bộ, cộng `prerequisite` (bản đồ tri thức chuyên gia) và `prerequisite_annotated` (gán nhãn đám đông, trọng số liên tục) **chỉ trên Junyi**. Hai nguồn tiền đề khác nhau cả về độ phủ lẫn về hình dạng trọng số, nên tách được câu hỏi *"đồ thị chuyên gia có hơn đồ thị học từ dữ liệu không"* khỏi câu hỏi *"mật độ bao nhiêu là tối ưu"*. | Có điểm tối ưu trung gian; đồ thị quá dày làm nhiễu thông điệp |
| **RQ3. Cơ chế chú ý đóng góp bao nhiêu trong AKT?** | Ablation: (a) bỏ nhúng Rasch, (b) thay monotonic attention bằng attention chuẩn, (c) bỏ suy giảm theo khoảng cách; kèm trực quan hóa bản đồ attention | Nhúng Rasch và suy giảm đơn điệu là hai thành phần đóng góp lớn nhất |

Bổ sung: phân tích **cold-start** (học sinh có ít tương tác) và **hiệu chuẩn xác suất**
(reliability diagram, Expected Calibration Error) nếu còn thời gian.

### Tuần 11 — Tổng hợp số liệu & trực quan hóa

| # | Công việc | Đầu ra |
|:-:|-----------|--------|
| 3.3.1 | Bảng kết quả chính: AUC/ACC theo 3 mô hình × 4 bộ dữ liệu | `tables/main_results.tex` |
| 3.3.2 | Bảng chi phí tính toán: thời gian/epoch, GPU memory, số tham số | `tables/computational_cost.tex` |
| 3.3.3 | Biểu đồ AUC theo độ dài chuỗi (3 đường, 4 subplot) | `figures/rq1_seq_length.pdf` |
| 3.3.4 | Biểu đồ AUC của GKT theo mật độ đồ thị | `figures/rq2_graph_density.pdf` |
| 3.3.5 | Biểu đồ ablation AKT + heatmap attention | `figures/rq3_akt_ablation.pdf`, `figures/rq3_attention_map.pdf` |
| 3.3.6 | Đường cong huấn luyện & đường cong ROC so sánh | `figures/training_curves.pdf`, `figures/roc_curves.pdf` |
| 3.3.7 | Biểu đồ đánh đổi hiệu năng–chi phí (AUC vs. thời gian/epoch) | `figures/tradeoff_scatter.pdf` |
| 3.3.8 | `scripts/make_report.py` tự động sinh toàn bộ bảng `.tex` + hình từ `experiments/results/` | Bảo đảm tái lập, không chỉnh số liệu thủ công |

## 3.2. Sản phẩm đầu ra Giai đoạn 3

1. **Bảng số liệu**: kết quả chính, chi phí tính toán, 3 bảng ablation (định dạng `.tex`, `booktabs`).
2. **Biểu đồ**: ≥ 7 hình chất lượng xuất bản (PDF vector) trong `reports/figures/`.
3. **Dữ liệu thô của thí nghiệm**: `experiments/results/*.csv` + log TensorBoard.
4. **Kết quả kiểm định thống kê** cho các so sánh cặp đôi.
5. **Ghi chú diễn giải** cho mỗi RQ (`docs/notes/findings_rq1..3.md`) — nguyên liệu viết Chương 4–5.

## 3.3. Công cụ sử dụng

| Nhóm | Công cụ |
|------|---------|
| Chạy thí nghiệm | `scripts/run_all_experiments.sh`, `pyyaml`, CUDA GPU |
| Theo dõi | `tensorboard`, `wandb` |
| Phân tích | `pandas`, `scipy.stats` (t-test, Wilcoxon), `scikit-learn` |
| Trực quan hóa | `matplotlib`, `seaborn` — xuất PDF vector, dùng chung style trong `src/utils/plotting.py` |
| Xuất bảng | `tabulate` / `pandas.DataFrame.to_latex` với `booktabs` |

---

# GIAI ĐOẠN 4 — Viết báo cáo LaTeX & phân tích

> **Thời gian:** Tuần 12 – 14
> **Mục tiêu:** Hoàn thành báo cáo nghiên cứu khoa học theo cấu trúc chuẩn Việt Nam,
> số liệu và hình vẽ liên kết trực tiếp với mã nguồn.

## 4.1. Công việc cụ thể

### Tuần 12 — Viết Chương 1, 2, 3

| # | Nội dung | File |
|:-:|----------|------|
| 4.1.1 | **Chương 1 – Giới thiệu**: đặt vấn đề, lý do chọn đề tài, mục tiêu, câu hỏi nghiên cứu, phạm vi & giới hạn, đóng góp, bố cục báo cáo | `chapters/ch1_gioi_thieu.tex` |
| 4.1.2 | **Chương 2 – Cơ sở lý thuyết & Tổng quan nghiên cứu**: bài toán KT, BKT/IRT truyền thống, DKT (công thức LSTM), GKT (GNN, lan truyền thông điệp), AKT (monotonic attention, mô hình Rasch), tổng quan các nghiên cứu liên quan, khoảng trống nghiên cứu | `chapters/ch2_co_so_ly_thuyet.tex` |
| 4.1.3 | **Chương 3 – Phương pháp nghiên cứu**: mô tả 4 bộ dữ liệu (Bảng 4.1), pipeline tiền xử lý, giao thức chia tập chống rò rỉ, thiết kế thí nghiệm cho 3 RQ, thước đo, môi trường thực nghiệm (phần cứng, phiên bản thư viện) | `chapters/ch3_phuong_phap.tex` |
| 4.1.4 | Vẽ sơ đồ kiến trúc 3 mô hình + sơ đồ pipeline tổng thể | TikZ hoặc draw.io → PDF |

### Tuần 13 — Viết Chương 4, 5 & phân tích sâu

| # | Nội dung | File |
|:-:|----------|------|
| 4.2.1 | **Chương 4 – Thực nghiệm & Kết quả**: kết quả tái hiện, bảng kết quả chính, chi phí tính toán, kết quả 3 nghiên cứu biến thiên (RQ1–RQ3), kiểm định thống kê | `chapters/ch4_thuc_nghiem.tex` |
| 4.2.2 | **Chương 5 – Thảo luận & Kết luận**: diễn giải kết quả theo góc nhìn tiến hóa 2015→2019→2020, đánh đổi hiệu năng–chi phí, **khuyến nghị chọn mô hình theo đặc thù dữ liệu**, hạn chế của nghiên cứu, hướng phát triển | `chapters/ch5_ket_luan.tex` |
| 4.2.3 | Viết **Tóm tắt (tiếng Việt)** và **Abstract (tiếng Anh)** | `chapters/abstract.tex` |
| 4.2.4 | Hoàn thiện **Phụ lục**: bảng siêu tham số đầy đủ, cấu trúc thư mục mã nguồn, hướng dẫn tái lập bằng `uv`, kết quả chi tiết theo từng seed | `chapters/appendix.tex` |

### Tuần 14 — Hoàn thiện, kiểm tra, đóng gói

| # | Công việc |
|:-:|-----------|
| 4.3.1 | Rà soát trích dẫn: mọi mục trong `references.bib` đều được trích dẫn và ngược lại |
| 4.3.2 | Chuẩn hóa thuật ngữ Việt–Anh, lập bảng danh mục thuật ngữ & danh mục từ viết tắt |
| 4.3.3 | Kiểm tra hình/bảng: đánh số, chú thích (caption), tham chiếu chéo `\ref`, chất lượng vector |
| 4.3.4 | Đọc soát chính tả, ngữ pháp, định dạng theo quy định trình bày (font, lề, giãn dòng, đánh số trang) |
| 4.3.5 | Biên dịch sạch bằng `latexmk`; xử lý mọi cảnh báo overfull/underfull box |
| 4.3.6 | Chuẩn bị **slide bảo vệ** (15–20 slide) |
| 4.3.7 | Đóng gói tái lập: `README` cập nhật, `uv.lock` chốt, tag phiên bản `v1.0`, kèm hướng dẫn chạy lại toàn bộ thí nghiệm |

## 4.2. Cấu trúc báo cáo (chuẩn báo cáo NCKH Việt Nam)

```text
Trang bìa (bìa chính + bìa phụ)
Lời cảm ơn
Lời cam đoan
Mục lục
Danh mục hình vẽ
Danh mục bảng biểu
Danh mục từ viết tắt
Tóm tắt (tiếng Việt)
Abstract (tiếng Anh)
Chương 1. Giới thiệu
Chương 2. Cơ sở lý thuyết & Tổng quan nghiên cứu
Chương 3. Phương pháp nghiên cứu
Chương 4. Thực nghiệm & Kết quả
Chương 5. Thảo luận & Kết luận
Tài liệu tham khảo
Phụ lục
```

## 4.3. Sản phẩm đầu ra Giai đoạn 4

1. **Báo cáo hoàn chỉnh** `reports/latex/main.pdf` (dự kiến 50–70 trang).
2. **Mã nguồn LaTeX** đầy đủ, biên dịch sạch không lỗi/cảnh báo nghiêm trọng.
3. **`references.bib`** ≥ 30 mục, định dạng thống nhất.
4. **Slide bảo vệ**.
5. **Repository tái lập được**, gắn tag `v1.0`.

## 4.4. Công cụ sử dụng

| Nhóm | Công cụ |
|------|---------|
| Soạn thảo | LaTeX (XeLaTeX/pdfLaTeX), `latexmk`, Overleaf (tùy chọn) |
| Tiếng Việt | `polyglossia`/`babel` + `fontspec` (XeLaTeX) hoặc `vntex` + `inputenc` (pdfLaTeX) |
| Trình bày | `graphicx`, `booktabs`, `longtable`, `caption`, `subcaption`, `amsmath`, `algorithm2e`, `listings`, `tikz` |
| Trích dẫn | `biblatex` + `biber` (hoặc `natbib` + BibTeX), Zotero |
| Liên kết | `hyperref`, `cleveref` |
| Sinh bảng/hình | `scripts/make_report.py` (tự động, không nhập số liệu thủ công) |

---

## Phụ lục A — Ma trận thí nghiệm dự kiến

| Mô hình \ Dữ liệu | ASSIST2009 | ASSIST2017 | Statics2011 | Junyi |
|-------------------|:----------:|:----------:|:-----------:|:-----:|
| **DKT** | ✔ 3 seed | ✔ 3 seed | ✔ 3 seed | ✔ 3 seed |
| **GKT** | ✔ 3 seed × 2 đồ thị | ✔ 3 seed × 2 đồ thị | ✔ 3 seed × 2 đồ thị | ✔ 3 seed × **4** đồ thị |
| **AKT** | ✔ 3 seed | ✔ 3 seed | ✔ 3 seed | ✔ 3 seed |

Tổng: 36 lượt cho ma trận chính + 24 lượt cho RQ2 + 16 lượt cho RQ1 + 9 lượt cho RQ3.

## Phụ lục B — Nguyên tắc bất di bất dịch

1. **Chỉ dùng `uv`** cho mọi thao tác môi trường/phụ thuộc.
2. **Mã nguồn & comment: tiếng Anh** · **Tài liệu, kế hoạch, báo cáo: tiếng Việt**.
3. **Chia tập theo học sinh**, không bao giờ theo tương tác — chống rò rỉ dữ liệu.
4. **Số liệu trong báo cáo sinh tự động** từ `experiments/results/`, không gõ tay.
5. **Cố định seed** và ghi lại toàn bộ cấu hình cho mọi lượt chạy.
