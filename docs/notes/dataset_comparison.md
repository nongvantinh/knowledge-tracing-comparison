# So sánh chéo các bộ dữ liệu

> Sinh tự động bằng `src.analysis.eda.compare()`. Đây là nguyên liệu cho
> **Bảng 3.1** của báo cáo. Cập nhật: 20/08/2026 — **đủ 4/4 bộ**.

## Bảng tổng hợp

| Bộ dữ liệu | Học sinh | Tương tác | Khái niệm | Câu hỏi | Tỉ lệ đúng | Dài (trung vị) | Dài (P95) | Dài (max) | ρ transition | Đồ thị tiền đề |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `assist2009` | 3.884 | 337.550 | 123 | 17.751 | 0,6534 | 26 | 476 | 1.295 | 0,2608 | không |
| `assist2017` | 1.708 | 942.785 | 102 | 3.162 | **0,3727** | **441** | 1.370 | 3.057 | 0,5487 | không |
| `statics2011` | 333 | 189.292 | 98 | 1.223 | **0,7654** | **634** | 1.079 | 1.181 | **0,0960** | không |
| `junyi` | **191.874** | **25.853.389** | **722** | 2.835 | **0,8288** | 20 | 617 | **22.067** | 0,3261 | **có** (2 loại) |

Junyi lớn hơn ba bộ kia **một bậc độ lớn**: nhiều học sinh gấp 49 lần `assist2009` và
nhiều tương tác gấp 27 lần `assist2017`. Con số ở dòng này là của **toàn bộ** dữ liệu;
thực nghiệm dùng mẫu con theo học sinh (`preprocess.py --max-learners N`) và tỉ lệ lấy
mẫu phải được nêu kèm mọi kết quả trên bộ này.

## Bốn nhận xét định hình thiết kế thí nghiệm

### 1. Bốn bộ nằm ở bốn chế độ độ dài chuỗi rất khác nhau

Trung vị độ dài chuỗi: **20 (`junyi`) → 26 (`assist2009`) → 441 (`assist2017`) →
634 (`statics2011`)**. Đây là điều kiện lý tưởng (và tình cờ) cho **RQ1**: `junyi` và
`assist2009` là chế độ chuỗi ngắn, còn `assist2017` và `statics2011` là chế độ chuỗi dài
nơi hiện tượng suy giảm trí nhớ của DKT mới có cơ hội bộc lộ.

Hệ quả thực tế: với `assist2009`, quét `max_seq_len ∈ {50, 100, 200, 500}` chỉ ảnh hưởng
tới 32,3% / 20,6% / 10,2% / 4,8% học sinh; với `assist2017` và `statics2011` thì phần lớn
học sinh đều bị ảnh hưởng ở mọi mức. **Không được gộp kết quả RQ1 của 4 bộ vào một con số
trung bình** — phải báo cáo riêng từng bộ.

⚠️ **`junyi` không phải "bộ chuỗi ngắn" theo nghĩa thông thường — nó là bộ *lệch* nhất.**
Trung vị 20 nhưng P95 = 617 và cực đại **22.067** tương tác cho một học sinh; tỉ lệ học
sinh vượt các mốc là 32,0% / 21,7% / 13,7% / 6,3%. Cùng một bộ dữ liệu vừa chứa hàng chục
nghìn học sinh chỉ thử vài bài, vừa chứa những học sinh dùng nền tảng suốt hai năm. Vì
vậy trên `junyi`, RQ1 **phải** phân tích theo phân vị độ dài chứ không theo trung bình —
trung bình 134,7 không mô tả đúng bất kỳ nhóm học sinh nào.

### 2. Tỉ lệ đúng trải rộng 0,37 – 0,77, nên ACC tuyệt đối không so sánh chéo được

| Bộ | Tỉ lệ đúng | ACC của bộ đoán-luôn-đa-số |
|---|---:|---:|
| `assist2009` | 0,6534 | 0,6534 |
| `assist2017` | 0,3727 | 0,6273 (đoán **sai**) |
| `statics2011` | 0,7654 | 0,7654 |
| `junyi` | **0,8288** | **0,8288** |

`assist2017` là bộ **khó** (chỉ 37% đúng) trong khi `junyi` là bộ **dễ nhất** (83%).
Một mô hình đạt ACC = 0,83 trên `junyi` có thể **không học được gì cả**.
→ **AUC là thước đo chính; ACC chỉ là thước đo phụ và phải luôn kèm mức baseline đa số.**

Chú ý thêm: trên `assist2017` bộ đoán-luôn-đa-số phải đoán **sai**, nên bất kỳ báo cáo
ACC nào không nêu baseline sẽ gây hiểu nhầm nghiêm trọng ở bộ này.

### 3. Độ khó khái niệm phân tán rộng ở cả bốn bộ → nhúng Rasch của AKT có cơ sở

Độ lệch chuẩn của độ chính xác theo khái niệm: 0,185 (`assist2009`), 0,191 (`assist2017`),
0,167 (`statics2011`), 0,163 (`junyi`). Khoảng dao động đều rất lớn — ví dụ `assist2009`
có khái niệm #57 đạt 0,949 và #39 chỉ 0,134; `junyi` có #153 đạt 0,986 và #274 chỉ 0,228
(đều ≥ 200 tương tác, nên không phải nhiễu do ít mẫu).

Cả bốn bộ đều có **cả `question_id` lẫn `concept_id`**, nên AKT chạy được ở chế độ
question-level đầy đủ (không phải fallback concept-only). Riêng `junyi`, `question_id`
là ghép `exercise--problem_type` (2.835 câu hỏi trên 722 khái niệm) — xem
`data/raw/README.md`; bản thân log không có cột mã câu hỏi riêng.

### 4. Mật độ đồ thị trải bốn bậc độ lớn mà chưa cần tỉa cạnh

Đây là biến độc lập chính của **RQ2**, và ta có sẵn bốn điểm rất khác nhau:

| Bộ | ρ `dense` | ρ `transition` | Tương tác / khái niệm |
|---|---:|---:|---:|
| `assist2009` | 0,9919 | 0,2608 | 2.744 |
| `assist2017` | 0,9902 | 0,5487 | 9.243 |
| `statics2011` | 0,9898 | 0,0960 | 1.932 |
| `junyi` | 0,9986 | 0,3261 | **35.808** |

`statics2011` có đồ thị **thưa nhất** (ρ = 0,096) vì là khoá học có cấu trúc chặt:
mỗi khái niệm chỉ dẫn sang một vài khái niệm kế tiếp. `assist2017` dày nhất (0,549) do
học sinh nhảy giữa nhiều chủ đề. → Dự đoán: GKT có lợi thế lớn nhất trên `statics2011`
và ít lợi thế nhất trên `assist2017`.

**Riêng `junyi` có bốn đồ thị chứ không phải hai**, và chúng trải **ba bậc độ lớn**:

| Biến thể | Nguồn | Số cạnh | ρ | Bậc ra TB | Nút cô lập |
|---|---|---:|---:|---:|---:|
| `dense` | không cấu trúc | 520.562 | 0,9986 | 721,0 | 0 |
| `transition` | học từ dữ liệu | 169.970 | 0,3261 | 235,4 | 1 |
| `prerequisite` | bản đồ tri thức chuyên gia | 899 | 0,0017 | 1,2 | **235** |
| `prerequisite_annotated` | gán nhãn đám đông (1–9) | 979 | 0,0019 | 1,4 | **371** |

Hai quan sát quan trọng cho thiết kế RQ2:

1. **Đồ thị chuyên gia thưa hơn đồ thị học từ dữ liệu ~190 lần.** Nếu GKT trên
   `prerequisite` thắng GKT trên `transition`, đó là bằng chứng mạnh rằng *chất lượng*
   cạnh quan trọng hơn *số lượng* cạnh — kết luận mà ba bộ kia không thể đưa ra.
2. **Số nút cô lập là ràng buộc thực sự, không phải chi tiết kỹ thuật.** Với
   `prerequisite_annotated`, **371/722 khái niệm (51%) không có cạnh ra**: ở những khái
   niệm đó GKT không nhận được thông điệp nào và **thoái hoá đúng về DKT theo từng khái
   niệm**. Vì vậy kết quả trên biến thể này phải đọc là "GKT trên 49% khái niệm + DKT
   trên phần còn lại", chứ không phải "GKT với đồ thị chuyên gia". Với `prerequisite`
   (bản đồ tri thức), tỉ lệ cô lập là 33% — vẫn cao nhưng dùng được.

   Đồ thị `prerequisite_annotated` gộp **cả hai** file gán nhãn (`training` +
   `testing`, 1.954 cặp, không cặp nào trùng). Phép chia train/test đó thuộc về bài
   toán *dự đoán quan hệ bài tập* của bài báo gốc; ở đây nhãn là **đầu vào** chứ không
   phải nhãn học, nên giữ lại một nửa chỉ làm đồ thị thưa đi. Gộp cả hai giảm số nút cô
   lập từ 497 xuống 371. Nếu về sau có mô hình **học** đồ thị rồi chấm điểm dựa trên
   các nhãn này thì bắt buộc phải khôi phục phép chia.

## Xu hướng theo vị trí trong chuỗi

| Bộ | đầu (0–19) | giữa (20–99) | cuối (100–199) | Xu hướng |
|---|---:|---:|---:|---|
| `assist2009` | 0,6450 | 0,6450 | 0,6713 | tăng nhẹ — học sinh tiến bộ |
| `assist2017` | 0,3661 | 0,3748 | 0,3724 | gần như phẳng |
| `statics2011` | 0,7903 | 0,7746 | 0,7504 | **giảm** — nội dung sau khó hơn |
| `junyi` | 0,8152 | 0,8324 | 0,8308 | tăng rồi phẳng |

`statics2011` giảm theo vị trí là điều đáng chú ý: đây là một khoá học tuyến tính, nội
dung càng về sau càng khó, nên độ chính xác giảm dù người học đang tiến bộ. Một mô hình
chỉ học "xu hướng tiến bộ đơn điệu" sẽ dự đoán sai hệ thống trên bộ này.

## Việc còn lại

Đã có **đủ 4/4 bộ** (20/08/2026). Hai việc còn treo:

1. **`statics2011` vẫn là bản cộng đồng**, không phải export chính thức DataShop
   (thiếu ~2,9% tương tác). `loader.py` sẽ tự ưu tiên bản chính thức nếu có; giới hạn
   này phải nêu ở Chương 3.
2. **Quy mô `junyi` chưa chốt.** Bảng trên là toàn bộ 25,9 triệu tương tác; phần cứng
   (GPU 4 GB) không chạy nổi 3 mô hình × 5 fold ở quy mô đó. Cần chốt số học sinh lấy
   mẫu (`--max-learners`) trước khi bắt đầu Giai đoạn 2, và **ghi lại tỉ lệ lấy mẫu
   trong Chương 3** — mọi con số trong bảng này sẽ phải sinh lại theo mẫu con đó.
