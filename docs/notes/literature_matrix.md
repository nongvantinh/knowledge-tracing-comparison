# Ma trận tổng quan tài liệu

> Điền dần trong Giai đoạn 1 (Tuần 1). Mục tiêu: **≥ 20 tài liệu**.
> Mọi mục ở đây phải có bản ghi tương ứng trong `reports/latex/references.bib`.

| # | Tác giả (năm) | Mô hình / Chủ đề | Bộ dữ liệu | AUC báo cáo | Đóng góp chính | Hạn chế | BibTeX key |
|:-:|---------------|------------------|------------|-------------|----------------|---------|------------|
| 1 | Corbett & Anderson (1994) | BKT | — | — | Nền tảng KT bằng HMM 2 trạng thái | Không mô hình hóa quan hệ khái niệm | `corbett1994bkt` |
| 2 | Piech et al. (2015) | DKT | ASSIST2009, Statics2011 | TODO | Đưa RNN/LSTM vào KT | Giả định khái niệm độc lập | `piech2015dkt` |
| 3 | Nakagawa et al. (2019) | GKT | ASSIST2009, Statics2011 | TODO | GNN mô hình hóa quan hệ kỹ năng | Phụ thuộc đồ thị, chi phí O(C²) | `nakagawa2019gkt` |
| 4 | Ghosh et al. (2020) | AKT | ASSIST2009/2017, Statics2011 | TODO | Monotonic attention + nhúng Rasch | Nhiều tham số, cần dữ liệu mức câu hỏi | `ghosh2020akt` |
| 5 | Liu et al. (2022) | pyKT (benchmark) | 7 bộ dữ liệu | TODO | Chuẩn hóa tiền xử lý & đánh giá, phát hiện rò rỉ dữ liệu | — | `liu2022pykt` |
| … | TODO | | | | | | |

## Câu hỏi cần trả lời khi đọc mỗi bài

1. Trạng thái tri thức được biểu diễn thế nào? (vector ẩn / bộ nhớ / trạng thái nút đồ thị)
2. Giả định gì về quan hệ giữa các khái niệm?
3. Giao thức chia dữ liệu — có nguy cơ rò rỉ không?
4. Con số AUC/ACC báo cáo trên ASSISTments2009 là bao nhiêu?
5. Chi phí tính toán được báo cáo không?

## Ghi chú riêng từng bài

Tạo một file `docs/notes/paper_<bibkey>.md` cho mỗi bài đọc kỹ.
