Đã hoàn thành các nhiệm vụ theo prompt. Tóm tắt:

## Trạng thái dữ liệu hiện có

Chạy `uv run python scripts/download_data.py --check`:

| Bộ | File | Trạng thái | Kích thước | Số dòng | SHA256 |
|----|------|------------|------------|---------|--------|
| **assist2009** | `skill_builder_data_corrected_collapsed.csv` | ✅ | 61.43 MiB | 346.860 | `162ef8d2…` |
| assist2017 | `anonymized_full_release_competition_dataset.csv` | ❌ | — | — | — |
| statics2011 | `AllData_student_step_2011F.csv` | ❌ | — | — | — |
| junyi | 3 file | ❌ | — | — | — |

**Sẵn sàng: 1/4 bộ.** `assist2009` đã preprocess + graph trong `data/processed/assist2009/`.

Từ PDF `Du Lieu thu nghiem.pdf`, các link ngoài đã ghi vào `data/raw/README.md`:
- pyKT GitHub + docs (chỉ link gốc, không host CSV thô)
- pyKT Drive (`1MWYXj73Ke3zC6bm3enu1gxQQKAHb37hz`) — **chỉ kết quả hyperparameter**, không phải dữ liệu gốc
- ASSISTments, PSLC DataShop #507 / #1198
- Kaggle Junyi (schema khác DataShop — chỉ tham khảo)

---

## Thay đổi chính

**A. Tải dữ liệu thủ công**
- `data/raw/README.md` — hướng dẫn chi tiết từng bộ (form, tên file, vị trí, lệnh kiểm tra)
- `scripts/download_data.py --check` — in SHA256 + số dòng từng file
- `src/data/loader.py` — thêm `check_datasets()`, `inspect_file()`, cải thiện `_read_assist2017`

**B. Notebook**
- Cài `nbstripout` (dev group), hook pre-commit, `.gitattributes`
- Strip `notebooks/01_eda_assist2009.ipynb`: **604 KB → 23 KB**

**C. Tài liệu**
- `docs/PLAN.md` — mục 1.5 (trạng thái thực tế), bảng phương án 2/3/4 bộ, điều chỉnh RQ1/RQ2
- LaTeX Chương 3 — subsection *Giới hạn dữ liệu thực nghiệm*
- LaTeX Chương 5 — mục *Hạn chế* (Junyi, tái hiện pyKT)

**D. Test assist2017**
- Mock test `_read_assist2017` + test `--check` inventory
- **52 test pass** (tăng 3)

---

## Việc bạn cần làm thủ công

### 1. assist2017 (ưu tiên 1 — cần cho RQ1)
1. Mở https://sites.google.com/view/assistmentsdatamining/dataset  
2. Điền form đăng ký → kiểm tra e-mail (kể cả Spam)  
3. Tải file huấn luyện, đặt tại:
   ```
   data/raw/assist2017/anonymized_full_release_competition_dataset.csv
   ```
4. Kiểm tra: `uv run python scripts/download_data.py --check`  
5. Báo agent chạy:
   ```bash
   uv run python scripts/preprocess.py  --dataset assist2017
   uv run python scripts/build_graph.py --dataset assist2017
   ```

### 2. statics2011 (ưu tiên 2 — tái hiện pyKT)
1. Tạo tài khoản https://pslcdatashop.web.cmu.edu/  
2. Mở https://pslcdatashop.web.cmu.edu/DatasetInfo?datasetId=507  
3. Tab **Export** → student-step (tab-separated)  
4. Lưu thành:
   ```
   data/raw/statics2011/AllData_student_step_2011F.csv
   ```
5. `--check` rồi preprocess + build_graph như trên

### 3. Junyi — tùy chọn
Chỉ cần nếu muốn biến thể đồ thị `prerequisite` cho RQ2. Không bắt buộc cho tái hiện pyKT.

---

Sau khi có file assist2017 hoặc statics2011, nhắn agent chạy lại preprocess — reader đã sẵn sàng, chỉ cần chỉnh tên cột nếu export khác dự kiến.