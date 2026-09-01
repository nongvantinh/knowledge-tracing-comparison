# Đánh giá và so sánh các mô hình Theo dõi Tri thức dựa trên Học sâu (DKT, GKT, AKT)

> **Evaluation and Comparison of Deep Learning based Knowledge Tracing Models (DKT, GKT, AKT)**

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](.python-version)
[![Package manager: uv](https://img.shields.io/badge/package%20manager-uv-purple.svg)](https://docs.astral.sh/uv/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](https://pytorch.org)

---

## 1. Giới thiệu đề tài

**Theo dõi Tri thức** (*Knowledge Tracing* – KT) là bài toán cốt lõi trong hệ thống
giáo dục thông minh: mô hình hóa trạng thái tri thức của người học theo thời gian
dựa trên lịch sử làm bài, từ đó dự đoán xác suất người học trả lời đúng câu hỏi
tiếp theo.

Đề tài này hệ thống hóa lý thuyết, **tái hiện (reproduce)** và **so sánh thực nghiệm**
ba mô hình đại diện cho ba cột mốc chuyển dịch của KT dựa trên Học sâu:

| Mô hình | Năm | Kiến trúc cốt lõi | Đóng góp chính | Hạn chế |
|---------|-----|-------------------|----------------|---------|
| **DKT** – Deep Knowledge Tracing | 2015 | RNN / LSTM | Đột phá tiên phong chuyển từ mô hình thống kê (BKT) sang chuỗi thời gian học sâu: `h_t = LSTM(x_t, h_{t-1})` | Coi các khái niệm tri thức là **độc lập**; suy giảm trí nhớ trên chuỗi dài |
| **GKT** – Graph Knowledge Tracing | 2019 | Graph Neural Network | Đưa cấu trúc đồ thị có hướng `G = (V, E)` vào mô hình hóa quan hệ tiền đề/phụ thuộc giữa các kỹ năng, lan truyền thông điệp tới khái niệm liên quan | Phụ thuộc chất lượng đồ thị khái niệm; chi phí tính toán cao |
| **AKT** – Attentive Knowledge Tracing | 2020 | Monotonic Attention + Rasch Model | Kết hợp cơ chế chú ý đơn điệu với lý thuyết đo lường tâm lý (Rasch) để nhúng chênh lệch năng lực học sinh – độ khó câu hỏi; tăng tính giải thích | Số tham số lớn; cần dữ liệu ở mức câu hỏi (question-level) |

### Mục tiêu nghiên cứu

**Mục tiêu tổng quát.** Hệ thống hóa cơ sở lý thuyết, triển khai thực nghiệm đánh giá
đối sánh hiệu năng (AUC, ACC) và độ phức tạp tính toán của DKT, GKT, AKT trên các
tập dữ liệu giáo dục chuẩn.

**Mục tiêu cụ thể.**
1. Phân tích kiến trúc toán học và cơ chế biểu diễn trạng thái tri thức của DKT, GKT và AKT.
2. Xây dựng đường ống (pipeline) tiền xử lý dữ liệu và tái hiện 3 mô hình trên **cùng một khung làm việc**.
3. Đánh giá ảnh hưởng của **độ dài chuỗi làm bài**, **mật độ đồ thị tri thức** và **cơ chế chú ý** tới kết quả dự đoán.

### Tập dữ liệu chuẩn (Benchmarks)

| Bộ dữ liệu | Nguồn | Đặc điểm nổi bật |
|------------|-------|------------------|
| **ASSISTments2009** (skill-builder) | ASSISTments platform | Benchmark kinh điển của KT. Thực đo: 3.884 HS · 337.550 tương tác · 123 khái niệm · trung vị chuỗi **26** · đúng 0,6534 |
| **ASSISTments2017** | ASSISTments Data Mining Competition | Chuỗi rất dài → kiểm tra suy giảm trí nhớ của DKT. Thực đo: 1.708 HS · 942.785 tương tác · 102 khái niệm · trung vị chuỗi **441** · đúng **0,3727** (bộ khó nhất) |
| **Statics2011** | CMU DataShop | Khoá học có cấu trúc chặt → đồ thị khái niệm thưa nhất (ρ = 0,096). Thực đo: 333 HS · 189.292 tương tác · 98 khái niệm · trung vị chuỗi **634** · đúng **0,7654** |
| **Junyi Academy** | Junyi Academy (Đài Loan) | **Bộ duy nhất có đồ thị tiền đề của chuyên gia** → điều kiện cần cho hai biến thể `prerequisite` của GKT. Thực đo: 191.874 HS · **25.853.389** tương tác · 722 khái niệm · trung vị chuỗi **20** nhưng cực đại **22.067** (bộ lệch nhất) · đúng **0,8288** (bộ dễ nhất) |

Chi tiết so sánh chéo: [`docs/notes/dataset_comparison.md`](docs/notes/dataset_comparison.md).

### Thước đo đánh giá

* **Chất lượng dự đoán:** AUC (*Area Under ROC Curve*), ACC (*Accuracy*), RMSE.
* **Chi phí tính toán:** thời gian huấn luyện / epoch, bộ nhớ GPU tiêu thụ (peak), số tham số.

### Đóng góp dự kiến

1. Cung cấp góc nhìn thực nghiệm toàn diện về sự tiến hóa thuật toán KT qua các mốc **2015 – 2019 – 2020**.
2. Đưa ra khuyến nghị chọn lựa mô hình tối ưu dựa trên đặc thù dữ liệu (dung lượng, độ dài
   chuỗi tương tác, có hay không có đồ thị khái niệm).

---

## 2. Cách cài đặt bằng `uv`

Dự án **bắt buộc** dùng [`uv`](https://docs.astral.sh/uv/) làm package manager.
Không dùng `pip`, `conda` hay `poetry`.

### 2.1. Cài đặt `uv`

```bash
# Linux / macOS
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2.2. Tạo môi trường và cài phụ thuộc

```bash
git clone <repo-url> knowledge-tracing-comparison
cd knowledge-tracing-comparison

# uv tự đọc .python-version (3.11), tự tải Python nếu chưa có,
# tạo .venv và cài đúng phiên bản đã ghim trong uv.lock
uv sync

# Kèm nhóm công cụ phát triển (ruff, black, mypy, pytest, jupyterlab...)
uv sync --group dev

# Kèm framework tham chiếu pyKT (dùng để đối chiếu kết quả tái hiện)
uv sync --extra pykt
```

### 2.3. Chạy lệnh trong môi trường

```bash
# Không cần "activate": uv run tự dùng .venv của dự án
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

# Nếu vẫn muốn activate thủ công
source .venv/bin/activate     # Windows: .venv\Scripts\activate
```

### 2.4. Thêm / bớt phụ thuộc

```bash
uv add <package>                 # thêm vào [project.dependencies]
uv add --group dev <package>     # thêm vào nhóm dev
uv remove <package>              # loại bỏ
uv lock --upgrade                # cập nhật lockfile
```

> **Lưu ý về PyTorch.** `uv sync` mặc định lấy bánh xe (wheel) PyTorch từ PyPI đã kèm
> CUDA runtime. Nếu chỉ dùng CPU hoặc cần bản CUDA khác, khai báo index riêng
> trong `pyproject.toml` theo hướng dẫn
> [uv – PyTorch integration](https://docs.astral.sh/uv/guides/integration/pytorch/).
>
> **Lưu ý về PyTorch Geometric.** Các phần mở rộng biên dịch tùy chọn
> (`torch-scatter`, `torch-sparse`) **không bắt buộc** cho GKT; chỉ cài khi cần
> tối ưu hiệu năng, theo wheel index tương ứng phiên bản torch/CUDA.

### 2.5. Kiểm tra chất lượng mã nguồn

```bash
uv run ruff check src scripts
uv run black --check src scripts
uv run mypy src
uv run pytest
```

---

## 3. Cấu trúc thư mục

```text
knowledge-tracing-comparison/
├── README.md                       # tài liệu này
├── pyproject.toml                  # metadata + dependency (quản lý bằng uv)
├── uv.lock                         # lockfile — cam kết vào git để tái lập thí nghiệm
├── .python-version                 # ghim Python 3.11
├── .gitignore
│
├── data/                           # dữ liệu (KHÔNG commit)
│   ├── raw/                        # dữ liệu thô tải về từ nguồn gốc
│   └── processed/                  # chuỗi tương tác đã chuẩn hóa (.pkl / .npz)
│
├── src/                            # thư viện mã nguồn của dự án
│   ├── __init__.py
│   ├── data/                       # download, preprocess, dataset, split, graph
│   ├── models/                     # base + wrapper DKT / GKT / AKT + registry
│   ├── training/                   # trainer, loss, scheduler, hpo
│   ├── evaluation/                 # metrics, profiler, analysis, report
│   └── utils/                      # config, logging, seed, paths, plotting
│
├── notebooks/                      # khảo sát dữ liệu (EDA), thử nghiệm nhanh
│
├── experiments/
│   ├── configs/                    # cấu hình YAML cho từng mô hình / bộ dữ liệu
│   ├── logs/                       # log huấn luyện, TensorBoard
│   ├── checkpoints/                # trọng số mô hình tốt nhất
│   └── results/                    # kết quả dạng JSON / CSV
│
├── reports/
│   ├── latex/                      # báo cáo LaTeX chính
│   │   ├── main.tex
│   │   ├── chapters/               # 5 chương + tóm tắt + phụ lục
│   │   ├── figures/                # hình ảnh dùng trong báo cáo
│   │   ├── tables/                 # bảng .tex sinh tự động từ code
│   │   └── references.bib
│   ├── slides/                     # slide bảo vệ (beamer) + numbers.tex sinh tự động
│   └── figures/                    # hình xuất ra từ code (nguồn để copy sang latex/)
│
├── scripts/                        # script chạy thực nghiệm đầu-cuối
│
├── tests/                          # unit test
│
└── docs/
    └── PLAN.md                     # kế hoạch chi tiết 4 giai đoạn (Tuần 1–14)
```

---

## 4. Cách chạy (sau khi hoàn thành Giai đoạn 2–3)

> Các lệnh dưới đây mô tả **giao diện dòng lệnh dự kiến**. Mã nguồn tương ứng sẽ
> được cài đặt ở Giai đoạn 2 và 3 — xem [`docs/PLAN.md`](docs/PLAN.md).

### 4.1. Chuẩn bị dữ liệu

```bash
# Xem bộ nào đã có trên đĩa
uv run python scripts/download_data.py --status

# Tải dữ liệu thô về data/raw/ (chỉ assist2009 tải được tự động)
uv run python scripts/download_data.py --dataset assist2009

# Tiền xử lý thành chuỗi tương tác trong data/processed/
uv run python scripts/preprocess.py --dataset assist2009 --max-seq-len 200

# Sinh các biến thể đồ thị khái niệm cho GKT
# (dense + transition cho mọi bộ; thêm 2 biến thể prerequisite riêng cho junyi)
uv run python scripts/build_graph.py --dataset assist2009

# Xuất Bảng 3.1 sang LaTeX
uv run python scripts/make_dataset_table.py
```

Riêng Junyi dựng **hai** bản: bản đầy đủ cho thống kê mô tả và bản mẫu con 20.000
học sinh cho huấn luyện (GPU 4 GB không chạy nổi 25,9 triệu tương tác):

```bash
uv run python scripts/preprocess.py  --dataset junyi                      # bản đầy đủ
uv run python scripts/preprocess.py  --dataset junyi --max-learners 20000 # bản huấn luyện
uv run python scripts/build_graph.py --dataset junyi --processed-name junyi_sub20000
```

### 4.2. Huấn luyện một mô hình

```bash
# Dạng ngắn: tự tìm experiments/configs/<model>_<dataset>.yaml
uv run python scripts/train.py --model dkt --dataset assist2009 --fold 0

# Hoặc chỉ đích danh file cấu hình
uv run python scripts/train.py --config experiments/configs/gkt_assist2009.yaml

# Kiểm tra cấu hình + dữ liệu + tính toàn vẹn phần chia, không huấn luyện
uv run python scripts/train.py --model dkt --dataset junyi --dry-run

# Chạy thử 1 epoch batch nhỏ để kiểm tra đường ống
uv run python scripts/train.py --model dkt --dataset assist2009 --smoke
```

Cấu hình **phân tầng** `_base.yaml` → `datasets/<bộ>.yaml` → `<model>_<bộ>.yaml`,
nên mỗi dữ kiện chỉ khai báo một lần (xem
[`experiments/configs/README.md`](experiments/configs/README.md)). Mọi cờ CLI đều
ghi đè được, và bản cấu hình **đã hợp nhất** được lưu cạnh kết quả — thứ khiến một
lần chạy tái lập được là bản đó, không phải file gốc.

**Trạng thái mô hình:** `dkt` ✅ · `gkt` ✅ · `akt` ✅ — cả ba đã cài, có test và
đã chạy thật ít nhất một fold. `--dry-run` vẫn hữu ích để kiểm chứng cấu hình,
dữ liệu và tính toàn vẹn phần chia trước khi tốn GPU.

**Kết quả chính thức** — toàn bộ **306 lượt chạy** của Giai đoạn 3 đã hoàn tất
(DKT/AKT: 3 seed × 5 fold trên cả bốn bộ; GKT: 1 seed × 3 fold, không chạy trên Junyi).
Test AUC, trung bình ± độ lệch chuẩn:

| Test AUC | DKT | GKT | AKT | Baseline (đa số) |
|---|---:|---:|---:|---:|
| ASSISTments2009 | 0,8200 ± 0,0006 | 0,8257 ± 0,0004 \* | 0,8228 ± 0,0019 | 0,6661 |
| ASSISTments2017 | 0,7214 ± 0,0007 | 0,7391 ± 0,0003 \* | **0,7413 ± 0,0012** | 0,6272 |
| Statics2011 | 0,7582 ± 0,0014 | 0,7653 ± 0,0008 \* | **0,8036 ± 0,0036** | 0,7477 |
| Junyi Academy | 0,7912 ± 0,0005 | — (không chạy) | **0,8058 ± 0,0007** | 0,8323 |

\* ô chỉ có 3 lượt chạy trên **một seed**, nên không được coi là thắng dù số cao hơn:
độ lệch chuẩn của nó bỏ sót biến thiên do khởi tạo.

| Giây/epoch · đỉnh VRAM | DKT | GKT | AKT |
|---|---:|---:|---:|
| ASSISTments2009 | 0,55 · 190 MiB | 156,19 · 2.157 MiB | 12,20 · 865 MiB |
| ASSISTments2017 | 0,66 · 190 MiB | 224,03 · 1.806 MiB | 14,48 · 865 MiB |
| Statics2011 | 0,25 · 108 MiB | 37,45 · 1.733 MiB | 3,04 · 865 MiB |
| Junyi Academy | 3,63 · 110 MiB | — | 62,24 · 869 MiB |

Ba mô hình **xếp hạng khác nhau trên ba trục chi phí** (số tham số, thời gian, bộ
nhớ): AKT có gấp ~12 lần số tham số của GKT nhưng chạy nhanh hơn ~13 lần mỗi epoch.
Toàn bộ số liệu, kiểm định thống kê và ba nghiên cứu biến thiên (RQ1–RQ3) nằm trong
báo cáo [`reports/latex/main.pdf`](reports/latex); mọi bảng/hình trong đó sinh tự
động từ `experiments/results/` bằng `scripts/make_report.py`.

<details>
<summary><b>Sự cố thường gặp: cuDNN version mismatch</b></summary>

Nếu `train.py` báo *"cuDNN is unusable for recurrent layers"*, nguyên nhân là bản
cuDNN của hệ thống trong `LD_LIBRARY_PATH` che mất bản PyTorch tự đóng gói. Đặt bản
đóng gói lên trước:

```bash
export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.11/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH"
```

Hoặc chạy với `--no-cudnn` (dùng kernel thuần, chậm hơn rõ rệt). `train.py` kiểm tra
việc này **trước khi** nạp dữ liệu — trên Junyi bước nạp mất vài phút, và lỗi cuDNN
nếu không kiểm tra sớm sẽ chỉ lộ ra sau quãng chờ đó.
</details>

### 4.3. Đánh giá & so sánh

```bash
# Đánh giá một checkpoint
uv run python scripts/evaluate.py --checkpoint experiments/checkpoints/dkt_assist2009/best.pt

# Chạy toàn bộ ma trận thí nghiệm, theo thứ tự ưu tiên (~42 giờ GPU, resume được)
uv run bash scripts/run_phase3.sh
uv run bash scripts/run_phase3.sh --dry-run   # xem kế hoạch + thời gian, không chạy gì

# Tổng hợp kết quả -> bảng LaTeX + hình vẽ (một lệnh, sinh lại tất cả)
uv run python scripts/make_report.py
```

Ma trận **không cân xứng, có chủ ý**: DKT và AKT chạy đủ 3 seed × 5 fold trên cả bốn
bộ; GKT chỉ 1 × 3; GKT trên Junyi không chạy (`RUN_GKT_JUNYI`, ~15,6 giờ/fold). Lý do
đo được nằm ở `docs/PLAN.md` mục 3.4. Mọi ô có ít lần chạy hơn 3 × 5 được đánh dấu `*`
trong bảng **tự động**, dựa trên số lượt đọc từ đĩa.

### 4.4. Biên dịch báo cáo LaTeX và slide bảo vệ

Cả hai dùng **XeLaTeX** (tiếng Việt qua `polyglossia`), không dùng pdfLaTeX. Báo cáo
thêm **biber** cho thư mục tài liệu tham khảo:

```bash
# Báo cáo -> reports/latex/main.pdf (82 trang)
cd reports/latex && latexmk -xelatex main.tex
# hoặc thủ công: xelatex main.tex && biber main && xelatex main.tex && xelatex main.tex

# Slide bảo vệ -> reports/slides/slides.pdf (19 slide)
cd reports/slides && latexmk -xelatex slides.tex
```

Mọi tệp trong `reports/latex/tables/`, `reports/figures/` và
`reports/slides/numbers.tex` là **đầu ra sinh tự động** — không sửa tay; chạy lại
`scripts/make_report.py` là cách duy nhất để đổi số liệu. Slide cũng tuân quy ước đó:
mọi con số trong slide đến từ `numbers.tex` (sinh bởi `scripts/make_slide_numbers.py`)
hoặc từ hình trong `reports/figures/`, không gõ tay.

---

## 5. Trạng thái dự án

| Giai đoạn | Nội dung | Thời gian | Trạng thái |
|-----------|----------|-----------|-----------|
| **1** | Thiết lập dự án, tổng quan tài liệu, tiền xử lý dữ liệu | Tuần 1–3 | ✅ Hoàn thành — pipeline chạy đầu-cuối trên **đủ 4/4 bộ**; Junyi dùng bản mẫu con 20.000 học sinh cho huấn luyện ([`docs/PLAN.md`](docs/PLAN.md) mục 1.7) |
| **2** | Cài đặt & kiểm thử 3 mô hình DKT, GKT, AKT | Tuần 4–8 | ✅ Hoàn thành — cả ba mô hình có test tự động và đã chạy thật |
| **3** | Chạy thực nghiệm, biến thiên tham số, so sánh | Tuần 9–11 | ✅ Hoàn thành — **306/306 lượt chạy**, gồm RQ1 (36), RQ2 (6), RQ3 (135). Phạm vi đã cắt giảm có chủ ý: [`docs/PLAN.md`](docs/PLAN.md) mục 3.4 |
| **4** | Tổng hợp kết quả, viết báo cáo LaTeX | Tuần 12–14 | 🚧 Gần xong — `main.pdf` **82 trang**, biên dịch sạch (0 lỗi, 0 tham chiếu thiếu, 0 hộp tràn/thưa), 13 hình, 15 bảng, 44 tài liệu tham khảo; **slide bảo vệ 19 trang** đã có. Còn lại: đọc soát lần cuối và gắn tag `v1.0` |

Chi tiết công việc, sản phẩm đầu ra và công cụ của từng giai đoạn: **[`docs/PLAN.md`](docs/PLAN.md)**.

---

## 6. Tài liệu tham khảo chính

1. Piech, C. et al. (2015). *Deep Knowledge Tracing*. **NeurIPS 2015**.
2. Nakagawa, H., Iwasawa, Y., & Matsuo, Y. (2019). *Graph-based Knowledge Tracing:
   Modeling Student Proficiency Using Graph Neural Network*. **WI 2019**.
3. Ghosh, A., Heffernan, N., & Lan, A. S. (2020). *Context-Aware Attentive Knowledge
   Tracing*. **KDD 2020**.
4. Liu, Z. et al. (2022). *pyKT: A Python Library to Benchmark Deep Learning based
   Knowledge Tracing Models*. **NeurIPS 2022 Datasets & Benchmarks**.
   → <https://github.com/pykt-team/pykt-toolkit>

---

## 7. Quy ước làm việc

* **Ngôn ngữ:** mã nguồn và comment viết bằng **tiếng Anh**; tài liệu, kế hoạch và
  báo cáo viết bằng **tiếng Việt**.
* **Package manager:** chỉ dùng `uv`.
* **Tái lập:** mọi thí nghiệm cố định seed và ghi lại cấu hình đầy đủ trong
  `experiments/configs/`; `uv.lock` được commit.
* **Định dạng mã:** `ruff` + `black` (line length 100), `isort` profile black.

## 8. Giấy phép

MIT License — xem `pyproject.toml`.
