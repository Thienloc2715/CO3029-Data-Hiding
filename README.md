# CO3029 · Data Hiding

**Scientific Paper Recommendation & Reading Priority Ranking**

Bài tập lớn môn Khai phá dữ liệu · Học kì 261  
Trường Đại học Bách khoa – ĐHQG TP.HCM

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![Execution](https://img.shields.io/badge/Ensemble-CPU-2563EB) ![Verification](https://img.shields.io/badge/Verification-PASS-16803C) ![Docker](https://img.shields.io/badge/Docker-Not_required-64748B)

[Hướng dẫn tái lập chi tiết](REPRODUCE.md) · [Chạy kiểm tra](#1-chạy-kiểm-tra-submission) · [Tái tạo ensemble](#2-tái-tạo-toàn-bộ-ensemble) · [Đánh giá local](#3-đánh-giá-local-trên-dữ-liệu-gốc) · [Cấu trúc](#5-cấu-trúc-repository)

---

## Tổng quan

**Cuộc thi:** [Assignment Data Mining - 261](https://www.kaggle.com/competitions/assignment-data-mining-261) · **Nhóm:** Data Hiding.

Nhóm xây dựng danh sách ưu tiên đọc cho 596 bài báo khoa học. Mỗi bài nhận một giá trị `priority` hữu hạn; điểm cao hơn được đọc trước. Các bài có điểm 0 nằm ngoài danh sách đề xuất. Hệ thống kết hợp phân loại, stacking và các dự đoán thành phần để cân bằng độ liên quan ở đầu danh sách và độ bao phủ bài liên quan.

| Kết quả cuối cùng | Giá trị |
|:--|--:|
| Private leaderboard | **0.65100** |
| Public leaderboard | **0.68066** |
| Hạng Private | **5** |
| Số bài được đề xuất | **318 / 596 (53,36%)** |

**Submission chính:** [ketthucroinhe.csv](submissions/ketthucroinhe.csv) · [Manifest ba bản nộp](submissions/manifest.json) · [Runbook tái lập](REPRODUCE.md).

Nguồn điểm: kết quả Kaggle được nhóm ghi nhận. Hai bước tái tạo CSV đã được chạy độc lập trên CPU và khớp từng byte với bản nộp tải lại từ Kaggle.

> [!IMPORTANT]
> Giảng viên có thể chạy ngay mức 1 và mức 2 bằng CPU, không cần GPU, Docker, dữ liệu huấn luyện hay cache 15 GB. Mức 3 cung cấp thực nghiệm kiểm định bổ sung trên train gốc. Mã huấn luyện gốc B10/v8 chưa được thu hồi đầy đủ; vì vậy repository chưa bảo đảm tái huấn luyện toàn bộ các mô hình từ đầu.

## 1. Chạy kiểm tra submission

**Bước 1.** Clone repository riêng tư bằng GitHub Desktop (hoặc tải ZIP qua nút **Code → Download ZIP** sau khi được cấp quyền).

**Bước 2.** Mở Terminal / PowerShell tại thư mục gốc chứa `verify.py`. Khuyến nghị Python 3.12.

```bash
python verify_all.py
python verify.py
```

Nếu Windows dùng Python Launcher, có thể thay `python` bằng `py -3.12`.

| Kiểm tra | Kết quả kỳ vọng |
|:--|:--|
| Số ID hợp lệ | 596 |
| Số priority dương | 318 |
| Số priority bằng 0 | 278 |
| Kết quả so sánh CSV | PASS – trùng từng byte |

`verify_all.py` kiểm tra metadata, 596 ID, số bài chọn, ưu tiên hữu hạn và SHA-256 của cả ba submission đã chọn; `verify.py` kiểm tra riêng F318. Tệp tạo ra tại `generated/F318_final_huber_cliff_k318.csv`. Bước này lấy F337 lưu trong repository để kiểm tra phép cắt top-318.

## 2. Tái tạo toàn bộ ensemble

Đây là mức tái lập đầy đủ **bước kết hợp mô hình** từ năm CSV dự đoán gốc đã được lưu. S1-mix tham gia cổng lựa chọn; bốn nhóm còn lại đóng góp điểm.

Mở terminal tại thư mục gốc:

```bash
python -m venv .venv
```

**Windows (PowerShell hoặc Command Prompt)**

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce_ensemble.py
```

**Linux / macOS**

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce_ensemble.py
```

Script chạy độc lập công thức `build_final_F`, tạo F337 rồi F318, so sánh cả hai tệp với bản lưu và so sánh F318 với `ketthucroinhe.csv`.

| Nhánh | File dự đoán gốc | Trọng số / vai trò |
|:--|:--|--:|
| S1-mix | `final_twostage_stack_mix_a0_25_t0_31_20261202_093312.csv` | Cổng chọn |
| S1-iso | `final_twostage_stack_iso_20261202_093312.csv` | 44% |
| B10 | `bench10_HM_fwd_sel_stack_iso_ref_20261112_115557.csv` | 13% |
| S4 | `bench2_HM_REF_c_u_h_nh_n_p_egthr_0_22_20261104_070423.csv` | 19% |
| v8 | `submission_v8_decoupled_grand22.csv` | 24% |

### Kiến trúc bước kết hợp

```mermaid
flowchart TD
    A["S1-iso · 44%"] --> E["Căn chỉnh điểm và Huber clipping"]
    B["B10 · 13%"] --> E
    C["S4 · 19%"] --> E
    D["v8 · 24%"] --> E
    E --> G["Cổng đồng thuận và top 337"]
    S["S1-mix"] --> G
    G --> F["Top 318 · F318"]
    F --> H["ketthucroinhe.csv"]
```

Căn chỉnh tuyến tính trên các bài cùng được chọn, penalty 0,25 cho điểm bị cắt, giới hạn sai lệch quanh trung vị ±0,65, sau đó tổng có trọng số và cổng lựa chọn. Cổng yêu cầu S1-mix hoặc v8 chọn bài và tối thiểu hai trong bốn họ dự đoán chọn bài. Giữ top 337, tiếp theo giữ top 318 và đặt các ưu tiên còn lại thành 0.

### Kết quả kiểm chứng

```text
PASS F_final_4family_huber_k337.csv
PASS F318_final_huber_cliff_k318.csv
PASS: all 596 IDs; F337=337 positive; F318=318 positive, 278 zero
PASS: F318 byte-for-byte matches Kaggle download ketthucroinhe.csv
```

| Tệp | SHA-256 |
|:--|:--|
| F337 | `0314558730e28ed80170250de6388de713fe26f6ed79513c4279b7d24eb316ed` |
| F318 | `0e4ecccdd5a5a3aceaff19861ae3f1e5e191a2510f5aace43e216762052efa0c` |

Môi trường đã kiểm thử: Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0. Bước ensemble có tính xác định, không sử dụng random seed. Thời gian tính sau khi cài thư viện chỉ khoảng vài giây trên máy kiểm thử; thời gian cài đặt phụ thuộc môi trường và mạng.

## 3. Đánh giá local trên dữ liệu gốc

### Dữ liệu và kiểm tra chất lượng

Tải dữ liệu từ tab **Data** của cuộc thi *Assignment Data Mining - 261* (theo quyền truy cập được cấp). Giải nén ba tệp chính thức vào `data/`.

| Tệp | Nội dung |
|:--|:--|
| `data/train.csv` | 2.494 bài có nhãn 1–5 |
| `data/Test.csv` | 596 bài không có nhãn; định dạng RTF bọc CSV được script xử lý |
| `data/Submission.csv` | Mẫu ID và priority |

Dữ liệu chính thức và cache lớn được giữ bên ngoài Git. Hash được ghi trong [audit/source_sha256.txt](audit/source_sha256.txt). Chạy:


```bash
python verify_all.py --data-dir data
python audit/audit_data.py data/train.csv data/Test.csv --sample data/Submission.csv
```

Kỳ vọng 2.494 ID train, 596 ID test, không trùng ID nội bộ hay giữa hai tập; ID test trùng tập ID submission mẫu. Đã đối chiếu riêng tập 596 ID của F318 với Submission.csv chính thức, kết quả khớp hoàn toàn. Hash đầu vào và thống kê được lưu trong `audit/`.

### Baseline CPU bổ sung (tái tạo Bảng 14 và Bảng 15 trong báo cáo)

```bash
python -m pip install -r requirements-validation.txt
python audit/baseline_oof.py data/train.csv
```

Chạy trong cùng môi trường Python đã tạo ở mục 2; thay `python` bằng `.\.venv\Scripts\python.exe` ở Windows hoặc `.venv/bin/python` ở Linux/macOS nếu chưa kích hoạt môi trường. Phần baseline đã chạy lại trên 15 fold và cho đúng các số làm tròn 5 chữ số trong bảng. Mã này dùng train có nhãn, không dùng phân hoạch test hay dự đoán test. Các title/DOI trùng được gom nhóm trước khi chia StratifiedGroupKFold 5 fold, lặp với seed 42, 7 và 2026. TF-IDF, one-hot và Logistic Regression được fit trong mỗi fold huấn luyện; các fold đánh giá dùng bài ngoài ICLP. Ngưỡng quyết định dựa vào lợi ích kỳ vọng.

| Phương pháp | Ngưỡng | Q | R | HM trung bình |
|:--|--:|--:|--:|--:|
| Venue prior | 0.20 | 0.35552 | 1.00000 | 0.52452 |
| TF-IDF + LR | 0.15 | 0.42873 | 0.93024 | 0.58689 |
| TF-IDF + LR | 0.20 | 0.45934 | 0.85225 | 0.59682 |
| TF-IDF + LR | 0.25 | 0.49134 | 0.76067 | 0.59671 |
| TF-IDF + LR | 0.30 | 0.53471 | 0.65094 | 0.58648 |

Nguồn: `audit/baseline_fold_metrics.csv` (15 lượt chấm), `audit/baseline_cases.csv` (hai ca có nhãn thật). Kết quả có thể chênh nhẹ theo nền tảng và phiên bản thư viện. Đây là baseline đánh giá bổ sung, không phải mô hình sinh F318. Không sử dụng điểm Public Kaggle làm bằng chứng đánh giá độc lập.

### Nhật ký thực nghiệm của các nhánh GPU

| Cấu hình | HM tập A (train) | HM tập B (train) |
|:--|--:|--:|
| Đối chứng | 0.62434 | 0.63233 |
| S4 / Benchmark 2 | 0.64027 | 0.66258 |
| Benchmark 10 | 0.62714 | 0.67055 |

Lưu vết tại `results/` (validation ngày 06/11 và benchmark 10 ngày 12/11). A/B là tập chấm nội bộ từ train với hạn chế độc lập OOF và nguồn thiết kế phân hoạch được nêu trong báo cáo; không phải holdout độc lập hoàn toàn hoặc validation của F318.

## 4. Notebook huấn luyện và giới hạn tái lập

| Notebook | Vai trò |
|:--|:--|
| [pipeline.ipynb](notebooks/pipeline.ipynb) | Mô hình thành phần, luật kết hợp, stacking; nhánh S1-mix và S1-iso |
| [benchmark2_colab.ipynb](notebooks/benchmark2_colab.ipynb) | Nhánh S4 |
| `requirements-training.txt` | Danh sách thư viện huấn luyện gốc |

Phân loại Logistic Regression, mô hình biểu diễn văn bản (TF-IDF, encoder, LLM), clustering KMeans, luật kết hợp, kNN/đồ thị và stacking được sử dụng ở các nhánh. Dữ liệu ngoài gồm metadata qua OpenAlex và Semantic Scholar; các bước transductive dùng metadata test không nhãn. Cấu hình gốc dùng Google Colab hoặc máy có GPU, `DATA_DIR` mặc định `/content/drive/MyDrive/test_data`, cache `runs/v1/cache`, base-fold seed 42 và meta-fold seed 7 (benchmark 2). Nhật ký thực nghiệm GPU dùng RTX PRO 6000 Blackwell khoảng 96 GB VRAM và bf16; môi trường log 06/11 gồm Python 3.13.16, PyTorch 2.11.0+cu130, scikit-learn 1.9.1, Transformers 5.22.1. Tệp `requirements-training.txt` không khóa toàn bộ phiên bản GPU. Chưa có nhật ký thời gian train đủ để ước lượng tin cậy.

Notebook được lưu để kiểm tra code gốc; Benchmark 2 đã bỏ output cell, giữ nguyên source. Không chạy lại notebook dựa vào nguồn phân hoạch test chưa được xác minh. Mã train gốc B10/v8 chưa thu hồi được. Bước ensemble tái lập chính xác từ CSV nhóm đã nộp không phụ thuộc các tệp phân hoạch này. Nhóm sử dụng AI hỗ trợ phân tích và mã trộn; có tham khảo điểm Public khi chọn cấu hình. Kết quả leaderboard do Kaggle tính bằng nhãn ẩn; không thể tính lại điểm Private tại local.

## 5. Cấu trúc repository

```text
CO3029-Data-Hiding/
├── README.md
├── REPRODUCE.md                # Runbook từng bước
├── verify_all.py               # Kiểm tra 3 CSV đã chọn
├── verify.py                    # Kiểm tra nhanh F318 từ F337
├── reproduce_ensemble.py        # Tạo lại F337 và F318
├── requirements.txt            # Môi trường ensemble trên CPU
├── requirements-validation.txt # Thêm thư viện đánh giá
├── requirements-training.txt   # Thư viện huấn luyện gốc
├── notebooks/                 # Hai notebook của nhóm
├── src/                       # Hàm trộn, metric và baseline gốc
├── predictions/               # Năm CSV đầu vào ensemble
├── submissions/               # Bản nộp và file reference
├── audit/                     # Script và kết quả phân tích báo cáo
├── results/                   # Nhật ký validation và SHA-256
├── data/                      # Hướng dẫn đặt dữ liệu chính thức
└── docs/                      # Trích quy định bài tập
```

## 6. Các bản nộp được ghi nhận

| Submission đã chọn | Số bài | Public | Private | SHA-256 (16 ký tự đầu) |
|:--|--:|--:|--:|:--|
| [`ketthucroinhe.csv`](submissions/ketthucroinhe.csv) | 318 | 0.68066 | 0.65100 | `0e4ecccdd5a5a3ac` |
| [`Infinity.csv`](submissions/Infinity.csv) | 331 | 0.67833 | 0.64758 | `7efe685df8293868` |
| [`final_twostage_stack_mix_a0_25_t0_31_20261202_093312.csv`](predictions/final_twostage_stack_mix_a0_25_t0_31_20261202_093312.csv) | 337 | 0.67698 | 0.64778 | `ea807e235f6dfabd` |

Điểm và thứ hạng lấy từ ghi nhận Kaggle của nhóm. Cả ba CSV nguyên bản được kiểm tra bằng `verify_all.py`. Numeric submission ID chưa hiển thị trong ảnh Submissions, nên [manifest](submissions/manifest.json) ghi tên file, điểm và SHA-256 đầy đủ. Không tự đặt ID.

## 7. Thành viên

| Thành viên | MSSV |
|:--|:--|
| Trần Thiên Lộc | 2352715 |
| Dương Lê Nhật Duy | 2352171 |
| Nguyễn Bùi Minh Khôi | 2352610 |
| Đinh Đoàn Vy | 2353350 |
| Bùi Đăng Khoa | 2252344 |

**Giảng viên:** ThS. Vũ Ngọc Tú · CO3029, HCMUT.

### Nguồn tham khảo

- [SciBERT](https://aclanthology.org/D19-1371/) · [SciRepEval / SPECTER2](https://aclanthology.org/2023.emnlp-main.338/) · [LoRA](https://arxiv.org/abs/2106.09685).
- [OpenAlex](https://arxiv.org/abs/2205.01833) · [Semantic Scholar Open Data Platform](https://arxiv.org/abs/2301.10140).
- [Quy định bài tập](docs/assignment_rules_excerpt.md) và nhật ký thực nghiệm nội bộ nhóm.

---

Repository riêng tư được chuẩn bị cho mục đích chấm bài. Nhóm lưu nguyên CSV đã nộp, dữ liệu và cache bên ngoài Git, chỉ cấp quyền truy cập cho đối tượng được phép.
