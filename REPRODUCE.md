# Hướng dẫn tái lập kết quả · Data Hiding

Tài liệu này phân biệt kiểm chứng file, tái tạo ensemble và thực nghiệm có nhãn. Không yêu cầu Docker.

## 0. Tải source code

Truy cập GitHub riêng tư của nhóm sau khi được cấp quyền. Clone bằng GitHub Desktop hoặc chọn Code → Download ZIP, giải nén và mở terminal tại thư mục chứa README.md. Khuyến nghị Python 3.12 (môi trường đã kiểm thử 3.12.16).

## 1. Kiểm tra ba bản nộp (CPU, Python chuẩn)

```bash
python verify_all.py
python verify.py
```

Lệnh đầu kiểm tra 596 ID duy nhất, cùng tập ID, priority hữu hạn và không âm, không trùng priority dương, số bài được chọn và SHA-256 của ba CSV đã chọn. Lệnh thứ hai tạo F318 từ F337. Mỗi lệnh mất vài giây hoặc ít hơn trên máy kiểm thử. Không dùng nhãn test.

## 2. Tái tạo F337 và F318 từ năm CSV mô hình

Từ thư mục gốc:

```bash
python -m venv .venv
```

Windows:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce_ensemble.py
```

Linux/macOS:

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce_ensemble.py
```

Đầu vào trong predictions/. Kết quả ở generated/, không ghi đè CSV đã nộp.
Kỳ vọng F337 có 337 điểm dương, F318 có 318 điểm dương, cả hai khớp byte với reference. F318 khớp chính xác bản Kaggle ketthucroinhe.csv.
Môi trường CPU đã thử: NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0.

## 3. Kiểm chứng dữ liệu và thực nghiệm CPU trong báo cáo

Tải [dữ liệu chính thức](https://www.kaggle.com/competitions/assignment-data-mining-261/data), giải nén vào data/ để có train.csv, Test.csv, Submission.csv.

```bash
python verify_all.py --data-dir data
python audit/audit_data.py data/train.csv data/Test.csv --sample data/Submission.csv
```

Checksum của bản dữ liệu nhóm lưu nằm ở audit/source_sha256.txt. Nếu bản tải khác byte (chẳng hạn do chuyển định dạng), giữ nguyên bản, xác minh nguồn và không giả định kết quả kiểm chứng checksum thành công. Script audit hỗ trợ Test.csv dạng RTF bọc CSV của bản nhóm đang lưu.

Chạy bằng môi trường mục 2:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-validation.txt
.\.venv\Scripts\python.exe audit/baseline_oof.py data/train.csv
```

Linux/macOS thay `.\.venv\Scripts\python.exe` bằng `.venv/bin/python`.
Thực nghiệm TF-IDF + Logistic Regression dùng 5 fold theo nhóm title/DOI, 3 seed (42, 7, 2026). 75 dòng kết quả tương ứng 15 fold × 5 cấu hình, khớp với baseline_fold_metrics.csv trong lần chạy kiểm thử. HM đối chứng 0.52452; TF-IDF + LR ngưỡng 0.20 đạt 0.59682. Không sử dụng dữ liệu test để huấn luyện baseline. Đây là bằng chứng bổ sung có nhãn, không phải validation riêng của F318.

## 4. Huấn luyện các nhánh gốc: hiện trạng

- notebooks/pipeline.ipynb lưu source gốc của nhánh S1; notebooks/benchmark2_colab.ipynb lưu source benchmark 2. requirements-training.txt là danh sách thư viện gốc.
- Cấu hình DATA_DIR trỏ đến Drive. Mô hình sử dụng cache runs/v1/cache để tránh tính lại; log ghi RTX PRO 6000 khoảng 96 GB VRAM, bf16. Cache không nằm trong repository; thời gian huấn luyện đầy đủ không có nhật ký xác minh.
- Notebook gốc có phụ thuộc tệp phân hoạch chưa xác minh nguồn. Không dùng phân hoạch test chưa rõ nguồn gốc để tạo hoặc đánh giá mô hình mới. Có thể kiểm tra source, nhưng chưa có quy trình huấn luyện từ dữ liệu gốc được xác minh đầy đủ.
- Chưa thu hồi mã train gốc B10 hoặc v8. Các dự đoán CSV từ cả hai nhánh đã được kiểm chứng là đủ cho bước ensemble ở mục 2.
- Metadata từ OpenAlex, Semantic Scholar và mô hình pretrained có thể thay đổi theo thời điểm, GPU và phiên bản. Không khẳng định retrain khớp từng byte. Không suy nhãn hoặc phần chia ẩn.

## 5. Phạm vi kết quả

Ba file selected được lưu định danh theo tên và SHA-256 trong submissions/manifest.json. Numeric submission ID không hiển thị trên ảnh nhóm lưu, do đó ghi null thay vì tạo ID. Giá trị leaderboard và thứ hạng là kết quả Kaggle đã ghi nhận. Điểm Private không được tính lại tại local vì nhãn test ẩn. 
