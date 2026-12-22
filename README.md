# CO3029 — Data Hiding

Bài tập lớn Data Mining, Học kì 261. Cuộc thi Assignment Data Mining - 261.
Nhiệm vụ dự đoán thứ tự đọc 596 bài báo. Submission có cột id,priority, priority càng cao càng ưu tiên.

## Kiểm chứng nhanh (không Docker, không GPU)

Khuyến nghị Python 3.12 (đã kiểm thử với 3.12.16). Mở terminal tại thư mục gốc repository:

```bash
python verify.py
```

Kiểm chứng bước top-318 từ F337, không cần thư viện ngoài. File tạo ra nằm trong generated/.
Kỳ vọng PASS, 596 dòng, 318 priority dương, 278 priority bằng 0.

## Tái tạo toàn bộ ensemble từ dự đoán gốc (CPU)

```bash
python -m venv .venv
```

Windows: `.venv\Scripts\activate` (Command Prompt), hoặc chạy trực tiếp `.venv\Scripts\python.exe`.
Linux/macOS: `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
python reproduce_ensemble.py
```

Script dùng chính hàm build_final_F trong src/make_final_F.py, với các CSV gốc trong predictions/.
S1 mix dùng trong điều kiện lựa chọn; S1_iso (0.44), B10 (0.13), S4 (0.19) và v8 (0.24) dùng trong ensemble.
Hiệu chỉnh tuyến tính, Huber clipping quanh median ±0.65, penalty 0.25 cho giá trị bị cắt, cổng S1 hoặc v8 và ít nhất hai họ mô hình đồng thuận.
Giữ top 337, sau đó giữ top 318 với các priority còn lại bằng 0.
Kết quả ghi vào generated/, tự kiểm tra từng byte và SHA-256 với reference.
F337: 0314558730e28ed80170250de6388de713fe26f6ed79513c4279b7d24eb316ed
F318: 0e4ecccdd5a5a3aceaff19861ae3f1e5e191a2510f5aace43e216762052efa0c
F318 phải trùng tuyệt đối với submissions/ketthucroinhe.csv, bản người dùng tải lại từ Kaggle.

## Kết quả Kaggle

Theo kết quả nhóm ghi nhận: ketthucroinhe.csv đạt Public 0.68066, Private 0.65100 (hạng Private 5).
Điểm leaderboard do Kaggle tính; không thể tính lại tại local do không có nhãn test.
Việc tái tạo file đúng từng byte đã được kiểm chứng riêng bằng CPU.

Môi trường CPU đã kiểm thử: Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0. Script ensemble không dùng seed vì phép tính xác định.

## Code train và validation

notebooks/pipeline.ipynb là notebook gốc của Khoa (giữ nguyên).
notebooks/benchmark2_colab.ipynb là notebook benchmark 2 (đã bỏ output cell để giảm dữ liệu hiển thị; source không đổi).
Cả hai dùng Python, Colab GPU, 5-fold seed 42 và cache runs/v1/cache trên Drive.
Các mô hình thành phần gồm TF-IDF/LR, encoder và LLM pretrained/fine-tune, kNN, KMeans, luật kết hợp và stacking Logistic Regression.
Notebook chính tạo S1 mix và S1_iso; benchmark 2 tạo S4.
requirements-training.txt là danh sách thư viện do repo Khoa cung cấp, không phải môi trường đã khóa phiên bản.
results/final_validation_20261106_073045.json lưu phiên bản phần mềm và GPU của thực nghiệm ngày 06/11 (RTX PRO 6000 Blackwell Server Edition).
Tập results/ lưu bảng validation và thống kê của thí nghiệm ngày 06/11 và 12/11. Không trình bày đây là kết quả validation của F318.
Với benchmark 2, HM lockbox Public 0.64027, Private 0.66258; với bench10, 0.62714 và 0.67055. Đây là các tập lấy từ train theo quy trình của nhóm, không phải điểm Kaggle.

Cách chạy notebook gốc sau khi xác nhận nguồn dữ liệu:
- Tải dữ liệu cuộc thi theo quyền được cấp, đặt trên Drive (mặc định /content/drive/MyDrive/test_data).
- Đọc cấu hình DATA_DIR tại cell đầu, sử dụng GPU runtime, chạy tuần tự từ trên xuống.
- Notebook sử dụng cache runs/v1/cache nếu có, ghi dự đoán vào runs/final hoặc runs/bench2.
- Không có số đo thời gian retrain đầy đủ đã xác minh; mô hình nặng cần GPU VRAM cao (pipeline chính ghi RTX PRO 6000 96 GB), cấu hình Colab nhỏ hơn có thể bỏ qua mô hình nặng.

**Giới hạn quan trọng:** notebook gốc đọc result/public_test.csv và result/private_test.csv; source gốc hai tệp chưa được xác nhận có do BTC cung cấp hay không. Không chạy lại theo phân hoạch chưa rõ nguồn gốc; cần đối chiếu với dữ liệu chính thức và luật cuộc thi. Các notebook dùng metadata test không nhãn và dữ liệu ngoài OpenAlex/Semantic Scholar. Code train của B10 và v8 hiện chưa thu hồi được; không khẳng định tái tạo toàn bộ train từ đầu. Các file dự đoán gốc B10/v8 đã có và bước ensemble đã được tái tạo chính xác.
Công thức trộn và K=318 có tham khảo điểm Public trong lịch sử phát triển; AI hỗ trợ phân tích/viết code. Không xem điểm Public là bằng chứng validation local độc lập.

## Bảo mật và nộp bài

Repo dự kiến đặt Private, mời giảng viên theo yêu cầu đề. Không đưa 15 GB cache, token API hoặc dữ liệu cuộc thi không được phép phân phối lên GitHub.
Archive này chưa tạo remote repository hay chuyển quyền truy cập.
Sau khi tạo repo riêng tư, điền URL GitHub, commit hash, team name, submission identifier vào báo cáo. Xác nhận nguồn dữ liệu và bổ sung code còn thiếu nếu có.
