# CO3029 Assignment Rules (trích phần chính, do người dùng cung cấp)

## Bài toán
Gán một priority số hữu hạn cho mỗi 1 trong 596 ID test, cột `id,priority`. Priority cao = đọc
trước. Đội tối đa 5 người. Báo cáo ghi tên đội Kaggle, tên, MSSV, đóng góp từng người.

## Phương pháp bắt buộc
Dùng ít nhất một: Classification, Regression, Clustering, Itemset-based recommendation (frequent
itemsets / association rules) làm nền tảng thực chất. Phải giải thích nó đóng góp thế nào vào
priority cuối.

## Điểm
A = 0.60·L + 0.40·R. L theo hạng Private trong các đội hợp lệ: top 10% → 10; 10–20% → 9.5;
20–30% → 9.0; 30–40% → 8.75; 40–50% → 8.5; 50–60% → 8.25; 60–70% → 8; 70–80% → 7.75;
80–90% → 7.5; 90–100% → 7.0; Public dưới baseline → 6.5. Cutoff = ceil(p·N).

## Nộp và tái lập (mục 5)
- Submission Kaggle hợp lệ và các file Final.
- GitHub chứa code tạo submission (private được nếu cấp quyền tuvn@hcmut.edu.vn).
- Báo cáo có link GitHub, hash commit cuối, tên đội, submission identifier. Giữ nguyên CSV đã nộp.
- README phải có: file đầu vào và dữ liệu thêm (nguồn, chuẩn bị); môi trường, phiên bản thư viện,
  seed; notebook hoặc lệnh chính xác để train và tạo `id,priority`; quy trình validation local,
  kết quả kỳ vọng, cách tái tạo submission; phần cứng, thời gian, giới hạn.
- Kết quả không tái lập được thì không nhận đủ điểm phần triển khai và đánh giá.

## Rubric báo cáo (R /10)
Trình bày 1.0; Bài toán và hiểu miền 1.5; Phân tích dữ liệu 1.5; Insight 1.5;
Thiết kế và triển khai 2.0; Đánh giá, phân tích lỗi, công bằng 2.0; Kết luận 0.5.

## Liêm chính (mục 7)
- Train được dùng cho cả train và đánh giá, tự chọn cách chia.
- Phải khai báo việc dùng metadata test không nhãn; validation nhất quán.
- So sánh phương pháp trên cùng partition và metric.
- Báo cáo điểm thành phần và ca thất bại, không chỉ điểm đẹp nhất.
- Không coi việc tinh chỉnh lặp lại trên Public leaderboard là bằng chứng tổng quát hoá.
- Dữ liệu ngoài, model pretrained, code bên thứ ba được dùng nếu trích dẫn và giải thích.
- Không trao đổi code, file nộp, lời giải với đội khác.
- KHÔNG được: lấy nhãn test ẩn, tự dựng đáp án test, khôi phục membership Public/Private,
  khai thác feedback để suy nhãn từng bài.

## Kaggle Foundational Rules (điểm liên quan)
- Không dùng nhãn tay hay dự đoán của người trên dữ liệu test.
- Không chia sẻ code/dữ liệu riêng ra ngoài đội.
- Code mã nguồn mở dùng phải có giấy phép OSI cho phép thương mại.
