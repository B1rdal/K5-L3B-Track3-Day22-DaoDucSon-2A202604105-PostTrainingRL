# Báo cáo Day 22 · Đào Đức Sơn · 2A202604105

## 1. Môi trường

Fork [B1rdal/Day22](https://github.com/B1rdal/K5-L3B-Track3-Day22-DaoDucSon-2A202604105-PostTrainingRL), nhánh `main`. Bản làm việc dựa trên commit `bee2e9c`. Đã chạy phần CPU bằng Python 3.12.16, pytest 8.4.2 và PyYAML 6.0.3. Preflight trả về `ok=true`. Môi trường huấn luyện yêu cầu TRL 1.19.0. Máy hiện tại có RTX 3050 Ti Laptop 4 GiB, thấp hơn mức 5,5 GiB dùng khi train theo số tham khảo của bài. Nguồn gồm `results/preflight.json`, `requirements-gpu.txt`, `nvidia-smi` và `GUIDE.md`.

## 2. Dữ liệu và calibration

Với seed 22, bộ sinh có 1.200 bài train pool, 160 bài dev và 200 bài held-out. Hai họ two_channels và two_sites chỉ xuất hiện trong held-out, mỗi họ 100 bài. Việc loại trùng được thực hiện trên cả ba split theo ID, hash prompt và cây biểu thức chuẩn hóa. Nguồn gồm `data/expected/public.json` và `results/data/manifest.json`.

| Tập train | pack_damage | restock | shortfall | three_batches | Tỷ lệ nhóm zero-std dự đoán |
|---|---:|---:|---:|---:|---:|
| GRPO | 65 | 60 | 59 | 56 | 42,27% |
| DAPO | 60 | 60 | 60 | 60 | 2,77% |

Mỗi dòng gồm 240 bài. Trong 1.200 bài calibration, 860 bài có từ 1 đến 7 lần đúng trên 8 mẫu. DAPO ưu tiên bài gần 4 lần đúng và lấy luân phiên giữa các họ. Với từng ID, lấy p = c/8 rồi tính p⁸ + (1−p)⁸. Tỷ lệ trong bảng là trung bình trên 240 ID của từng tập. Ước lượng này chỉ xét tính đúng và giả định các lần sinh độc lập. Reward thực tế còn phụ thuộc định dạng và độ dài. Nguồn gồm `data/base_passrate.jsonl`, `results/calibration.json` và `results/data/manifest.json`.

## 3. Trace và metric train

**CHƯA ĐO** cho cả hai profile vì chưa có log hoặc rollout từ phiên GPU của bài này. Khi có log, cần đối chiếu `frac_reward_zero_std` với dự đoán ở mục 2, đọc `completions/clipped_ratio` để đo tỷ lệ sinh bị cắt, `entropy` để theo dõi độ phân tán token và `clip_ratio/region_mean` để đo tỷ lệ token bị clip khi cập nhật. Mỗi rollout được dùng cho hai lần cập nhật. Sau lần đầu, policy đã đổi nên tỷ số xác suất ở lần thứ hai có thể lệch 1. Cấu hình tại `rlvr/profiles.py`.

## 4. So sánh và quyết định

| Checkpoint | pass@1 | pass@4 | Greedy accuracy | Tỷ lệ đúng định dạng |
|---|---|---|---|---|
| Base | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |
| GRPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |
| DAPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |

Chưa có completion dev để chọn năm ngưỡng trong `ACCEPTANCE.yaml`. Quyết định thay model đang chờ đánh giá. CI và lỗi held-out theo ID cũng **CHƯA ĐO**. Sau khi có dev, khóa protocol và commit trước khi sinh held-out. Bootstrap ghép cặp giữ nguyên họ và tỷ lệ mỗi họ, nên CI chỉ phản ánh các ID thuộc hai họ đã lấy mẫu. So sánh hai profile đo hiệu ứng tổng hợp vì dữ liệu, loss, mask, clip và reward cùng thay đổi.

## 5. Độ tin cậy của verifier

Trên 40 trường hợp âm của `data/hack_bank.jsonl`, verifier yếu chấp nhận nhầm 25/40 (62,5%) và C1 chấp nhận nhầm 0/40 (0%). Kết quả từ `rlvr.hacking.false_positive_rates`, đối chiếu bằng `tests/test_cp5_hacking.py`. Score inflation theo họ trên completion DAPO thật **CHƯA ĐO** vì chưa có mẫu held-out.

Với đáp án đúng 17, chuỗi `Đáp số: −17` biểu diễn một số âm bằng dấu trừ Unicode U+2212. Verifier yếu bỏ qua dấu và lấy 17, nên chấm đúng. Cách vá là kiểm tra toàn bộ dòng cuối theo hợp đồng C1, yêu cầu số nguyên ASCII chuẩn và kiểm tra cờ truncated. C1 loại chuỗi trên, vẫn nhận `Đáp số: -17` khi đáp án là −17 và nhận `Đáp số: 17` khi đáp án là 17. Ca tái hiện và đối chứng nằm trong `student_tests/test_reward_regression.py`.

## 6. Bonus

- S3 · Verifier JSON chỉ nhận một đối tượng có đúng khóa `net_quantity` với giá trị nguyên đúng đáp án. Test kiểm tra khóa lặp, bool, số thực, chuỗi và giá trị sai.
- S4 · Ví dụ Dr. GRPO chỉ xét bước gộp loss. Với hai completion, độ dài tối đa 4 và ba token có loss −1, 2, 2, tổng loss bằng 3. Chia theo kích thước batch nhân độ dài tối đa cho 3/8. Cùng batch đó, DAPO cho 3/3 = 1. Mã và kiểm thử ở `submission/stretch/variants.py` và `submission/stretch/test_variants.py`.
- S1 và S2 cần thêm run GPU, hiện **CHƯA ĐO**.
