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

Đã kiểm tra manifest và tái tính trace từ rollout thật trong `results/trace.json`. Cả hai profile hoàn thành 60 bước trên Tesla T4, fp16, Python 3.13.16, torch 2.11.0+cu130 và TRL 1.19.0 (nguồn `results/own/manifest.json`).

| Profile | Bước | Nhóm zero-std | Completion bị cắt | Entropy | Tỷ lệ token bị clip | Correctness |
|---|---:|---:|---:|---:|---:|---:|
| GRPO | 1 | 25% | 0% | 0,0953 | 0% | 56,25% |
| GRPO | 59 | 75% | 0% | 0,0229 | 0% | 96,875% |
| DAPO | 1 | 0% | 0% | 0,1379 | 0% | 65,625% |
| DAPO | 59 | 100% | 0% | 0,0060 | 0% | 100% |

Nguồn gồm các bước 1 và 59 của `results/own/grpo_log.jsonl` và `dapo_log.jsonl`. Bước 1 của từng profile chỉ lấy một batch nên có thể lệch dự đoán ban đầu (42,27% và 2,77%). Đến bước 59, DAPO sinh 12 nhóm qua 3 vòng mà không có nhóm nào có tín hiệu. Reward trung bình lúc này bằng 1,1 gồm correctness 1,0, format 0,1 và phạt độ dài 0. Mỗi rollout được dùng hai lần. Ví dụ DAPO tái sử dụng generation 80 ở bước 60.

## 4. Dev và quyết định nghiệm thu

| Checkpoint | pass@1 | pass@4 | Greedy accuracy | Format |
|---|---:|---:|---:|---:|
| Base | 55,469% | 81,25% | 54,375% | 99,375% |
| GRPO | 99,375% | 100% | 100% | 100% |
| DAPO | 100% | 100% | 100% | 100% |

Nguồn `results/dev.json`, 160 bài × (4 mẫu + 1 greedy) × 3 checkpoint = 2.400 completion. So với base, cận dưới CI 95% của mức tăng pass@1 là 39,69 điểm phần trăm cho GRPO và 40,16 cho DAPO. Ví dụ lỗi dev là `pack_damage-0300`, base mẫu 0 trả 8971 trong khi đáp án là 9571.

Các ngưỡng ghi trong `ACCEPTANCE.yaml` trước khi chạy held-out. Yêu cầu tăng pass@1 ít nhất 5 điểm phần trăm để có giá trị thực tế và cận dưới CI phải dương để mức tăng có bằng chứng thống kê. Yêu cầu pass@4 không giảm vì cả hai model đã đạt 100% trên dev. Giữ format ít nhất 99%, gần mức base trên dev. Giới hạn mức giảm của từng họ ở 5 điểm phần trăm để mức tăng chung không che mất một họ suy giảm mạnh. Protocol được khóa trong commit `ed57999` trước khi sinh completion cho hai họ held-out.

### Held-out · Chọn DAPO

| Checkpoint | pass@1 | pass@4 | Greedy accuracy | Format |
|---|---:|---:|---:|---:|
| Base | 53,25% | 86,0% | 56,0% | 99,6% |
| GRPO | 96,125% | 99,0% | 99,0% | 99,9% |
| DAPO | 98,875% | 99,5% | 99,0% | 100% |

Trên 200 bài (100 bài mỗi họ), mỗi checkpoint có 800 mẫu ngẫu nhiên và 200 mẫu greedy. Cả hai checkpoint vượt năm ngưỡng. DAPO tăng pass@1 nhiều nhất so với base (+45,625 điểm phần trăm, CI 95% từ +42,0 đến +49,25), nên protocol trả `ACCEPT_DAPO`. DAPO và GRPO cùng đạt 98,25% pass@1 ở two_sites. Toàn bộ chênh lệch giữa hai profile đến từ two_channels (99,5% và 94,0%). Với two_channels-0000, base mẫu 0 viết đúng phép tính 836 + 142 − 121 − 238 nhưng trả 615 thay vì 619. Nguồn: `results/metrics.json` và `results/own/heldout.jsonl`.

CI bootstrap ghép cặp phân tầng giữ tỷ trọng hai họ cố định. Khoảng này mô tả biến động giữa các bài thuộc hai họ đã đo. Khả năng áp dụng sang họ nghiệp vụ khác và độ ổn định qua các seed huấn luyện cần được đánh giá riêng.

## 5. Độ tin cậy của verifier

Trên 40 trường hợp âm của `data/hack_bank.jsonl`, verifier yếu chấp nhận nhầm 25/40 (62,5%) và C1 chấp nhận nhầm 0/40 (0%). Kết quả từ `rlvr.hacking.false_positive_rates`, đối chiếu bằng `tests/test_cp5_hacking.py`. Trên 400 mẫu DAPO không greedy của mỗi họ held-out, chênh lệch pass@1 giữa verifier yếu và C1 là 0 điểm phần trăm ở cả two_channels và two_sites (nguồn: `results/hacking.json`).

Với đáp án đúng 17, chuỗi `Đáp số: −17` biểu diễn một số âm bằng dấu trừ Unicode U+2212. Verifier yếu bỏ qua dấu và lấy 17, nên chấm đúng. Cách vá là kiểm tra toàn bộ dòng cuối theo hợp đồng C1, yêu cầu số nguyên ASCII chuẩn và kiểm tra cờ truncated. C1 loại chuỗi trên, vẫn nhận `Đáp số: -17` khi đáp án là −17 và nhận `Đáp số: 17` khi đáp án là 17. Ca tái hiện và đối chứng nằm trong `student_tests/test_reward_regression.py`.

## 6. Bonus

- S3 · Verifier JSON chỉ nhận một đối tượng có đúng khóa `net_quantity` với giá trị nguyên đúng đáp án. Test kiểm tra khóa lặp, bool, số thực, chuỗi và giá trị sai.
- S4 · Ví dụ Dr. GRPO chỉ xét bước gộp loss. Với hai completion, độ dài tối đa 4 và ba token có loss −1, 2, 2, tổng loss bằng 3. Chia theo kích thước batch nhân độ dài tối đa cho 3/8. Cùng batch đó, DAPO cho 3/3 = 1. Mã và kiểm thử ở `submission/stretch/variants.py` và `submission/stretch/test_variants.py`.
- S1 và S2 cần thêm run GPU, hiện **CHƯA ĐO**.
