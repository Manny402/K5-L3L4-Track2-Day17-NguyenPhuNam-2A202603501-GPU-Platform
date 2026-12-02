# Phân tích Thực nghiệm Song song & Autoscaler · Section 2

## 1. Dự đoán so với Số đo (`n_workers = 8`)

Dự đoán được ghi và commit trước khi đo trong [predictions.yaml](predictions.yaml) (commit `b70e9a4`). Kết quả đo thực tế trên Windows 11 (16 logical CPU, `spawn` start method) lưu tại [matrix.json](../../results/s2/matrix.json):

| Workload | Bản chất | Mode | Thời gian (s) | Dự đoán | Đo thực tế | Chênh lệch & Giải thích |
|---|---|---|---:|---:|---:|---|
| **W1 (`route_cost`)** | Python thuần (giữ GIL) | `sequential` | 4.10 | 1.00× | **1.00×** | Mốc tuần tự |
| W1 | | `threads` | 7.05 | 1.00× | **0.58×** | **Đoán 1.0×, thực tế chậm hơn (`0.58×`):** CPython GIL không cho 2 thread chạy bytecode song song; 8 thread tranh chấp GIL và đổi ngữ cảnh (context switch) liên tục làm chậm gần gấp đôi tuần tự. |
| W1 | | `processes` | 0.96 | 5.00× | **4.29×** | **Gần dự đoán (chậm hơn nhẹ):** Mỗi `ProcessPoolExecutor` với `spawn` trên Windows phải khởi động 8 tiến trình Python mới (~0.4–0.5s overhead cố định) cho chỉ 16 task, kéo speed-up từ ~7× thuần túy xuống `4.29×`. |
| W1 | | `async` | 7.15 | 1.00× | **0.57×** | **Đoán 1.0×, thực tế `0.57×`:** Tác vụ CPU đồng bộ chạy thẳng trong event loop chặn hoàn toàn vòng lặp sự kiện; thêm chi phí tạo coroutine/gather cho 16 task nên chậm hơn chạy trực tiếp. |
| **W2 (`checksum`)** | C / OpenSSL `sha256` (nhả GIL) | `sequential` | 2.63 | 1.00× | **1.00×** | Mốc tuần tự |
| W2 | | `threads` | 0.26 | 6.50× | **10.00×** | **Thực tế vượt dự đoán (`10.00×` vs `6.5×`):** OpenSSL `sha256` nhả GIL trong C nên 8 thread chạy song song thật sự trên 8 nhân mà không tốn chi phí spawn process; cộng thêm hiệu ứng CPU turbo / cache locality sau warm-up nên đạt `0.263 s` so với `2.634 s` tuần tự. |
| W2 | | `processes` | 0.61 | 5.50× | **4.35×** | **Thấp hơn dự đoán (`4.35×` vs `5.5×`):** Thời gian tính song song thật chỉ ~`0.26s`, nhưng chi phí `spawn` 8 Python interpreter trên Windows mất thêm ~`0.34s`, chiếm hơn một nửa tổng wall-time! |
| W2 | | `async` | 2.20 | 1.00× | **1.20×** | Hàm `w2_checksum` vẫn chạy tuần tự trong event loop (không nhả quyền cho coroutine khác); chênh lệch nhỏ `2.63s -> 2.20s` chủ yếu do biến thiên CPU turbo/bộ nhớ đệm giữa các lần chạy. |
| **W3 (`remote_call`)** | Socket IO (chờ 60 ms) | `sequential` | 7.22 | 1.00× | **1.00×** | 96 request × ~75ms tuần tự |
| W3 | | `threads` | 0.94 | 7.50× | **7.69×** | **Khớp rất sát:** 8 thread chồng lấp 96 lượt chờ 60ms IO, hiệu năng gần chạm trần lý thuyết `8×`. |
| W3 | | `processes` | 1.27 | 5.00× | **5.70×** | **Gần dự đoán:** 8 process chồng lấp IO tốt tương đương thread (`~0.94s`), chỉ cộng thêm ~`0.33s` chi phí khởi tạo `spawn` pool. |
| W3 | | `async` | 0.94 | 7.80× | **7.67×** | **Khớp rất sát:** `asyncio.Semaphore(8)` giữ đúng 8 kết nối bay đồng thời, hoàn thành 96 request trong 12 đợt (`12 × ~78ms ≈ 0.94s`), ngang ngửa `threads` nhưng nhẹ bộ nhớ hơn nhiều khi scale lên hàng nghìn kết nối. |

---

## 2. Đường cong Scaling W1 & Fit Định luật Amdahl

Kết quả `python run.py s2 scale --w w1 --mode processes --ns 1,2,4,8` ([scale_w1_processes.json](../../results/s2/scale_w1_processes.json)):

| Số process `n` | Thời gian `T(n)` (s) | Speed-up đo `S(n) = T(1)/T(n)` | Hiệu suất `S(n)/n` | Speed-up theo Amdahl (`s = 0.1913`) |
|---:|---:|---:|---:|---:|
| 1 | 2.8610 | 1.00× | 100% | 1.00× |
| 2 | 1.6440 | 1.74× | 87% | 1.68× |
| 4 | 1.0527 | 2.72× | 68% | 2.54× |
| 8 | 0.9336 | 3.06× | 38% | 3.42× |

### Fit hệ số tuần tự `s` theo Amdahl

Từ mô hình Amdahl:
$$S(n) = \frac{1}{s + \frac{1 - s}{n}} \iff \frac{1}{S(n)} - \frac{1}{n} = s \left(1 - \frac{1}{n}\right)$$

Dùng bình phương tối thiểu (least squares) trên các điểm `n ∈ {2, 4, 8}` thu được:
- **Phần không song song hóa được:** **`s ≈ 0.1913` (`19.1%`)**
- **Giới hạn speed-up tiệm cận khi `n → ∞`:** **`1 / s ≈ 5.23×`**

**Ý nghĩa thực tế của `s = 0.1913`:**
1. Gần `19.1%` thời gian bài đo W1 với 16 task không thể rút ngắn bằng cách thêm process, chủ yếu đến từ chi phí **tạo `ProcessPoolExecutor` kiểu `spawn`** (khởi động tiến trình Python mới, import lại module, pickle hàm & đối số) và việc chia 16 task cho 8 worker (mỗi worker chỉ nhận 2 task; khi số worker tăng lên `8`, thời gian spawn 8 process còn tăng nhẹ theo `n`, khiến `S(8) = 3.06×` thậm chí thấp hơn dự báo Amdahl `3.42×` và hiệu suất rơi xuống `38%`).

---

## 3. Chia dữ liệu (`shard.py`)

Starter ban đầu có 2 lỗi riêng biệt đã được sửa trong [lab/s2/shard.py](../../lab/s2/shard.py):
1. **Hash không nhất quán giữa các process `spawn`:** `hash(key)` tích hợp của Python bật `PYTHONHASHSEED` ngẫu nhiên cho mỗi tiến trình mới; do các worker `spawn` không dùng chung seed nên một kiện hàng có thể được cả 2 worker nhận (trùng) hoặc không worker nào nhận (mất). Khắc phục bằng `hashlib.blake2b(key.encode("utf-8"), digest_size=8)`.
2. **Lệch tải theo kho (`HCM` chiếm 9/20 = 45% dữ liệu):** `shard_key` ban đầu chỉ tách mã kho (`HCM`, `HN`, ...), khiến toàn bộ kiện hàng từ `HCM` dồn vào 1 worker. Đổi `shard_key` sang dùng toàn bộ `parcel_id` duy nhất (`"HCM-0042-0000137"`).

Kết quả kiểm chứng ([shard.json](../../results/s2/shard.json)): **6,000/6,000 kiện xử lý đúng 1 lần**, `duplicates = 0`, `missing = 0`, phân bổ `[1525, 1447, 1481, 1547]`, **`imbalance = 1.03×`** (đạt yêu cầu `<= 1.25×`).

---

## 4. So sánh Autoscaler: `policy_cpu` vs `policy_queue`

Chạy mô phỏng trên cùng trace `seed = 1595` (từ MSSV `2A202603501`), dùng **`T_cold_s = 0.2446 s`** xuất từ `results/s1.json` ([autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json), [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json), tổng hợp trong [results/s2.json](../../results/s2.json)):

| Chỉ số | Policy A: `policy_cpu` (HPA kiểu CPU) | Policy B: `policy_queue` (Queue + Cold-start aware) | So sánh |
|---|---:|---:|---|
| Số request phục vụ (`served`) | 2,379 | 2,379 | Bằng nhau |
| `p95_wait_s` (SLO `<= 2.0 s`) | **213.0 s** | **2.0 s** | Giảm **106.5×**, đạt SLO |
| Tỉ lệ vi phạm SLO (`> 2.0 s`) | **95.4%** | **0.0%** | Xóa bỏ vi phạm SLO |
| `worker_seconds` | 300.0 | 640.0 | Tăng `2.13×` tài nguyên |
| `late_task_seconds` | 252,238.0 | **0.0** | Không còn tắc nghẽn |
| **Tổng chi phí (`worker_s + 0.2 × late_s`)** | **50,747.6** | **640.0** | **Rẻ hơn 79.3×** |
| Số lần thay đổi quy mô (`scale_changes`) | 0 | 5 | Scale mượt, không dao động |

**Vì sao có sự khác biệt:**
- **Vì sao `policy_cpu` tê liệt hoàn toàn (`scale_changes = 0`):** Mỗi worker xử lý tác vụ **IO-bound** (`15 ms` CPU trong tổng `125 ms` phục vụ, tức tối đa chỉ `15%` CPU khi bận 100%). Trong khi ngưỡng mục tiêu của `policy_cpu` là `60%` CPU, nên kể cả khi hàng đợi phình tới `1,766` request chờ, CPU đo được chỉ là `0.15 < 0.60`, `policy_cpu` không bao giờ scale lên quá `1` worker và khiến `p95_wait_s` vọt lên `213 s`.
- **Cách `policy_queue` giải quyết:** Theo dõi tốc độ đến tức thời (`served_rps + dq/dt`) kết hợp tốc độ xả tồn đọng hàng đợi trong `2 × DECIDE_EVERY` (`10 s`) với mục tiêu utilization `85%`, đồng thời giữ cửa sổ ổn định scale-down tỷ lệ với `cold_s` (`max(25.0, 0.75 * cold_s)`) và tính chung `ready + starting` trong tổng replica mục tiêu để không scale thừa hay scale xuống quá sớm rồi phải trả lại chi phí cold start.
