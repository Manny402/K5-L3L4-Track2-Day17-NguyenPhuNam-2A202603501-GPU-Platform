# LogiX-VN Parcel Vision Classifier (100× Scale) · Thiết kế Hệ thống

> Mọi thông số kỹ thuật dưới đây khớp trực tiếp với [design.yaml](design.yaml), số đo thực tế từ [results/s1.json](../../results/s1.json) và [results/s2.json](../../results/s2.json).

---

## 1. Ứng dụng và Tải (100× người dùng / băng chuyền)

- **Người dùng và bài toán:** Hệ thống thị giác máy tính phân loại ảnh kiện hàng theo thời gian thực cho các trạm phân loại tự động của LogiX-VN. Khi kiện hàng chạy dưới camera ở đầu băng chuyền, hệ thống phải phân loại loại hàng/hướng tuyến để điều khiển cần gạt (PLC diverter) trước khi kiện đi qua điểm rẽ nhánh.
- **Đường đi của một request:**
  `Camera băng chuyền` → **`ingest-preprocess`** (giải mã JPEG, resize/chuẩn hóa tensor, gán shard key theo `parcel_id`) → `Queue (Redis Streams / NATS JetStream)` → **`vision-classifier`** (gom micro-batch FP16 `channels_last` chạy ResNet-18 trên GPU) → **`routing-dispatcher`** (ghi nhận trạng thái vào WMS DB và gửi lệnh TCP tới PLC điều khiển cần gạt).
- **Giả định tải và cơ sở thực tế:**
  - **Mức 1× (1 băng chuyền):** tốc độ băng tải tối đa ~`6 kiện/giây` vào giờ cao điểm, trung bình ngày ~`2 kiện/giây`.
  - **Mức 100× (100 băng chuyền tại 12 hub vùng như HCM, HN, DN...):**
    - **`λ_peak = 600 req/s`** (`100 băng chuyền × 6 kiện/s` trong khung cao điểm flash-sale 19:00–22:00).
    - **`peak_to_avg = 3.0`** → **`λ_avg = 200 req/s`** (tương đương `200 × 86,400 = 17,280,000 kiện/ngày`).
    - **`SLO p95 = 150 ms`** end-to-end: cảm biến camera đặt trước cần gạt vật lý khoảng `250 ms` di chuyển trên băng tải, do đó toàn bộ chuỗi phần mềm (ingest + queue + GPU inference + PLC IO) phải hoàn tất trong `150 ms` ở phân vị 95.
  - **Kịch bản dự phòng nếu giả định sai (tải gấp đôi lên 1,200 req/s):** `ResourceQuota` cho phép mở rộng lên tối đa `6` T4 GPU (`6 × 250 = 1,500 req/s` trần) và tăng trần `MAX_MICRO_BATCH` từ `16` lên `64` để đổi thêm `+12 ms` latency lấy gấp đôi thông lượng GPU.

---

## 2. Nút thắt nằm ở đâu, và biết bằng cách nào

| Tầng | Loại giới hạn | Bằng chứng từ Section 1 & Section 2 |
|---|---|---|
| **`ingest-preprocess`** | **CPU-bound** | Trong Section 1, khi chạy PIL `resize` + `Normalize` trên CPU, bước `baseline` nghẽn `data_wait_ms = 6.04 ms/step` (`26.3%` tổng thời gian). Khi vector hóa tensor trước và giữ trên RAM (`preload`), thông lượng tăng `2.15×` (`1,855 -> 3,982 img/s`), chứng minh giải mã/tiền xử lý ảnh là CPU-bound và không nên tăng quá nhiều worker vượt số vCPU (`workers8` trên 2 vCPU tụt gần 50% hiệu năng). |
| **`vision-classifier`** | **GPU-bound** | Trên Tesla T4 thật (`results/s1.json`), tối ưu batch + `pin_memory` + FP16 Tensor Core (`channels_last`) đẩy throughput ResNet-18 `64×64` từ `1,855.3` lên **`17,996.0 img/s`** (`9.70×`, `p95 = 7.17 ms` ở `batch=256`), với `T_cold_s = 0.245 s` cho bước nạp weights + warmup batch đầu. |
| **`routing-dispatcher`** | **IO-bound** | Trong Section 2 (`W3`, gọi socket độ trễ `60 ms`), chạy tuần tự mất `7.22 s` cho 96 request; `asyncio.Semaphore` đạt **`7.67×`** (`0.94 s`), còn policy autoscaler theo CPU tê liệt hoàn toàn vì CPU chỉ đạt `15% < 60%` khiến `p95_wait_s` vọt lên **`213.0 s`**, trong khi `policy_queue` giữ `p95_wait_s = 2.0 s`. |

Ngoài ra, bài toán `shard.py` ở Section 2 chứng minh hub `HCM` chiếm `45%` lưu lượng sẽ làm lệch tải nghiêm trọng nếu chia queue theo mã hub; hệ thống bắt buộc phải chia phân vùng theo `parcel_id` đầy đủ qua `blake2b` (`imbalance = 1.03×`).

---

## 3. Sizing cho 3 tầng

Với `λ_peak = 600 req/s`, `load_share = 1.0` ở cả 3 tầng và mục tiêu sử dụng `ρ = 0.70`:

| Tầng | `X` (req/s/replica) | Cách suy ra `X` | `ρ` | `replicas_peak = ceil(λ / (X·ρ))` | `replicas_min` | `W` (latency_s) | Little `L = λ·W` (in_flight) | `cold_start_s` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `ingest-preprocess` | 150.0 | Pod 4 vCPU chạy decode C + vectorize (dựa trên giới hạn W1/W2 ở S2) | 0.70 | **6** (`ceil(5.71)`) | 2 | 0.015 s | **9.0** | 3.0 s |
| `vision-classifier` | 250.0 | Quy đổi từ `17,996 img/s` (`64×64`, `batch=256`, S1) xuống ảnh camera sản xuất `224×224` (`12.25×` FLOPs → trần `~1,469 img/s`), giới hạn micro-batch `16` (`max_wait=10ms`) + truyền H2D/gRPC để giữ p95 `35ms` | 0.70 | **4** (`ceil(3.43)`) | 2 | 0.035 s | **21.0** | 18.0 s |
| `routing-dispatcher` | 250.0 | Async IO concurrency `64` (`W=0.065s` tương đương W3 `60ms` ở S2), giới hạn 250 req/s/pod để bảo vệ DB pool | 0.70 | **4** (`ceil(3.43)`) | 2 | 0.065 s | **39.0** | 2.0 s |

- **Kiểm tra tổng thời gian phản hồi:** `15 ms + 35 ms + 65 ms = 115 ms` (còn dư `35 ms` cho queue/network jitter trước ngưỡng SLO `150 ms`).
- **Tính toán Headroom & Cold Start (`λ · T_cold`):**
  - Trong S1 (`bench.py`), `T_cold_s = 0.245 s` là thời gian nạp trọng số vào VRAM và chạy batch warmup đầu tiên khi tiến trình Python/CUDA đã sống.
  - Ở môi trường Kubernetes thực tế, khởi tạo mới một GPU Pod (`vision-classifier`) gồm kéo/mount container + khởi tạo PyTorch CUDA context (`~12 s`) + nạp weights & warmup (`~6 s`) mất **`T_cold_pod ≈ 18.0 s`**.
  - Nếu lưu lượng nhảy bậc từ mức trung bình (`200 req/s`) lên đỉnh (`600 req/s`, mức tăng `Δλ = 400 req/s`), trong `18 s` chờ pod mới Ready sẽ có **`Δλ × T_cold = 400 × 18 = 7,200` frame** đổ vào queue (tổng cực đại `λ_peak × T_cold = 600 × 18 = 10,800` frame nếu scale từ 0).
  - Do đó cụm luôn giữ **`replicas_min = 2` GPU** (cung cấp `500 req/s` trần trước khi bão hòa, cắt mức tràn tức thời xuống còn `600 - 500 = 100 req/s` → chỉ tích lũy `1,800` frame trong `18 s` và xả sạch trong `< 5 s` ngay khi pod thứ 3 và thứ 4 Ready).

---

## 4. Kiến trúc hệ thống

```mermaid
flowchart LR
  Cam["100 Camera Lanes (12 Hubs)<br/>λ_peak = 600 req/s"] --> LB["Ingress / gRPC Gateway"]
  LB --> T1["Tier 1: ingest-preprocess<br/>Deployment (2..6 pods, CPU-bound)<br/>Scale: CPU 70%"]
  T1 -->|"Shard by blake2b(parcel_id)"| Q["Redis Streams / JetStream<br/>Queue Depth Metric"]
  Q -->|"KEDA ScaledObject (NOT CPU!)"| T2["Tier 2: vision-classifier<br/>Deployment (2..4 pods, T4 GPU)<br/>Dynamic Batch=16, FP16 channels_last"]
  T2 --> T3["Tier 3: routing-dispatcher<br/>Deployment (2..4 pods, IO-bound)<br/>asyncio.Semaphore(64)"]
  T3 --> WMS["WMS DB + Regional PLC Diverters<br/>60ms IO RTT"]
```

- **Vì sao dùng Kubernetes `Deployment` + `KEDA ScaledObject` thay vì `CPU HPA`:**
  - Kết quả S2 chứng minh `policy_cpu` nhìn thấy CPU của worker GPU/IO chỉ ở mức `15%` dù hàng đợi tắc tới `1,766` việc (`p95 = 213.0 s`). Tương tự, pod `vision-classifier` chờ micro-batch và chuyển dữ liệu PCIe hay `routing-dispatcher` chờ TCP socket đều có CPU thấp.
  - Do đó chỉ **`ingest-preprocess`** scale theo `CPU (70%)`; **`vision-classifier`** scale bằng **KEDA theo `parcel_inference_queue_depth`** (hỗ trợ đếm `ready + starting` và giữ `stabilizationWindowSeconds: 45` khi scale-down để tránh trả lại cold start `18 s` như bài học từ `policy_queue`); **`routing-dispatcher`** scale theo **in-flight concurrency**.

---

## 5. Lựa chọn GPU, Chia sẻ GPU và Quota

- **Loại và số lượng GPU:** `4× NVIDIA Tesla T4 (16 GB VRAM)` ở peak (`2× T4` ở baseline HA), mỗi pod `vision-classifier` gắn `nvidia.com/gpu: 1`.
- **Cơ chế chia sẻ (`dedicated` thay vì `time-slicing`, `MPS` hay `MIG`):**
  - Tesla T4 (kiến trúc Turing `sm_75`) **không hỗ trợ MIG** (MIG chỉ có từ Ampere A100/H100/L40S trở lên).
  - ResNet-18 FP16 là dịch vụ nhạy độ trễ (`SLO 150 ms`). `Time-slicing` chuyển ngữ cảnh GPU theo chu kỳ thời gian dễ tạo gai latency p95/p99 khi nhiều pod tranh nhau SM; `MPS` dùng chung fault domain nên một pod lỗi bộ nhớ có thể kéo sập toàn bộ các pod khác trên cùng GPU. Ở tải `600 req/s`, dùng **dedicated 1 T4 / replica** (4 GPU) vừa cách ly lỗi tuyệt đối, vừa giữ p95 ổn định.
- **Dùng chung nhiều team & Quota:**
  - Triển khai `ResourceQuota` ([03-pipeline-tiers-and-quota.yaml](manifests/03-pipeline-tiers-and-quota.yaml)) giới hạn tối đa **`6` GPU** cho namespace `logix-sorting` (4 GPU phục vụ tải peak + 2 GPU dự phòng burst/rolling update). Nếu dùng chung cụm nhiều team với các job training offline (batch ML không nhạy latency), sử dụng **Kueue `ClusterQueue`** đặt `PriorityClass` cao cho `logix-sorting` (Preemption bật) để nhường GPU ngay lập tức từ các job training khi băng chuyền vào giờ cao điểm.

---

## 6. Kubernetes Manifests

Thư mục [manifests/](manifests/) gồm 3 file YAML hợp lệ cho tầng phục vụ và các thành phần liên quan:
1. [01-vision-classifier.yaml](manifests/01-vision-classifier.yaml): `Deployment` + `Service` cho `vision-classifier` yêu cầu `nvidia.com/gpu: 1` (số nguyên), gắn `/dev/shm` `2Gi`, có `startupProbe` + `readinessProbe` trỏ tới `/readyz` (chỉ trả `200 OK` sau khi nạp xong weights FP16 lên CUDA và chạy xong batch warmup đầu tiên).
2. [02-keda-autoscaler.yaml](manifests/02-keda-autoscaler.yaml): `KEDA ScaledObject` kích hoạt scale `vision-classifier` dựa trên `parcel_inference_queue_depth` (`pollingInterval: 5s`, `scaleDown stabilizationWindowSeconds: 45s`).
3. [03-pipeline-tiers-and-quota.yaml](manifests/03-pipeline-tiers-and-quota.yaml): `Deployment` cho `ingest-preprocess` và `routing-dispatcher`, `PodDisruptionBudget` (`minAvailable: 1`) và `ResourceQuota` giới hạn `6` GPU cho namespace.

---

## 7. Khi hệ thống hỏng (Failure Modes)

| Tình huống hỏng hóc (riêng của LogiX-VN) | Phát hiện bằng metric nào | Phản ứng tự động |
|---|---|---|
| **1. Mờ ống kính / thiếu sáng băng chuyền** làm confidence ResNet-18 rơi dưới `0.65`, phân loại sai nhánh | `parcel_low_confidence_ratio > 0.05` trong 1 phút hoặc entropy đầu ra lệch `> 2σ` | Tự động đẩy kiện sang làn kiểm tra thủ công (manual spur), bật cảnh báo vệ sinh camera tại hub/làn tương ứng, fallback định tuyến theo barcode/cân nặng |
| **2. Burst 3× đầu giờ flash-sale** ập tới nhanh hơn `18 s` cold start GPU pod (`~7,200` frame ùn ứ) | `parcel_inference_queue_depth > 500` hoặc `estimated_queue_wait_ms > 60 ms` | KEDA scale lập tức lên `4–6` pod (theo dõi cả pod `starting`), tự mở rộng `MAX_MICRO_BATCH` từ `16 -> 64` để tăng gấp đôi throughput GPU và tạm tắt lưu ảnh debug |
| **3. PLC / WMS DB chậm bất thường** (RTT vọt từ `65 ms` lên `> 400 ms`), làm nghẽn pool kết nối `routing-dispatcher` | `routing_plc_p95_latency_ms > 150 ms` hoặc `async_inflight_sockets > 80%` giới hạn semaphore | Ngắt mạch (circuit breaker) phần ghi log audit đồng bộ vào WMS, đẩy bản ghi vào local outbox queue và gửi ngay xung gạt tối giản tới PLC trong `< 20 ms` |
| **4. Lệch tải cục bộ tại Mega-hub HCM** (chiếm `~45%` sản lượng tối) gây trễ riêng một partition | `partition_consumer_lag_skew > 1.5×` | Dùng nhất quán hàm băm `blake2b(parcel_id)` trên mã kiện đầy đủ (đã chứng minh `imbalance = 1.03×` ở S2) thay vì phân vùng theo mã kho |

---

## 8. Chi phí và Phương án rẻ hơn

### Chi phí phương án hiện tại (AWS `g4dn.xlarge` On-Demand · T4 = `$0.526/GPU-giờ`)
- **Mức tối thiểu (`replicas_min = 2` chạy 24h):** `2 × 24 = 48.0 GPU-giờ/ngày` (`$25.25/ngày`).
- **Mức đỉnh giả định full-day (`replicas_peak = 4` chạy 24h):** `4 × 24 = 96.0 GPU-giờ/ngày` (`$50.50/ngày`).
- **Vận hành thực tế có autoscale (4 giờ peak dùng 4 GPU + 20 giờ bình thường dùng 2 GPU):**
  - Tổng GPU-giờ/ngày = `4 × 4 + 20 × 2 = 56.0 GPU-giờ/ngày` → **`$29.456/ngày`**.
  - Với sản lượng trung bình `200 req/s × 86,400 s = 17,280,000 kiện/ngày` (`17,280` cụm 1,000 request):
  - **Chi phí GPU / 1,000 request:** `$29.456 / 17,280 ≈` **`$0.0017` (`0.17 xu / 1,000 kiện`)**.

### Phương án rẻ hơn (~65% chi phí GPU) & Cái giá phải trả
- **Kiến trúc thay thế:** Biên dịch model sang **TensorRT FP16/INT8** (tăng thông lượng trên 1 T4 thêm ~`1.8×`, từ `250 -> 450 req/s`, giảm đỉnh từ `4` xuống còn **`2` GPU** ở peak và **`1` GPU** ở off-peak) kết hợp chạy pod scale-out trên **AWS Spot `g4dn.xlarge` (`~$0.158/GPU-giờ`, rẻ hơn 70%)** (1 On-Demand anchor + 1 Spot ở peak = `24 × $0.526 + 4 × $0.158 = $13.26/ngày` → **`$0.00077 / 1,000 request`**).
- **Cái giá phải trả & Điểm hòa vốn:**
  1. **Rủi ro thu hồi Spot (2-minute interruption):** nếu Spot bị thu hồi đúng giờ cao điểm khi chưa kịp pre-warm pod thay thế, `18 s` cold start có thể làm vi phạm SLO `150 ms` trên một phần kiện hàng.
  2. **Rủi ro độ chính xác & công sức bảo trì:** lượng tử hóa INT8 cần tập calibration đại diện cho kiện móp/ướt để giữ `agreement >= 98%`, đồng thời tăng chi phí kỹ thuật vận hành TensorRT engine theo từng phiên bản GPU/CUDA (`~16 giờ công` setup).
  3. **Điểm hòa vốn:** Nếu tiết kiệm được `~$16.2/ngày` (`~$486/tháng`), chỉ cần hệ thống chạy ổn định trên **`~1.5–2 tháng`** (tương đương sản lượng `> 3 triệu kiện/ngày`) là phần tiền GPU tiết kiệm vượt qua chi phí kỹ thuật chuyển sang TensorRT + Spot.
