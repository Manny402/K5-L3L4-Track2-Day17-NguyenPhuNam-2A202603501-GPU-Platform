# Phân tích tối ưu Pipeline GPU · Section 1

## 1. Đo và Profile Baseline trước khi sửa

Chạy trên NVIDIA Tesla T4 (`results/env.json`, `2 vCPU`):

- `python run.py s1 bench --tag baseline` ([bench_baseline.json](../../results/s1/bench_baseline.json)):
  - **Train:** `759.7 img/s` (`13.16 s/epoch`, `625 steps`, `loss_tail_mean = 1.8956`)
  - **Infer:** `1855.3 img/s` (`p50 = 3.42 ms`, `p95 = 3.83 ms`, `cold_start_s = 0.308 s`, `agreement = 1.0000`)
- `python run.py s1 profile --tag baseline` ([profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json)):
  - `data_wait_ms = 6.04 ms/step` (**26.3%** thời gian mỗi step)
  - `compute_ms = 16.91 ms/step` (**73.7%** thời gian mỗi step)

**Chẩn đoán nút thắt trước khi sửa:**
1. **Nút thắt Data (CPU):** `ParcelImages.__getitem__` gọi `Image.fromarray(...).resize((64, 64), BILINEAR)` và `ToTensor` + `Normalize` riêng lẻ từng ảnh trên CPU ở mỗi epoch với `num_workers = 0` (`6.04 ms/step` chỉ để chờ 16 ảnh).
2. **Nút thắt Transfer & CPU-GPU Sync:** `BATCH_SIZE = 16` và `INFER_BATCH = 16` quá nhỏ so với 15.3 GB VRAM và 40 SM của T4, tạo ra `625` lần launch kernel/epoch cùng `625` lần gọi `loss.item()` buộc CPU dừng chờ GPU đồng bộ ở mỗi bước. Không dùng `pin_memory` và `non_blocking=True`.
3. **Nút thắt Compute:** Toàn bộ train và inference chạy `FP32` layout `NCHW` mặc định, chưa tận dụng Turing Tensor Cores (`FP16`) và `channels_last` (`NHWC`) của Tesla T4.

---

## 2. Nhật ký từng bước tối ưu (mỗi tag đổi một yếu tố)

| Tag | Thay đổi chính | Train (img/s) | Speedup Train | Tail Loss | Infer (img/s) | Speedup Infer | p50 (ms) | p95 (ms) | Cold (s) | Agreement |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | Code gốc (`bs=16`, PIL per-item, FP32) | 759.7 | 1.00× | 1.8956 | 1855.3 | 1.00× | 3.42 | 3.83 | 0.308 | 1.0000 |
| `preload` | Preload + vectorize resize/normalize trên RAM | 1099.7 | 1.45× | 1.8541 | 3982.3 | 2.15× | 3.28 | 3.54 | 0.173 | 0.9975 |
| `workers8` | Thêm `NUM_WORKERS=8` (không giúp ích) | 925.3 | 1.22× | 1.8522 | 2028.0 | 1.09× | 3.92 | 6.09 | 0.361 | 0.9960 |
| `batch_pin` | Quay về `NUM_WORKERS=0`, `bs=64/256`, `pin_memory`, bỏ `.item()` sync | 2324.0 | 3.06× | 1.8632 | 7991.8 | 4.31× | 25.10 | 26.49 | 0.208 | 0.9975 |
| `amp_cl` | Bật `FP16` (`autocast` + `GradScaler` / `half`) + `channels_last` | 3683.4 | 4.85× | 1.8329 | 17996.0 | 9.70× | 6.45 | 7.17 | 0.245 | 0.9960 |

### Tag 1: `preload` ([bench_preload.json](../../results/s1/bench_preload.json))
- **Nút thắt thấy:** Profile baseline cho thấy `6.04 ms/step` (`26.3%`) mất cho việc chuyển đổi `PIL.Image` và `resize` từng ảnh một trên CPU ở mỗi batch.
- **Đổi gì:** Tiền xử lý vector hóa một lần bằng PyTorch (`F.interpolate(..., mode="bilinear")` + chuẩn hóa) và giữ sẵn tensor trong bộ nhớ (`_CACHE`), dùng `BatchSampler` cắt nguyên batch mà không gọi `__getitem__` 16 lần/batch.
- **Số trước / sau:** Train `759.7 -> 1099.7 img/s` (`1.45×`), Infer `1855.3 -> 3982.3 img/s` (`2.15×`), `p95` giảm nhẹ `3.83 -> 3.54 ms`, `agreement = 0.9975` (`>= 0.98`).
- **Vì sao:** Loại bỏ hoàn toàn chi phí giải nén/PIL Python trên đường găng (critical path) của mỗi bước train và inference.

### Tag 2: `workers8` — Thay đổi **không giúp ích** ([bench_workers8.json](../../results/s1/bench_workers8.json))
- **Nút thắt thấy:** Sau `preload`, giả định thử dùng nhiều worker `DataLoader` để song song hóa việc cấp batch.
- **Đổi gì:** Đổi `NUM_WORKERS = 0` thành `NUM_WORKERS = 8` với `DataLoader(TensorDataset, batch_size=16/16, num_workers=8)`.
- **Số trước / sau:** Train **giảm** từ `1099.7 -> 925.3 img/s` (`-15.9%`), Infer **giảm gần một nửa** từ `3982.3 -> 2028.0 img/s` (`-49.1%`), `p95` tệ hơn từ `3.54 -> 6.09 ms`, `cold_start_s` tăng gấp đôi `0.173 -> 0.361 s`.
- **Vì sao:** Máy Colab chỉ có **2 vCPU** (`cpu_count: 2` trong `env.json`) và dữ liệu tensor đã nằm sẵn trong RAM. Việc tạo 8 process worker và tuần tự hóa / truyền batch `16×3×64×64` qua shared memory / IPC pipe liên tục gây tốn chi phí context-switch và đồng bộ hóa tiến trình nặng hơn nhiều so với việc process chính tự slice tensor trực tiếp (`NUM_WORKERS = 0`). Đây là bằng chứng rõ ràng cho thấy không nên tăng `num_workers` mù quáng vượt quá số CPU core hoặc khi data đã nằm sẵn trong RAM.

### Tag 3: `batch_pin` ([bench_batch_pin.json](../../results/s1/bench_batch_pin.json))
- **Nút thắt thấy:** GPU T4 bị thiếu việc ở `batch=16` (15.3 GB VRAM nhàn rỗi, launch overhead cao trên `625` step) và `loss.item()` đồng bộ CPU–GPU mỗi step.
- **Đổi gì:** Trả `NUM_WORKERS = 0`, tăng `BATCH_SIZE = 64` (với `lr = 0.08` giữ `loss_tail_mean = 1.8632 <= 1.8956`), tăng `INFER_BATCH = 256`, bật `pin_memory=True` + `non_blocking=True`, dùng `opt.zero_grad(set_to_none=True)` và giữ `loss.detach()` trên GPU tới cuối epoch mới `.cpu().tolist()`.
- **Số trước / sau (so với `preload`):** Train `1099.7 -> 2324.0 img/s` (`2.11×` so với `preload`, `3.06×` so với baseline), Infer `3982.3 -> 7991.8 img/s` (`2.01×` so với `preload`, `4.31×` so với baseline). Tuy nhiên `p95` mỗi batch tăng mạnh `3.54 -> 26.49 ms`.
- **Vì sao:** Batch lớn giúp lấp đầy nhân CUDA (SM occupancy) và giảm số lần gọi kernel/step xuống 4 lần (train) và 16 lần (infer), còn `pin_memory` + bỏ `.item()` loại bỏ sync thừa giữa CPU và GPU. `p95` batch tăng vì mỗi lần gọi xử lý 256 ảnh thay vì 16 ảnh.

### Tag 4: `amp_cl` — Bản xuất chính thức ([bench_amp_cl.json](../../results/s1/bench_amp_cl.json), [s1.json](../../results/s1.json))
- **Nút thắt thấy:** Sau khi giải phóng data và batch size, các phép tích chập `FP32` trên layout `NCHW` bị giới hạn bởi băng thông bộ nhớ và tốc độ FP32 ALU trên T4.
- **Đổi gì:** Dùng `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler` khi train; chuyển model và input sang `dtype=torch.float16` và `memory_format=torch.channels_last` khi train và inference.
- **Số trước / sau (so với `batch_pin`):** Train `2324.0 -> 3683.4 img/s` (`4.85×` baseline, `loss_tail_mean = 1.8329`), Infer `7991.8 -> 17996.0 img/s` (`9.70×` baseline, vượt xa ngưỡng thực hành `3.0×` của T4), `p50` giảm từ `25.10 -> 6.45 ms`, `p95` giảm từ `26.49 -> 7.17 ms`, `agreement = 0.9960` (`>= 0.98`), `cold_start_s = 0.245 s`.
- **Vì sao:** Tesla T4 có nhân **Turing Tensor Core** chuyên dụng cho `FP16`, đạt thông lượng tính toán lý thuyết cao hơn nhiều lần `FP32`, đồng thời dung lượng dữ liệu giảm một nửa và định dạng `channels_last` (`NHWC`) khớp tối ưu với cách Tensor Core đọc tensor trong bộ nhớ GPU.

---

## 3. Tự kiểm tra khái niệm

1. **Nếu chỉ được sửa một thay đổi đơn lẻ để mở khóa phần lớn tốc độ từ baseline:**
   - Dữ liệu profile chỉ ra hai tầng nghẽn: `26.3%` là chờ CPU PIL (`data_wait_ms`) và `73.7%` là compute/sync batch nhỏ (`16`). Tuy nhiên nếu chỉ giữ nguyên toàn bộ mọi thứ và chỉ chọn một bước cải thiện mạnh nhất trong chuỗi đo, việc xử lý nút thắt batch nhỏ + sync (`batch_pin`) nâng train lên `3.06×` và infer lên `4.31×`; khi kết hợp với Tensor Core `FP16 + channels_last` ở `amp_cl`, hiệu năng mới bứt phá lên `4.85×` train và `9.70×` infer.
2. **Đánh đổi Throughput vs p95 Latency và chọn batch cho SLO `200 ms`:**
   - Khi chỉ tăng batch (`preload` `bs=16` -> `batch_pin` `bs=256`), throughput tăng `2.01×` nhưng `p95` latency một batch tăng `7.48×` (`3.54 ms -> 26.49 ms`) vì GPU xử lý nhiều ảnh hơn trong một lần gọi.
   - Với `amp_cl` ở `batch=256`, `p95` rút còn `7.17 ms` (`X = 17,996 img/s`). Ở dịch vụ có SLO `200 ms`, có thể gom dynamic micro-batch `32–128` (hoặc tối đa `256` nếu lưu lượng đủ cao để không phải chờ đầy batch quá `10–15 ms`), giữ tổng thời gian chờ queue + network + inference dưới ngưỡng `200 ms`.
3. **Cold start của `results/s1.json`:**
   - Giá trị đo được là **`T_cold_s = 0.2446 s`** (`~0.245 s`), gồm: khởi tạo kiến trúc ResNet-18 (`build_model`), nạp trọng số (`load_state_dict`), chuyển model sang CUDA + ép kiểu `FP16` + chuyển layout `channels_last` (`prepare_for_inference`), chạy batch đầu tiên (warmup cuDNN chọn thuật toán convolution tối ưu), và `torch.cuda.synchronize()`.
