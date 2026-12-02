# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- **Họ và tên:** Nguyễn Phú Nam
- **MSSV:** `2A202603501`
- **Lớp:** K5 · dùng chung L3/L4 · Track 2
- **Email:** `phunam402@gmail.com`
- **Link repo bài nộp:** https://github.com/Manny402/K5-L3L4-Track2-Day17-NguyenPhuNam-2A202603501-GPU-Platform
- **Ngày học Day17 theo lịch lớp:** `2026-12-02`
- **Môi trường S1 (GPU):** Google Colab · NVIDIA Tesla T4 (`15,360 MiB` VRAM, `sm_75`), Driver `580.82.07`, CUDA `13.0`, cuDNN `92800`, PyTorch `2.14.1+cu130`, Python `3.13.16`, `Linux 6.6.159+`, `2 vCPU` ([env.json](../../results/env.json)).
- **Môi trường S2 (Laptop):** Windows 11 (`AMD64`), `16` logical CPUs, Python `3.13.9` ([local.json](../../results/local.json)).
- **Nguồn S1:** Toàn bộ số đo S1 được đo trực tiếp trên GPU thật **Tesla T4**, không dùng fixture dự phòng.

---

## 2. Tóm tắt cách làm

Bài thực hành được triển khai tuần tự theo đúng 5 checkpoint từ đơn GPU đến cụm worker và kiến trúc scale 100×:
1. **CP1 (Chuẩn bị):** Khai báo `submission/student.txt` (`2A202603501`) dùng thống nhất để sinh seed ở mọi môi trường (`37e6ee4`), kiểm tra `spawn` pool và local IO server đạt chuẩn trên laptop.
2. **CP2 (S1 · Một GPU):** Profile `baseline` trước khi sửa (`data_wait_ms = 6.04 ms`, `compute_ms = 16.91 ms`), sau đó sửa lần lượt từng yếu tố theo từng commit riêng: `preload` (`ea5006a`) → thử nghiệm `workers8` để kiểm chứng tác động tiêu cực trên máy 2 vCPU (`2a741f1`) → `batch_pin` (`a9d2ac2`) → `amp_cl` (`1d9bd20`), đẩy tốc độ suy luận từ `1,855.3` lên `17,996.0 img/s` (`9.70×`) và train từ `759.7` lên `3,683.4 img/s` (`4.85×`) trong khi giữ nguyên độ khớp dự đoán (`0.9960 >= 0.98`) và loss tốt hơn baseline (`1.8329` vs `1.8956`).
3. **CP3–CP4 (S2 · Cụm trên laptop):** Ghi và commit dự đoán cho `n_workers = 8` trước khi đo (`b70e9a4`); sửa lỗi guard `spawn` trong `demo_spawn.py`, pickle & semaphore trong `executors.py` để hoàn thành `12/12` ô matrix (`0c6e537`); đo đường cong Amdahl trên `w1/processes` (`s ≈ 0.1913`) và sửa cả 2 lỗi chia dữ liệu trong `shard.py` (`imbalance = 1.03×`, `dccada4`); cài đặt `policy_queue` giảm `p95_wait_s` từ `213.0 s` xuống `2.0 s` (`66987d5`).
4. **CP5 (S3 · Thiết kế 100×):** Thiết kế hệ thống **LogiX-VN Parcel Vision Classifier** phục vụ `600 req/s` peak (`100` băng chuyền tại `12` hub, `SLO p95 = 150 ms`) với 3 tầng tách biệt (`ingest-preprocess`, `vision-classifier`, `routing-dispatcher`), dẫn trực tiếp số đo từ S1 và S2, kèm 3 Kubernetes manifest hợp lệ (`e5c857c`).

Không có checkpoint bắt buộc nào bị bỏ sót.

---

## 3. Kết quả và bằng chứng

### S1 — GPU (CP1–CP2)
- Phân tích tầng phần mềm & phần cứng: [STACK.md](../../submission/s1/STACK.md)
- Nhật ký đo & giải thích từng bước tối ưu: [OPTIMISE.md](../../submission/s1/OPTIMISE.md)
- Môi trường & profile baseline: [env.json](../../results/env.json), [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json)
- Raw benchmark theo từng tag và commit:
  - `baseline` (`1ae5d4a`): [bench_baseline.json](../../results/s1/bench_baseline.json) — Train `759.7 img/s`, Infer `1,855.3 img/s`, `p95 = 3.83 ms`
  - `preload` (`ea5006a`): [bench_preload.json](../../results/s1/bench_preload.json) — Train `1,099.7 img/s`, Infer `3,982.3 img/s`, `p95 = 3.54 ms`
  - `workers8` (`2a741f1`, **thay đổi không giúp ích**): [bench_workers8.json](../../results/s1/bench_workers8.json) — Train tụt xuống `925.3 img/s`, Infer tụt gần một nửa xuống `2,028.0 img/s`, `p95` tăng lên `6.09 ms` do chi phí IPC của 8 worker vượt quá 2 vCPU cho dữ liệu đã nằm sẵn trong RAM
  - `batch_pin` (`a9d2ac2`): [bench_batch_pin.json](../../results/s1/bench_batch_pin.json) — Train `2,324.0 img/s` (`3.06×`), Infer `7,991.8 img/s` (`4.31×`), `p95 = 26.49 ms`
  - `amp_cl` (`1d9bd20`, **tag được export**): [bench_amp_cl.json](../../results/s1/bench_amp_cl.json) và [s1.json](../../results/s1.json) — Train `3,683.4 img/s` (`4.85×`, `loss_tail_mean = 1.8329`), Infer `17,996.0 img/s` (`9.70×`), `p95 = 7.17 ms`, `T_cold_s = 0.245 s`, `agreement = 0.9960`

### S2 — Cụm worker (CP3–CP4)
- Dự đoán ban đầu (commit `b70e9a4`, lưu trước matrix): [predictions.yaml](../../submission/s2/predictions.yaml)
- Phân tích đối chiếu, Amdahl & policy: [FINDINGS.md](../../submission/s2/FINDINGS.md)
- Bằng chứng thực nghiệm:
  - Spawn & Executors (`0c6e537`): [demo_spawn.py](../../lab/s2/demo_spawn.py), [executors.py](../../lab/s2/executors.py), [matrix.json](../../results/s2/matrix.json) (`12/12` ô chạy thành công)
  - Scaling & Sharding (`dccada4`): [scale_w1_processes.json](../../results/s2/scale_w1_processes.json) (`s ≈ 0.1913`), [shard.py](../../lab/s2/shard.py), [shard.json](../../results/s2/shard.json) (`6,000/6,000` đúng 1 lần, `imbalance = 1.03×`)
  - Autoscaling (`66987d5`): [policy.py](../../lab/s2/policy.py), [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json) (`p95 = 213.0 s`, `cost = 50,747.6`), [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json) (`p95 = 2.0 s`, `cost = 640.0`), tổng hợp trong [s2.json](../../results/s2.json)

### S3 — Thiết kế scale 100× (CP5)
- Ứng dụng chọn: **LogiX-VN Parcel Vision Classifier (100×)**
- Đặc tả số liệu nhất quán: [design.yaml](../../submission/s3/design.yaml)
- Tài liệu trả lời đủ 8 câu hỏi: [DESIGN.md](../../submission/s3/DESIGN.md)
- 3 Kubernetes manifests (`e5c857c`):
  - [01-vision-classifier.yaml](../../submission/s3/manifests/01-vision-classifier.yaml) (`Deployment` + `Service`, `nvidia.com/gpu: 1`, `/readyz` chỉ pass sau khi nạp model & warmup)
  - [02-keda-autoscaler.yaml](../../submission/s3/manifests/02-keda-autoscaler.yaml) (`KEDA ScaledObject` theo độ sâu queue, `stabilizationWindowSeconds: 45`)
  - [03-pipeline-tiers-and-quota.yaml](../../submission/s3/manifests/03-pipeline-tiers-and-quota.yaml) (`ingest-preprocess`, `routing-dispatcher`, `PodDisruptionBudget`, `ResourceQuota` `6` GPU)

---

## 4. Quyết định kỹ thuật & Bảo vệ con số vấn đáp

1. **Giữ `NUM_WORKERS = 0` cùng `BatchSampler` sau khi preload vào RAM (`ea5006a`, `a9d2ac2`):**
   - Thực nghiệm `workers8` (`2a741f1`) cho thấy khi ảnh đã ở dạng tensor liên tục trên RAM và máy host chỉ có `2 vCPU`, việc mở 8 worker gây nghẽn IPC/context-switch làm inference tụt từ `3,982` xuống `2,028 img/s`. Vì vậy tách hẳn việc tiền xử lý khỏi vòng lặp train/infer và giữ `NUM_WORKERS = 0` với `pin_memory=True` cho đường DMA `non_blocking`.
2. **Dùng `blake2b(parcel_id)` trong `shard.py` (`dccada4`):**
   - Thay `hash(key)` tích hợp (ngẫu nhiên hóa theo từng process `spawn`) và thay khóa chỉ lấy mã kho (`HCM` chiếm `45%`) bằng toàn bộ `parcel_id`, đưa `duplicates = 0`, `missing = 0`, `imbalance = 1.03×`.
3. **Con số sẵn sàng bảo vệ trong vấn đáp 2 phút — `replicas_peak = 4` (tầng `vision-classifier` trong `design.yaml`):**
   - **Nguồn & đơn vị:** Tính theo công thức `ceil(λ_peak · load_share / (X · ρ))`, đơn vị **GPU pod (mỗi pod `1 × NVIDIA Tesla T4`)**.
   - **Tham số:** `λ_peak = 600 req/s` (`100` băng chuyền × `6 kiện/s`), `load_share = 1.0`, `ρ = 0.70`, `X = 250 req/s` trên mỗi T4 (suy ra thận trọng từ `X_gpu_img_s = 17,996 img/s` đo được ở S1 trên ảnh `64×64` `batch=256`: khi nâng độ phân giải sản xuất lên `224×224` tức `12.25×` số pixel → trần `~1,469 img/s`, đồng thời giới hạn `MAX_MICRO_BATCH = 16` với `max_wait = 10 ms` + chi phí truyền mạng/PCIe để đảm bảo tổng độ trễ p95 giữ ở `35 ms` trong ngân sách SLO `150 ms`). Kết quả `ceil(600 / (250 × 0.70)) = ceil(3.43) = 4` GPU.
   - **Khi đầu vào thay đổi:** Nếu `SLO` nới lỏng lên `300 ms` cho phép gom `batch = 64` (giảm overhead/ảnh, đẩy `X` lên `~450 req/s`), số GPU cần giảm xuống `ceil(600 / (450 × 0.70)) = 2` GPU. Ngược lại nếu tăng tốc độ băng chuyền gấp đôi (`λ_peak = 1,200 req/s`) mà giữ nguyên SLO `150 ms`, cần `ceil(1200 / 175) = 7` GPU (vượt `ResourceQuota = 6`, khi đó buộc phải nâng quota hoặc dùng TensorRT INT8).

---

## 5. Khó khăn và cách xử lý

- **Tải dữ liệu CIFAR-10 từ `cs.toronto.edu` bị chậm trên Colab và laptop:** Tải trực tiếp qua `torchvision` chỉ đạt ~12–80 KB/s. Đã xử lý bằng cách tải sẵn file nén `cifar-10-python.tar.gz` từ mirror Google Cloud Storage (`170,498,071` bytes, khớp đúng MD5 gốc) vào `data/raw/` trước khi chạy `python run.py s1 data` để `prepare_data.py` kiểm chứng MD5 và sinh `data/cifar10k.npz` trong vài giây mà không sửa file khóa.
- **Lỗi `spawn` trên Windows ở S2:** `demo_spawn.py` và `run_processes` (dùng `lambda`) lỗi do `spawn` import lại module và không pickle được hàm ẩn danh. Đã cô lập thân chạy vào `if __name__ == "__main__":` và tách helper top-level `_apply_task`.

---

## 6. Tự đánh giá

- **Tiến độ checkpoint:** Hoàn thành đầy đủ CP1–CP5 (`14/14` mục trên `python run.py status`).
- **Kiểm tra nhất quán S3 (`python run.py s3 check`):** Đạt **22/22** kiểm tra.
- **Tự chấm script (`python run.py grade`):** Đạt toàn bộ các hạng mục tự kiểm (scripted points **67/67**, không có cảnh báo `FROZEN.sha256`). Lưu ý theo `RUBRIC.md`, `GPU_THRESHOLDS_CALIBRATED` hiện là `False` nên điểm S1 trên script mang tính tự kiểm thực hành; điểm chính thức gồm thêm seed ẩn cho `policy_queue`, chấm nội dung S1/S2/S3 (33 điểm TA) và vấn đáp 2 phút.

---

## 7. Tài liệu tham khảo

1. Tài liệu hướng dẫn nội bộ Lab 17 (`README.md`, `CHECKPOINTS.md`, `docs/s1-gpu.md`, `docs/s2-cluster.md`, `docs/s3-design.md`).
2. PyTorch Documentation — Automatic Mixed Precision (`torch.amp`) và PyTorch Profiler: https://pytorch.org/docs/stable/amp.html
3. Python Standard Library Documentation — `multiprocessing` (`spawn` context), `concurrent.futures`, `asyncio`: https://docs.python.org/3/library/multiprocessing.html
4. Kubernetes & KEDA Documentation — Probes, ResourceQuota, ScaledObject: https://keda.sh/docs/
