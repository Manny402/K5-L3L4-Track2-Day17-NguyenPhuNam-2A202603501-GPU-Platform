# GPU Stack · Section 1

## 1. Chuỗi phần cứng đến framework (Môi trường đo thực tế)

Thông số ghi nhận từ [results/env.json](../../results/env.json) khi chạy `python run.py check env` trên runtime Google Colab:

```text
[Phần cứng GPU]       NVIDIA Tesla T4 · kiến trúc Turing · Compute Capability 7.5 (sm_75)
        │             15,360 MiB VRAM · có Turing Tensor Cores (FP16 / INT8)
        ▼
[Máy chủ & OS]        Linux 6.6.159+ (x86_64) · 2 vCPU · Python 3.13.16
        │
        ▼
[NVIDIA Driver API]   Driver 580.82.07 (nvidia.ko / libcuda.so)
        │
        ▼
[CUDA Runtime]        CUDA 13.0 (libcudart) + cuDNN (version code: 92800)
        │
        ▼
[Framework]           PyTorch 2.14.1+cu130 (cuda_available: true)
        │
        ▼
[Ứng dụng Lab 17]     lab/s1/pipeline.py (ResNet-18 trên 10,000 ảnh train / 2,000 ảnh test)
```

---

## 2. Trả lời câu hỏi về tương thích tầng

### Câu 1: Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?

- **Lỗi gặp phải:** Khi PyTorch khởi tạo ngữ cảnh GPU (`torch.cuda.init()`), CUDA Runtime kiểm tra phiên bản driver thông qua `cuDriverGetVersion` và thất bại với mã lỗi `cudaErrorInsufficientDriver` (`35`). Ở tầng Python, PyTorch ném ngoại lệ dạng:
  `RuntimeError: The NVIDIA driver on your system is too old (found version ...). Please update your GPU driver...` (hoặc `CUDA driver version is insufficient for CUDA runtime version`).
- **Nằm ở tầng nào:** Lỗi xảy ra tại **ranh giới giữa CUDA Runtime (`libcudart` đi kèm trong wheel PyTorch) và CUDA Driver API / Kernel Driver (`libcuda.so` / `nvidia.ko` cài trên host)** — trước khi bất kỳ kernel tính toán nào kịp chạy. (Trừ trường hợp có gói CUDA Forward Compatibility trên datacenter OS được cấu hình hợp lệ, nếu không driver cũ hơn yêu cầu tối thiểu của bản CUDA minor/major trong wheel sẽ bị từ chối).

### Câu 2: Một image chỉ build cho `sm_90` chạy trên GPU Tesla T4 (`sm_75`) sẽ ra sao?

- Kiến trúc `sm_90` (Hopper, ví dụ H100) sử dụng tập lệnh máy (SASS) và tính năng phần cứng thế hệ mới hơn Turing (`sm_75` trên Tesla T4).
- Nếu image hoặc wheel PyTorch được biên dịch chỉ với `sm_90` SASS mà không có `sm_75` cubin hay PTX mức `<= 7.5` (ví dụ `compute_75`), quá trình kiểm tra thiết bị qua driver vẫn có thể thấy GPU, nhưng ngay khi gọi kernel CUDA đầu tiên lên Tesla T4, CUDA Runtime không tìm được mã máy tương thích và cũng không thể JIT biên dịch ngược PTX cấp cao hơn (`compute_90`) xuống kiến trúc cũ hơn (`sm_75`).
- Hệ quả là chương trình dừng ngay với lỗi:
  `RuntimeError: CUDA error: no kernel image is available for execution on the device` (`cudaErrorNoKernelImageForDevice`).
