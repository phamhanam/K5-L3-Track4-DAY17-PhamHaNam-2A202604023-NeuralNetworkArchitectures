# Báo cáo Day 17 · Viết và kiểm thử MLP, CNN

## 1. So sánh MLP và CNN (Baseline qua 3 seed)

| Model | Config | Params | val_acc (3 seed) | test_acc (3 seed) |
|---|---|---:|---:|---:|
| `raw_mlp` | `default` | 50,890 | 95.26 ± 0.37% | 95.83 ± 0.34% |
| `cnn` | `w8-flatten` | 9,098 | 98.12 ± 0.16% | 98.45 ± 0.09% |

- `cnn` (`w8-flatten`) chỉ dùng **9,098** tham số (ít hơn **5.59×** so với **50,890** tham số của `raw_mlp`) nhưng đạt `val_acc` cao hơn **+2.86 điểm %** (`98.12%` vs `95.26%`).
- **Vai trò của dùng chung kernel (weight sharing):** Thay vì gán một trọng số riêng cho từng pixel trong ảnh 28×28 như lớp fully-connected của MLP, `conv2d` dùng chung cùng một bộ kernel 3×3 trượt qua mọi vị trí không gian (tạo thành từng cột qua `unfold`). Nhờ vậy mạng giữ nguyên cấu trúc cục bộ 2D (cạnh, nét cong), ít tham số hơn, giảm overfitting và khái quát hóa tốt hơn ngay cả khi chữ số hơi lệch tâm (`val_shift4` đạt `60.35%` so với `27.85%` của MLP).

## 2. Shuffle test (`--permute`, seed 0)

| Model | Config | val_acc gốc | val_acc xáo (`--permute`) | Chênh lệch val | test_acc gốc | test_acc xáo |
|---|---|---:|---:|---:|---:|---:|
| `raw_mlp` | `default` | 94.90% | 95.28% | +0.38 điểm % | 95.51% | 95.86% |
| `cnn` | `w8-flatten` | 98.22% | 94.50% | -3.72 điểm % | 98.43% | 94.92% |

- **Ảnh hưởng của vị trí tương đối giữa các pixel:**
  - `raw_mlp` gần như bất biến trước phép hoán vị cố định vì lớp đầu nối trực tiếp toàn bộ 784 pixel vào 64 neuron ẩn; việc đổi thứ tự các cột đầu vào chỉ tương đương đổi thứ tự hàng của ma trận `W1`.
  - Ngược lại, `cnn` suy giảm mạnh (**-3.72 điểm %** trên `val_acc`, **-3.51 điểm %** trên `test_acc`) vì các cửa sổ 3×3 của `conv2d` phụ thuộc vào tính lân cận không gian. Khi các pixel bị xáo trộn rời rạc, ô 3×3 không còn chứa nét vẽ có cấu trúc, làm mất lợi thế quy nạp không gian (spatial inductive bias) của CNN.

## 3. Thử nghiệm các thay đổi riêng lẻ ở seed 0 (và đối chiếu kiến trúc khác)

Ngưỡng lọc theo tập validation: `val_acc >= 98.22% - 0.50% = 97.72%`.

| Model | Config | Params | val_acc | val_shift4 | p95_ms | train_s | Đạt ngưỡng val? |
|---|---|---:|---:|---:|---:|---:|---|
| `cnn` | `w8-flatten` (gốc) | 9,098 | 98.22% | 61.52% | 1.128 | 48.3 | Mốc đối chiếu |
| `cnn` | `w8-flatten-aug2` | 9,098 | 98.06% | **90.96%** | 1.098 | 57.5 | Đạt (-0.16%) |
| `cnn` | `w8-flatten-bn` | 9,146 | 98.16% | 63.94% | 0.933 | 63.0 | Đạt (-0.06%) |
| `cnn` | `w8-gap` | 1,418 | 66.14% | 64.82% | 0.865 | 57.1 | Loại (-32.08%) |
| `lstm` | `default` | 24,714 | 96.78% | 46.78% | 0.692 | 16.5 | Loại (-1.44%) |

- **Đánh đổi giữa `lstm` và `cnn` gốc:** `lstm` (`default`) đọc ảnh tuần tự 28 hàng nên huấn luyện nhanh hơn đáng kể trên CPU (`16.5s` so với `48.3s`) và có độ trễ dự đoán thấp hơn (`p95_ms = 0.692 ms` so với `1.128 ms`), nhưng cần nhiều tham số hơn khoảng **2.7×** (`24,714` vs `9,098`) và đạt `val_acc` thấp hơn (`96.78%` vs `98.22%`) cũng như yếu hơn khi dịch ngang 4 pixel (`val_shift4 = 46.78%` vs `61.52%`) vì mỗi hàng đầu vào không có cơ chế chia sẻ trọng số tịnh tiến theo chiều ngang như CNN.
- Trong nhóm CNN: `--bn` cải thiện nhẹ khả năng chịu dịch (`63.94%`) nhưng tăng thời gian train (`63.0s`); `--head gap` giảm tham số xuống `1,418` nhưng làm mất vị trí không gian trước lớp phân loại tuyến tính 16→10 nên `val_acc` tụt xuống `66.14%`; `--augment 2` không thêm tham số hay độ trễ suy luận (`9,098` params, `p95_ms = 1.098 ms`) nhưng đẩy `val_shift4` lên `90.96%`.

## 4. Cấu hình lựa chọn, đánh giá 3 seed trên tập test và rủi ro thực tế

- **Cấu hình chọn:** model `cnn`, config `w8-flatten-aug2` (`python train.py --model cnn --augment 2`).
- **Lý do chọn:** Trong các cấu hình thỏa ngưỡng `val_acc >= 97.72%` ở seed 0, `w8-flatten-aug2` có `val_shift4` cao nhất (**90.96%**, vượt +29.44 điểm % so với CNN gốc `61.52%`) trong khi `val_acc` chỉ giảm `0.16` điểm % (`98.06%` vs `98.22%`), không làm tăng kích thước mô hình hay độ trễ dự đoán.

**Đối chiếu trên tập test qua 3 seed (`0, 1, 2`):**

| Model | Config | test_acc (3 seed) | shift2_acc (3 seed) | shift4_acc (3 seed) |
|---|---|---:|---:|---:|
| `cnn` | `w8-flatten` | 98.45 ± 0.09% | 95.26 ± 0.72% | 62.95 ± 1.17% |
| `cnn` | `w8-flatten-aug2` | 98.52 ± 0.06% | 97.71 ± 0.10% | 91.09 ± 0.59% |

*(Ở seed 0, `w8-flatten-aug2` đạt `test_acc = 98.58%`, `shift2_acc = 97.64%`, `shift4_acc = 91.76%` so với `w8-flatten` seed 0 là `98.43%`, `95.31%`, `63.22%`.)*

- **Rủi ro khi sử dụng thực tế:** Mô hình mới chỉ được huấn luyện với phép dịch ngẫu nhiên nhỏ trong `[-2, +2]` pixel trên nền tối đồng nhất chuẩn MNIST (`random_shift`), nên khi triển khai thực tế vẫn dễ giảm mạnh độ chính xác nếu gặp chữ số bị **xoay nghiêng lớn, co giãn kích thước, nét mảnh/đậm bất thường, nhiễu nền hoặc xuất hiện nhiều chữ số dính nhau** trong cùng khung hình.