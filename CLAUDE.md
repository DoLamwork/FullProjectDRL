# Deep RL for Adaptive Handover - Simulation Tool

## Tổng quan

`do_an_cu_nhan` là công cụ mô phỏng mạng cellular để sinh dữ liệu huấn luyện mô hình Deep RL (PPO) tối ưu handover. Công cụ mô phỏng di chuyển UE theo lưới Manhattan, tính toán RSRP/SINR với mô hình radio 3GPP, và lưu kết quả ra CSV.

**Mục tiêu cuối cùng**: Tạo dataset có thể đưa trực tiếp vào `HandoverOptimDRL` để train PPO agent.

---

## Cấu trúc thư mục

```
do_an_cu_nhan-main/
├── main.py                    # Entry point, CLI interface
├── simulation.py              # CellularNetworkReceivedPower class
├── mobility.py                # GridMobility (Manhattan movement)
├── radio_models.py            # RadioModel (3GPP UMa NLOS path loss, SF, SINR)
├── config.py                  # Configuration (radio params, UE behavior)
├── logger.py                  # SimulationLogger (CSV output)
├── utils.py                   # Helper functions
├── hexagons.py                # Hexagonal BS deployment
├── convert_to_vienna_format.py # ✅ Converter to .mat format (READY)
└── data/
    ├── raw/                   # .npz files from simulation (all BS measurements)
    └── processed/             # .mat files for HandoverOptimDRL
```

---

## Quyết định thiết kế (Design Decisions)

### 1. Time Resolution

- **Target**: delta_t = 10ms (như Vienna dataset)
- `do_an_cu_nhan` chạy với `time_per_step = 0.01` (10ms)
- **Steps per trace**: 6000 steps → tổng thời gian = 6000 × 10ms = **60 giây**
- Lý do: match với Vienna traces (~54-86s), đủ dài để handover xảy ra

### 2. Số lượng BS

- **Fixed 5 BS** (như Vienna dataset)
- Layout: hexagonal grid cover, điều chỉnh kích thước vùng (width/height) sao cho đúng 5 hex cells nằm trong vùng mô phỏng
- Grid spacing: **200m** (giữ nguyên default)
- Cần tính toán hoặc trial-and-error để đạt đúng 5 BS

### 3. Radio Parameters (aligned với Vienna + 3GPP UMa)

| Parameter | Value | Note |
|-----------|-------|------|
| Fc | 2.1e9 Hz | 2.1 GHz (như Vienna) |
| Ptx (ground BS) | 35.0 dBm | Giữ nguyên |
| Ptx (UAV) | 40.0 dBm | (UAV tắt, không dùng) |
| GTX, GRX | 2.0 dB | Giữ nguyên |
| H_BS | 30.0 m | BS height (theo MATLAB Vienna) |
| H_UT | 1.5 m | UE height |
| **Path Loss Model** | **3GPP UMa NLOS** | TR 38.901 |
| PL_LOS(d) | 28 + 20·log10(fc_GHz) + 10·2.1·log10(d/10) | Reference |
| PL_NLOS(d) | max(PL_LOS, 13.82 + 39.08·log10(d) + 20·log10(fc_GHz) - 0.6·(h_UT-1.5)) | Used for ground BS |
| SF_sigma_NLOS | 8.0 dB | Theo 3GPP UMa |
| SF_sigma_LOS | 4.0 dB | (không dùng vì NLOS) |
| SF_decorrDist | 13.86 m | 20·log(2) (theo MATLAB Vienna) |
| HOM | 3.0 dB | Giữ nguyên (handover trigger) |
| Noise (N_DBM) | -100.0 dBm | Giữ nguyên |

**Lưu ý**: Ground BS luôn dùng NLOS. Khoảng cách `d` = 3D distance sqrt(d2D² + (h_BS-h_UT)²).

### 4. UE Speed Distribution

- **Option A**: Mỗi UE có speed cố định
- Speeds: **30, 50, 70, 90 km/h** (như Vienna dataset)
- Trong mỗi trace: tạo 4 UE, mỗi UE 1 speed
- Kết quả: 4 file `.mat` riêng (mỗi UE 1 file) với speed tương ứng

### 5. Multi-UE Handling

- Mỗi UE tạo **1 file .mat riêng**
- File naming: `rsrp_ue{idx}_speed{spd}.mat`, `sinr_ue{idx}_speed{spd}.mat`
- Ví dụ: `rsrp_ue0_speed30.mat`, `sinr_ue0_speed30.mat`
- Trong converter: iterate qua từng UE, lấy data của UE đó, lưu thành file riêng

### 6. L3 Filtering

- **Location**: `HandoverOptimDRL/dataloader.py` áp dụng L3 filtering khi load data
- **Converter**: Lưu **raw** RSRP/SINR (chưa L3 filter, chưa clip)
- **Weight**: `w = 1 / (2 ** (16/4)) = 1/16 = 0.0625` (có trong config)
- **Upsample factor**: mặc định 1 (không upsample) vì delta_t đã match (10ms)

### 7. SINR Normalization

- **Converter**: lưu raw SINR (dB, có thể -inf)
- **HandoverOptimDRL**: clip về [-10, 10] dB và normalize về [0, 1] trong env
- Không cần normalize trong converter

### 8. UAV-BS

- **Tắt** (`add_uav_cover = False`)
- Chỉ dùng ground BS (NLOS)
- Đơn giản hóa, focus vào 5 ground BS

### 9. Grid Spacing

- **Giữ nguyên 200m**
- Ảnh hưởng:
  - Số BS (hex grid count) → cần điều chỉnh width/height để có đúng 5 BS
  - SF decorrelation: `sf_decorr = 13.86 m` (theo MATLAB Vienna)
  - SF turn penalty: `0.5 * 200 = 100m`
- Đây là hợp lý với mô hình 3GPP

### 10. Output Directory

```
do_an_cu_nhan-main/
  data/
    raw/           # CSV từ simulation
    processed/     # .mat files từ converter (cho HandoverOptimDRL)
```

---

## Cách hoạt động (Updated)

### 1. Khởi tạo (`main.py` → `CellularNetworkReceivedPower.__init__`)

- Tạo vùng mô phỏng hình chữ nhật với **width/height được tính toán để có đúng 5 BS**
- Grid đường thẳng với spacing **200m**
- Trên mỗi giao điểm grid, đặt 1 UE với:
  - Vị trí: giao điểm ngẫu nhiên
  - Hướng: ngẫu nhiên (0:E, 1:N, 2:W, 3:S)
  - Tốc độ: **cố định** theo UE index (0→30km/h, 1→50km/h, 2→70km/h, 3→90km/h)
- Trình bày **5 ground BS** dạng lưới hex (UAV tắt)
- Khởi tạo `RadioModel`, `GridMobility`, `SimulationLogger`
- **Thêm**: Khởi tạo array `all_rsrp` và `all_sinr` shape (steps, n_ues, n_bs)

### 2. Mô phỏng từng step (`update()`)

Mỗi **10ms** (`time_per_step = 0.01`), với mỗi UE:

**Di chuyển**:
- Tính quãng đường = speed × time_per_step
- `mobility.step_manhattan_on_grid()` di chuyển dọc theo grid
- Tại giao đường, có thể rẽ (random)
- Sau 3 lần rẽ: dừng lại `STOP_DURATION_STEPS` (9 steps = 90ms) → ramp up `RAMP_DURATION_STEPS` (2 steps = 20ms)

**Tính toán radio** (như cũ):
- `RadioModel.get_serving_bs()` chọn serving BS dựa trên RSRP
- `RadioModel.get_all_bs_measurements()`: tính RSRP và SINR cho **tất cả BS**
- Lưu toàn bộ vào `all_rsrp[frame, ue_idx, :]` và `all_sinr[frame, ue_idx, :]`

**Logging** (CSV):
- Ghi log các giá trị serving BS (như cũ)

### 3. Kết thúc

Sau `steps = 6000`:
1. Lưu `all_rsrp` và `all_sinr` thành file `.npy` (tạm thời)
2. Gọi `logger.save_data_to_csv()` → CSV với thông tin serving BS
3. Converter đọc `.npy`, xử lý, lưu `.mat` files

---

## Định dạng output

### CSV (từ logger)

**Tên file**: `{num_ues}_UE_Data_{timestamp}.csv`

**Cấu trúc**: Như cũ, chỉ có thông tin serving BS:
```
Step, ue0_x, ue0_y, ue0_direction, ue0_connected_bs, ue0_current_prx, ue0_sinr, ue0_speed, ue0_handover, ue1_x, ...
```

### .npy (intermediate từ simulation)

**Tên file**: `data/raw/all_measurements_{num_ues}ues_{timestamp}.npz` (compressed)

**Nội dung**:
```python
data = np.load('all_measurements_4ues.npz')
rsrp_all = data['rsrp']  # shape (6000, 4, 5) - (steps, n_ues, n_bs)
sinr_all = data['sinr']  # shape (6000, 4, 5)
speeds = data['speeds']  # shape (4,) - [30, 50, 70, 90]
```

### .mat (final cho HandoverOptimDRL)

**Thư mục**: `data/processed/`

**Tên file**:
```
rsrp_ue0_speed30.mat  -> variable 'rsrp': (6000, 5)
sinr_ue0_speed30.mat  -> variable 'sinr': (6000, 5)
rsrp_ue1_speed50.mat  -> 'rsrp': (6000, 5)
sinr_ue1_speed50.mat
rsrp_ue2_speed70.mat
sinr_ue2_speed70.mat
rsrp_ue3_speed90.mat
sinr_ue3_speed90.mat
```

**Lưu ý**: HandoverOptimDRL `dataloader.py` sẽ:
1. Load file, `.T` → shape (5, 6000) → (6000, 5)
2. Upsample (nếu cần, factor=1)
3. L3 filtering
4. Clip SINR và normalize trong env

---

## Kế hoạch triển khai chi tiết

### Phase 1: Thiết lập simulation để lưu full RSRP/SINR arrays ✅ DONE

**Đã hoàn thành**:
- `simulation.py`: 
  - Khởi tạo `all_rsrp`, `all_sinr` arrays shape (steps, n_ues, n_bs)
  - Trong `update()`: gọi `get_all_bs_measurements()` và lưu vào arrays
  - Trong `run_animation()`: lưu `.npz` trước khi lưu CSV
- `radio_models.py`: Cập nhật `get_all_bs_measurements()` trả về RSRP/SINR cho tất cả BS
- `config.py`: Cập nhật `FC = 2.1e9`
- `radio_models.py`: Sửa `calculate_path_loss_idx()` dùng **3GPP UMa NLOS** model
- `config.py`: Cập nhật `H_BS = 30.0 m`, `SF_DECORR = 13.86 m`, `SF_SIGMA = {'LOS': 4.0, 'NLOS': 8.0}`
- `simulation.py`: Dùng `sf_decorr` từ config
- `radio_models.py`: Đổi tên `calculate_received_power_idx()` → `calculate_rsrp()` và tất cả biến `prx` → `rsrp`
- `simulation.py`, `logger.py`: Cập nhật các gọi hàm và tên biến

**Còn cần**:
- [ ] Xác định width/height cho đúng 5 BS
- [ ] Test end-to-end: simulation → converter → load in HandoverOptimDRL
- [ ] Train PPO và verify reward/stats

## Workflow sử dụng

```bash
# 1. Chạy simulation
cd do_an_cu_nhan-main
python main.py
# Nhập các tham số (rect length, width, num_ues=4, grid spacing=200, UAV=n)
# Output:
#   - data/raw/all_measurements_4ues_*.npz
#   - data/raw/4_UE_Data_*.csv (optional, for inspection)

# 2. Chuyển sang định dạng Vienna
python convert_to_vienna_format.py --input data/raw/all_measurements_4ues_*.npz --output-dir data/processed
# Output: data/processed/rsrp_ue{0-3}_speed{30,50,70,90}.mat
#         data/processed/sinr_ue{0-3}_speed{30,50,70,90}.mat

# 3. Train PPO
cd ../HandoverOptimDRL
python scripts/train_ppo.py --root-path . --data-dir data/processed
```

---

## Các câu hỏi còn cần làm rõ

1. **BS Layout cụ thể**: Bạn muốn tôi:
   - A) Viết script test để tìm width/height cho đúng 5 BS với grid_spacing=200m?
   - B) Sửa `hexagons.py` hoặc `simulation.py` để chỉ giữ 5 BS đầu tiên (không phụ thuộc vào width/height)?
   - C) Cung cấp width/height cụ thể từ bạn?

2. **Radio parameters**:
   - Tất cả params đã đề xuất trong bảng trên đúng không?
   - Có điều chỉnh gì thêm không?

3. **Grid spacing**: Xác nhận giữ 200m?

4. **Output**: Sau converter, xác nhận `.mat` files có đúng format như mô tả?

5. **Testing**: Bạn muốn tôi:
   - A) Triển khai toàn bộ và test end-to-end?
   - B) Đầu tiên test layout với 5 BS, sau đó triển khai từng phase?

---

## Ghi chú kỹ thuật

### Mô hình radio (3GPP UMa TR 38.901)

- **Path loss (NLOS)**: 
  - PL_LOS(d) = 28.0 + 20·log10(fc_GHz) + 10·2.1·log10(d/10)
  - PL_NLOS(d) = max(PL_LOS, 13.82 + 39.08·log10(d) + 20·log10(fc_GHz) - 0.6·(h_UT - 1.5))
  - d = 3D distance = √(d2D² + (h_BS - h_UT)²)
- **Shadow fading**: Log-normal(0, σ), σ = 8.0 dB (NLOS)
  - Decorrelation: ρ = exp(-Δd / D_corr), D_corr = 13.86m
  - Khi UE rẽ: thêm penalty `sf_turn_penalty_m = 0.5 × grid_spacing`
- **RSRP**: `Ptx + Gtx + Grx - PL - SF` (dBm)
- **SINR**: `Prx_serving / (Σ Prx_interferers + Noise)`, `Noise = -100 dBm`

### Handover trigger (trong simulation)

- Simple A3-like: `if Prx_new > Prx_current + HOM (3dB)` → handover
- Không có TTT, không có ping-pong protection

### L3 Filtering trong dataloader

```python
w = 1 / (2 ** (l3_k / 4)) = 1/16 = 0.0625
filtered[t] = (1-w) * filtered[t-1] + w * measured[t]
```

---

## Tham khảo

- **Paper**: "2024-Deep RL for Adaptive Handover Protocols in Mobile Networks"
- **HandoverOptimDRL**: Dataloader sử dụng L3 filtering, clip SINR [-10, 10] dB
- **3GPP TS 36.331**: RRC measurements, A3 event, T310

---

## TODO

- [ ] Xác định width/height cho đúng 5 BS (hoặc sửa hexagons.py để chỉ giữ 5 BS)
- [ ] Sửa `simulation.py`: Đồng bộ số steps (hiện tại range(self.steps + 1) → nên là range(self.steps) để có đúng 6000 steps)
- [ ] Test end-to-end: simulation → converter → load in HandoverOptimDRL
- [ ] Train PPO và verify reward/stats

---

## Liên kết với HandoverOptimDRL

**HandoverOptimDRL expects**:
- `data/processed/` chứa `.mat` files với variable: `'rsrp'` và `'sinr'`, shape (n_timesteps, n_bs)
- `dataloader.load_preprocess_dataset()`:
  1. Load .mat, lấy variable cuối cùng từ keys
  2. `.T` → shape (n_bs, n_timesteps) → (n_timesteps, n_bs)
  3. Upsample (factor=1)
  4. L3 filtering với `w = 1/16`
  5. Return filtered arrays
- `HandoverEnvPPO` nhận list of (rsrp, sinr) arrays, mỗi array shape (T, n_bs)
- Mỗi episode: 1 trace (1 dataset)

**Data flow**:
```
simulation → all_rsrp.npz (raw, steps=6000) 
  → converter → .mat files (raw, 6000x5)
    → dataloader → transpose → upsample → L3 filter → (T', 5)
      → env → clip SINR [-10,10] → normalize [0,1]
```

---

## Kết luận

Với các quyết định trên, pipeline sẽ:
1. Sinh dữ liệu synthetic với 5 BS, 4 UE (30/50/70/90 km/h), 60s traces, resolution 10ms
2. Lưu raw RSRP/SINR đầy đủ cho tất cả BS
3. Converter chuyển sang .mat format (chưa filter)
4. HandoverOptimDRL dataloader áp dụng L3 filtering
5. PPO train với data có distribution tương tự Vienna dataset

**Cần xác nhận cuối**: BS layout (width/height hoặc mechanism để có đúng 5 BS) và tất cả radio params.
