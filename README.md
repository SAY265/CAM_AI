# Pick-and-Place Robot AI — YOLO + Dual-Stream Regression

Hệ thống AI điều khiển **robot cánh tay 5-DOF** gắp đặt vật thể (pick-and-place) bằng camera.  
Pipeline: **Camera → YOLOv8 detect → Dual-Stream Regression → 5 góc khớp (joint angles)**

## Tổng quan kiến trúc

```
Camera (frame 640×480)
        │
        ├──→ YOLOv8n detect vật thể → crop ROI (224×224)
        │                                    │
        │                         MobileNetV3-Large ──→ 960-dim (Detail)
        │                                                       │
        ├──→ Full frame resize (128×128)                        │
        │         │                                             │
        │    MobileNetV3-Small ──→ 576-dim (Context)            │
        │                                    │                  │
        ├──→ Bbox [cx, cy, w, h] ──→ Encoder ──→ 64-dim        │
        │                                    │                  │
        │                     ┌──────────────┴──────────────────┘
        │                     ▼
        │              Concat (1600-dim)
        │                     │
        │              SE Attention
        │                     │
        │              Regression Head
        │              512 → 256 → 128 → 5
        │                     │
        ▼                     ▼
  Denormalize [-1,1] → 5 góc khớp thực (J0-J4)
        │
        ▼
  ESP32-S3 → Robot Arm 5-DOF
```

## Tại sao chọn kiến trúc này?

### 1. YOLOv8 Object Detection
- **Mục đích**: Tìm vật thể cần gắp trong frame, crop vùng chứa vật
- **Lý do**: Thay vì cho AI xử lý toàn bộ frame (nhiều noise), chỉ focus vào vùng quan trọng
- **YOLOv8n** (nano): nhẹ nhất, chạy realtime trên edge device

### 2. Dual-Stream Architecture (cải tiến chính)
Phiên bản đầu (v1) chỉ dùng crop → model mất thông tin vị trí vật thể trong frame → kết quả kém.

**Giải pháp: 2 luồng song song**

| Stream | Input | Backbone | Output | Vai trò |
|---|---|---|---|---|
| **Detail** | Crop 224×224 | MobileNetV3-Large | 960-dim | Chi tiết hình dạng, texture vật thể |
| **Context** | Full frame 128×128 | MobileNetV3-Small | 576-dim | Vị trí tương đối vật thể vs bàn/robot |
| **Bbox** | [cx, cy, w, h] | 2-layer MLP | 64-dim | Tọa độ chính xác vật thể trong frame |

- **MobileNetV3**: Nhẹ, nhanh, hiệu quả — phù hợp deploy trên Pi5/edge
- **Pre-trained ImageNet**: Transfer learning, không cần train CNN từ đầu

### 3. SE Attention (Squeeze-and-Excitation)
- Sau khi concat 3 streams (1600-dim), SE block học **trọng số cho từng channel**
- Model tự quyết định stream nào quan trọng hơn cho mỗi sample
- Ví dụ: vật ở xa → context quan trọng hơn; vật gần → detail quan trọng hơn

### 4. Regression Head
```
1600-dim → Linear(512) + BN + ReLU + Dropout(0.3)
         → Linear(256) + BN + ReLU + Dropout(0.3)
         → Linear(128) + BN + ReLU + Dropout(0.15)
         → Linear(5) → output
```
- **BatchNorm**: ổn định training, giảm internal covariate shift
- **Dropout giảm dần**: regularization mạnh ở đầu, nhẹ ở cuối
- **4 lớp MLP**: đủ capacity cho quan hệ phi tuyến phức tạp

## Tối ưu Training

### OneCycleLR Scheduler
```
LR: 3e-5 ──warmup 10%──→ 3e-4 (max) ──cosine decay──→ 3e-7
```
- **Warmup**: LR tăng dần 10% epoch đầu → tránh divergence
- **Cosine decay**: LR giảm mượt → model hội tụ mịn hơn ở cuối
- **Tốt hơn CosineAnnealing** vì có warmup và final_div tốt hơn

### SWA (Stochastic Weight Averaging)
- Bắt đầu ở **75% training** (epoch 225/300)
- Average weights từ nhiều epoch cuối → model nằm ở vùng loss phẳng hơn
- Thường giảm thêm **5-15% error** miễn phí

### Random Erasing (p=0.2)
- Xóa ngẫu nhiên vùng nhỏ trong crop → model không phụ thuộc 1 vùng duy nhất
- Tương tự Dropout nhưng ở mức pixel thay vì feature

### Freeze Strategy
- Chỉ freeze **4/16 blocks đầu** của mỗi backbone (thay vì 8)
- Các layer đầu học edge/texture chung → giữ nguyên
- Các layer sau cần fine-tune cho domain cụ thể (robot, vật thể)

### Label Normalization
- Tất cả joint angles được normalize về **[-1, 1]** trước khi train
- **SmoothL1Loss** thay vì MSE: robust hơn với outlier, gradient bounded
- Denormalize khi inference bằng `norm_params.json` (min/max từng joint)

## Kết quả Training

### Regression Model — So sánh các phiên bản

| Model | Val Loss | MSE | MAE | MAE % | Sai lệch/joint |
|---|---|---|---|---|---|
| v1: ResNet34 + LSTM | 0.0046 | — | 0.096 | ~4.8% | ~4.9° |
| v2: YOLO + MobileNet (single) | 0.0314 | 0.0669 | 0.148 | ~7.4% | ~7.6° |
| **v3: Dual-Stream + SE** | **0.0011** | **0.0021** | **0.030** | **~1.5%** | **~1.55°** |

### YOLO Object Detection — So sánh các phiên bản

| Model | Data | Epochs | mAP50 | Precision | Recall | Detect Rate (video) |
|---|---|---|---|---|---|---|
| v1: YOLOv8n pretrained fine-tune | 279 ảnh | 50 | 0.378 | — | — | ~52% |
| **v2: YOLOv8n + more data + stronger aug** | **745 ảnh** | **100** | **0.721** | **0.715** | **0.581** | **~64%** |

- Best epoch: 79/100
- 234 frame gripper-carrying vẫn chưa được label → detect rate còn hạn chế giai đoạn gắp

### Ước tính sai lệch thực tế (arm ~25-30cm)

| Joint | Range | Sai lệch TB |
|---|---|---|
| J0 (Base) | 123° (-51→72) | ~1.86° |
| J1 (Shoulder) | 94° (-4→90) | ~1.42° |
| J2 (Elbow) | 134° (-69→65) | ~2.03° |
| J3 (Wrist) | 111° (-90→21) | ~1.68° |
| J4 (Gripper) | 50° (0→50) | ~0.76° |

- End-effector: **~5-10mm** sai lệch trung bình
- Đủ tốt cho gắp vật **>5cm** (hộp, chai)

## Dữ liệu

- **48 episodes**, **13,680 frames** từ camera quan sát robot
- Mỗi frame gắn 5 giá trị joint angles (thu bằng teleoperation)
- Chia **80% train (10,944) / 20% val (2,736)** — seed cố định
- **YOLO preprocessing**: crop vật thể + bbox normalized + full frame path → cache `yolo_labels.json`

### Data Augmentation (chỉ train set)

| Augmentation | Crop (224×224) | Context (128×128) |
|---|---|---|
| ColorJitter | brightness/contrast/saturation 0.3, hue 0.05 | brightness/contrast 0.2 |
| RandomRotation | 5° | — |
| RandomAffine | translate 5% | — |
| Random Erasing | p=0.2, scale 2-15% | — |

## Cấu trúc Project

```
run_model.py           # MAIN — Inference realtime (--video / --webcam / --realsense)
model.py               # Dual-Stream CropActionPredictor (MobileNetV3-L + S + SE)
dataset_loader.py      # YOLO crop dataset, 4-tuple (crop, context, bbox, action)
train.py               # Training: OneCycleLR + SWA + Random Erasing
test_model.py          # Evaluate trên validation set
export_onnx.py         # Export 3-input ONNX (crop + context + bbox)
config.py              # Cấu hình toàn project
deploy_realsense.py    # Deploy Intel RealSense D435i

dataset/               # 48 episodes (JSON labels + MP4 video)
processed_data/
  global_labels.json   # 13,680 frame paths + actions
  yolo_labels.json     # YOLO crops + bbox + frame_path (cache)
  norm_params.json     # Min/max cho normalize/denormalize
  crops/               # YOLO cropped images (224×224)
checkpoints/
  best_model.pth       # Best model weights
  latest_checkpoint.pth # Resume checkpoint
  action_ai.onnx       # ONNX model (3 inputs)
  swa_model.pth        # SWA averaged model
yolo_finetune/
  yolo_custom.pt       # YOLOv8 fine-tuned (v2, mAP50=0.721)
  improve_yolo.py      # Pipeline: extract frames → auto-label → train
  label_tool.py        # Công cụ label thủ công
  train_yolo.py        # Train YOLO riêng lẻ
  auto_label.py        # Auto-label bằng pretrained YOLO
  extract_frames.py    # Trích xuất frames từ video
  dataset.yaml         # YOLO dataset config
```

## Cách sử dụng

### 1. Cài đặt

```powershell
# Tạo venv Python 3.11 với GPU
python3.11 -m venv venv_gpu
.\venv_gpu\Scripts\Activate.ps1

# PyTorch CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Dependencies
pip install opencv-python onnxruntime ultralytics tqdm
```

### 2. Training

```powershell
# Training mới từ đầu (200 epochs)
python -u train.py --fresh --epochs 200 --batch-size 32 --lr 1e-4

# Resume từ checkpoint
python -u train.py --epochs 300 --batch-size 32 --lr 1e-4
```

### 3. Đánh giá

```powershell
python test_model.py
```

### 4. Export & Deploy

```powershell
# Export ONNX (3 inputs: crop + context + bbox)
python export_onnx.py

# Inference trên video (main runner)
python run_model.py --video dataset/episode_20260406_144907.mp4 --output output.mp4

# Deploy webcam realtime
python run_model.py --webcam

# Deploy Intel RealSense
python deploy_realsense.py
```

### 5. Fine-tune YOLO (cải thiện detection)

```powershell
# Pipeline đầy đủ: trích frame → auto-label → train
python yolo_finetune/improve_yolo.py --epochs 100 --batch 16

# Label thủ công các frame chưa được label
python yolo_finetune/label_tool.py --resume
```

## Yêu cầu hệ thống

| Component | Requirement |
|---|---|
| Python | 3.11 |
| PyTorch | 2.5+ với CUDA 12.1 |
| GPU | NVIDIA GTX 1650+ (4GB VRAM) |
| Libraries | opencv-python, ultralytics, onnxruntime, tqdm |

### Hardware Pipeline (deploy)
```
Camera → Raspberry Pi 5 → AI inference → ESP32-S3 → Robot Arm 5-DOF
```

## Checkpoint Format

```python
{
    'epoch': int,
    'model_state_dict': dict,
    'optimizer_state_dict': dict,
    'scheduler_state_dict': dict,
    'best_val_loss': float,
}
```

## ONNX Model

```
Inputs:
  - crop:    (batch, 3, 224, 224)  — YOLO cropped ROI
  - context: (batch, 3, 128, 128)  — Full frame resized
  - bbox:    (batch, 4)            — Normalized [cx, cy, w, h]

Output:
  - output:  (batch, 5)           — 5 joint angles normalized [-1, 1]
```

## Hướng dẫn đưa vào sử dụng (Deploy thực tế)

### Tổng quan Pipeline Deploy

```
┌─────────────────────────────────────────────────────────────────┐
│  TRAINING (PC với GPU)                                          │
│  train.py → best_model.pth → export_onnx.py → action_ai.onnx   │
└──────────────────────────┬──────────────────────────────────────┘
                           │ Copy file ONNX
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  INFERENCE (PC hoặc Raspberry Pi 5)                             │
│                                                                 │
│  Camera → YOLOv8n detect → Dual-Stream ONNX → 5 joint angles   │
│                                                    │            │
│                                             Serial/WiFi         │
└────────────────────────────────────────────────────┼────────────┘
                                                     │
┌────────────────────────────────────────────────────┼────────────┐
│  ROBOT CONTROLLER (ESP32-S3)                       ▼            │
│  Nhận 5 góc khớp → PCA9685/Servo Driver → 5 Servo Motors       │
│  Robot Arm 5-DOF thực hiện Pick-and-Place                       │
└─────────────────────────────────────────────────────────────────┘
```

### Bước 1: Export model sang ONNX

Sau khi training xong (hoặc model đủ tốt):

```powershell
cd "c:\Hoc tap\CAM_AI"
.\venv_gpu\Scripts\Activate.ps1

# Export best model
python export_onnx.py

# Nếu muốn export SWA model (thường tốt hơn)
python export_onnx.py --model checkpoints/swa_model.pth
```

File output: `checkpoints/action_ai.onnx` (~20MB)

### Bước 2: Test trên video/webcam trước

**Quan trọng**: Luôn test trên video trước khi đưa lên robot thật!

```powershell
# Test trên video dataset (xem predict có hợp lý không)
python run_model.py --video dataset/episode_20260407_161127.mp4 --output output.mp4 --no-display

# Test webcam realtime (quan sát output)
python run_model.py --webcam
```

Kiểm tra trên màn hình:
- YOLO có detect đúng vật thể không?
- Các góc khớp J0-J4 có thay đổi hợp lý khi vật di chuyển?
- Khi không có vật → giá trị có ổn định không?

### Bước 3: Kết nối ESP32-S3

#### Cách 1: USB Serial (đơn giản nhất)

**Phía Python (PC/Pi5)** — thêm vào `run_model.py`:

```python
import serial

# Kết nối ESP32 qua USB Serial
ser = serial.Serial('COM3', 115200, timeout=1)  # Windows
# ser = serial.Serial('/dev/ttyUSB0', 115200, timeout=1)  # Linux/Pi5

# Trong vòng lặp inference, sau khi có action:
command = f"{action[0]:.1f},{action[1]:.1f},{action[2]:.1f},{action[3]:.1f},{action[4]:.1f}\n"
ser.write(command.encode())
```

**Phía ESP32-S3** — Arduino code mẫu:

```cpp
#include <ESP32Servo.h>

Servo servos[5];
int servoPins[5] = {13, 12, 14, 27, 26};  // Chỉnh theo wiring thực tế
float jointAngles[5] = {0};

void setup() {
    Serial.begin(115200);
    for (int i = 0; i < 5; i++) {
        servos[i].attach(servoPins[i]);
    }
}

void loop() {
    if (Serial.available()) {
        String data = Serial.readStringUntil('\n');

        // Parse "J0,J1,J2,J3,J4"
        int idx = 0;
        int start = 0;
        for (int i = 0; i <= (int)data.length(); i++) {
            if (i == (int)data.length() || data[i] == ',') {
                if (idx < 5) {
                    jointAngles[idx] = data.substring(start, i).toFloat();
                    idx++;
                }
                start = i + 1;
            }
        }

        // Map góc khớp → PWM servo (tùy range từng servo)
        for (int i = 0; i < 5; i++) {
            int pwm = map(jointAngles[i], -90, 90, 0, 180);
            pwm = constrain(pwm, 0, 180);
            servos[i].write(pwm);
        }
    }
}
```

#### Cách 2: WiFi TCP (nếu ESP32 không nối dây với PC)

**Phía Python:**

```python
import socket

esp32_ip = "192.168.1.100"   # IP của ESP32 trên mạng WiFi
esp32_port = 8080
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.connect((esp32_ip, esp32_port))

# Gửi joints mỗi frame
command = f"{action[0]:.1f},{action[1]:.1f},{action[2]:.1f},{action[3]:.1f},{action[4]:.1f}\n"
sock.send(command.encode())
```

**Phía ESP32-S3:**

```cpp
#include <WiFi.h>
#include <ESP32Servo.h>

const char* ssid = "YOUR_WIFI";
const char* password = "YOUR_PASSWORD";
WiFiServer server(8080);
Servo servos[5];
int servoPins[5] = {13, 12, 14, 27, 26};

void setup() {
    Serial.begin(115200);
    WiFi.begin(ssid, password);
    while (WiFi.status() != WL_CONNECTED) delay(500);
    Serial.println(WiFi.localIP());
    server.begin();
    for (int i = 0; i < 5; i++) servos[i].attach(servoPins[i]);
}

void loop() {
    WiFiClient client = server.available();
    if (client) {
        while (client.connected()) {
            if (client.available()) {
                String data = client.readStringUntil('\n');
                parseAndMove(data);  // Giống phần Serial ở trên
            }
        }
    }
}
```

### Bước 4: Deploy lên Raspberry Pi 5 (standalone, không cần PC)

```bash
# Trên Pi5: cài dependencies
pip install opencv-python onnxruntime ultralytics numpy pyserial

# Copy files cần thiết từ PC sang Pi5
scp checkpoints/action_ai.onnx pi@<pi5_ip>:/home/pi/cam_ai/checkpoints/
scp run_model.py model.py config.py pi@<pi5_ip>:/home/pi/cam_ai/
scp processed_data/norm_params.json pi@<pi5_ip>:/home/pi/cam_ai/processed_data/
scp yolo_finetune/yolo_custom.pt pi@<pi5_ip>:/home/pi/cam_ai/yolo_finetune/

# Chạy trên Pi5
cd /home/pi/cam_ai
python run_model.py --webcam
```

**Lưu ý Pi5:**
- Dùng `onnxruntime` (CPU) — không cần GPU
- FPS ~5-10 (đủ cho pick-and-place vì robot di chuyển chậm)
- Camera: USB webcam hoặc Pi Camera Module 3

### Bước 5: Calibration khi chạy Robot thật

#### 5a. Map góc khớp → servo PWM
Mỗi servo có range PWM khác nhau, cần calibrate:
```cpp
// Ví dụ: J0 range thực [-51°, 72°] → Servo range [0, 180]
int pwm_j0 = map(jointAngles[0], -51, 72, 10, 170);  // buffer 10° hai đầu
```

#### 5b. Deadzone filter (chống rung servo)
```cpp
// Chỉ di chuyển servo nếu thay đổi > 2°
if (abs(newAngle - currentAngle) > 2.0) {
    servos[i].write(newPWM);
    currentAngle = newAngle;
}
```

#### 5c. Smooth movement (chuyển động mượt)
```cpp
// Thay vì nhảy thẳng đến target, di chuyển dần 30% mỗi bước
currentAngle += (targetAngle - currentAngle) * 0.3;
servos[i].write(angleToSPWM(currentAngle));
```

#### 5d. Safety limits (BẮT BUỘC)
```cpp
// LUÔN giới hạn range để tránh hư servo/arm
float JOINT_MIN[5] = {-51, -4, -69, -90, 0};
float JOINT_MAX[5] = {72, 90, 65, 21, 50};

jointAngles[i] = constrain(jointAngles[i], JOINT_MIN[i], JOINT_MAX[i]);
```

### Protocol giao tiếp tóm tắt

```
PC/Pi5 ──Serial 115200 baud──→ ESP32-S3 ──PWM──→ 5 Servo Motors

Data format:  "J0,J1,J2,J3,J4\n"
Ví dụ:        "15.3,45.0,-12.8,5.2,30.0\n"
Tần suất:     ~10-30 Hz (tùy FPS camera)
Đơn vị:       Degrees (góc độ thực, đã denormalize)
```

### Checklist trước khi chạy Robot thật

- [ ] `python export_onnx.py` thành công
- [ ] Test trên video — `python run_model.py --video ... --no-display` output hợp lý
- [ ] Test webcam — `python run_model.py --webcam` YOLO detect đúng, joints phản hồi đúng hướng
- [ ] Serial/WiFi — ESP32 nhận data OK (kiểm tra bằng Serial Monitor)
- [ ] Servo calibrated — map đúng range cho từng khớp
- [ ] Safety limits ON — servo không vượt quá range cho phép
- [ ] Deadzone filter ON — tránh rung servo khi idle
- [ ] Power supply — servo dùng nguồn riêng 5-6V (KHÔNG lấy từ ESP32!)
- [ ] Test tay không (không gắn tải) — kiểm tra chuyển động
- [ ] Test với vật nhẹ trước — trước khi gắp vật nặng/quý

## Troubleshooting

### "YOLO không detect vật thể"
→ Giảm confidence: `python deploy_live.py --confidence 0.2`
→ Kiểm tra ánh sáng — camera cần đủ sáng, tránh ngược sáng

### "Góc khớp nhảy lung tung"
→ Bật smoothing (mặc định đã bật, 5-frame buffer)
→ Tăng deadzone trên ESP32 từ 2° lên 5°
→ Kiểm tra YOLO có detect ổn định không

### "Model ONNX không load được"
→ Kiểm tra export: `python export_onnx.py`
→ Cài đúng onnxruntime: `pip install onnxruntime`

### "Serial không kết nối ESP32"
→ Kiểm tra COM port: Device Manager → Ports (COM & LPT)
→ Đúng baudrate: 115200
→ Cài pyserial: `pip install pyserial`
→ Đóng Serial Monitor trước khi chạy Python (chỉ 1 program mở cùng lúc)

### "FPS quá thấp trên Pi5"
→ Giảm resolution camera xuống 320×240
→ Tăng YOLO confidence lên 0.5 (ít detection → nhanh hơn)
→ Dùng ONNX Runtime với XNNPACK backend (tối ưu ARM)

## Tham khảo

- [MobileNetV3 Paper](https://arxiv.org/abs/1905.02244)
- [SE-Net Paper](https://arxiv.org/abs/1709.01507)
- [YOLOv8 (Ultralytics)](https://github.com/ultralytics/ultralytics)
- [SWA Paper](https://arxiv.org/abs/1803.05407)
- [PyTorch Docs](https://pytorch.org/docs/)
- [ESP32Servo Library](https://github.com/madhephaestus/ESP32Servo)

---

**Version:** 3.0 (Dual-Stream + SE + SWA)  
**Last Updated:** 2026-04-10  
**Status:** Training — Best MAE ~1.5% (~1.55°/joint)
