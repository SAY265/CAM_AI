"""
YOLOv8 Object Detector - Phát hiện vật thể để crop ROI cho regression model.
Dùng pretrained YOLOv8n (nano - nhanh, phù hợp GTX 1650 & Pi5).

COCO classes phổ biến cho pick-and-place:
  - Một số class liên quan: book(73), cell phone(67), bottle(39), cup(41)...
  - Nếu vật thể custom → cần fine-tune YOLO riêng

Pipeline:
  Camera frame → YOLO detect → crop ROI → Regression model → 5 joint angles
"""

import cv2
import numpy as np
from ultralytics import YOLO

# COCO classes thường gặp trong pick-and-place
# Có thể mở rộng hoặc thay đổi tùy vật thể thực tế
DEFAULT_TARGET_CLASSES = [
    24,  # backpack
    25,  # umbrella
    26,  # handbag
    28,  # suitcase
    39,  # bottle
    41,  # cup
    42,  # fork
    43,  # knife
    44,  # spoon
    45,  # bowl
    46,  # banana
    47,  # apple
    48,  # sandwich
    49,  # orange
    56,  # chair
    67,  # cell phone
    73,  # book
    74,  # clock
    76,  # scissors
]


class ObjectDetector:
    """
    Wrapper YOLOv8 cho pick-and-place:
    - Detect vật thể trong frame
    - Crop ROI (vùng chứa vật thể) với padding
    - Trả về ảnh crop + thông tin detection
    """

    def __init__(self, model_path="yolov8n.pt", confidence=0.4, target_classes=None):
        """
        Args:
            model_path: Đường dẫn YOLOv8 weights (tự download nếu chưa có)
            confidence: Ngưỡng tin cậy tối thiểu (0-1)
            target_classes: Danh sách COCO class IDs cần detect (None = tất cả)
        """
        print(f"[*] Loading YOLOv8 from {model_path}...")
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.target_classes = target_classes or DEFAULT_TARGET_CLASSES

    def detect(self, frame):
        """
        Detect vật thể trong frame.

        Returns:
            list of dict: [{
                'bbox': (x1, y1, x2, y2),
                'confidence': float,
                'class_id': int,
                'class_name': str,
                'center': (cx, cy)
            }]
        """
        results = self.model(frame, conf=self.confidence, verbose=False)
        detections = []

        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                class_name = self.model.names[cls_id]

                detections.append({
                    'bbox': (x1, y1, x2, y2),
                    'confidence': conf,
                    'class_id': cls_id,
                    'class_name': class_name,
                    'center': (cx, cy)
                })

        # Sắp xếp theo confidence giảm dần
        detections.sort(key=lambda d: d['confidence'], reverse=True)
        return detections

    def detect_target(self, frame):
        """
        Detect chỉ vật thể mục tiêu (trong target_classes).
        Trả về detection có confidence cao nhất hoặc None.
        """
        all_dets = self.detect(frame)
        targets = [d for d in all_dets if d['class_id'] in self.target_classes]
        return targets[0] if targets else None

    def detect_any(self, frame):
        """
        Detect vật thể bất kỳ (không lọc class).
        Trả về detection có confidence cao nhất hoặc None.
        """
        all_dets = self.detect(frame)
        return all_dets[0] if all_dets else None

    def crop_roi(self, frame, detection, padding=0.2, output_size=224):
        """
        Crop vùng ROI xung quanh vật thể detected.
        Thêm padding để model regression có context xung quanh.

        Args:
            frame: Ảnh gốc BGR
            detection: Dict từ detect()
            padding: Phần mở rộng bbox (0.2 = 20% mỗi chiều)
            output_size: Kích thước ảnh crop output

        Returns:
            cropped: Ảnh crop đã resize (output_size x output_size)
        """
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = detection['bbox']

        # Thêm padding
        bw = x2 - x1
        bh = y2 - y1
        pad_x = int(bw * padding)
        pad_y = int(bh * padding)

        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(w, x2 + pad_x)
        y2 = min(h, y2 + pad_y)

        # Crop và resize
        cropped = frame[y1:y2, x1:x2]
        if cropped.size == 0:
            # Fallback: trả về ảnh gốc resize
            cropped = frame
        cropped = cv2.resize(cropped, (output_size, output_size))
        return cropped

    def draw_detections(self, frame, detections, target_only=True):
        """Vẽ bounding boxes lên frame để visualization"""
        vis = frame.copy()
        for det in detections:
            if target_only and det['class_id'] not in self.target_classes:
                continue
            x1, y1, x2, y2 = det['bbox']
            conf = det['confidence']
            name = det['class_name']
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{name} {conf:.2f}"
            cv2.putText(vis, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        return vis


def crop_center_fallback(frame, output_size=224):
    """
    Fallback khi YOLO không detect được vật thể:
    Crop vùng trung tâm của frame (giả định vật thể ở giữa).
    """
    h, w = frame.shape[:2]
    # Crop hình vuông ở giữa
    size = min(h, w)
    y1 = (h - size) // 2
    x1 = (w - size) // 2
    cropped = frame[y1:y1+size, x1:x1+size]
    cropped = cv2.resize(cropped, (output_size, output_size))
    return cropped


if __name__ == "__main__":
    print("[*] Test YOLOv8 detector...")
    detector = ObjectDetector("yolov8n.pt", confidence=0.3)

    # Test với webcam 1 frame
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    cap.release()

    if ret:
        dets = detector.detect(frame)
        print(f"[*] Detected {len(dets)} objects:")
        for d in dets:
            print(f"    {d['class_name']} ({d['confidence']:.2f}) at {d['bbox']}")

        target = detector.detect_target(frame)
        if target:
            crop = detector.crop_roi(frame, target)
            print(f"[*] Target found: {target['class_name']} → crop shape: {crop.shape}")
        else:
            print("[*] No target object found, using center crop fallback")
            crop = crop_center_fallback(frame)
            print(f"    Fallback crop shape: {crop.shape}")
    else:
        print("[!] Cannot open webcam")

    print("[*] Done!")
