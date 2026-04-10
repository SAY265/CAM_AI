"""
Deploy Dual-Stream YOLO + Regression với Intel RealSense.
Pipeline: RealSense → YOLOv8 detect → crop + context + bbox → Regression → 5 joint values
"""

import cv2
import json
import numpy as np
import onnxruntime as ort
import time
import argparse
from collections import deque
from yolo_detector import ObjectDetector, crop_center_fallback

try:
    import pyrealsense2 as rs
except ImportError:
    print("[!] Không tìm thấy thư viện pyrealsense2. Vui lòng cài đặt: pip install pyrealsense2")
    exit(1)


def load_norm_params(path="processed_data/norm_params.json"):
    with open(path, 'r') as f:
        return json.load(f)


def denormalize_action(normalized, mins, maxs):
    result = []
    for i in range(len(normalized)):
        range_val = maxs[i] - mins[i]
        result.append((normalized[i] + 1.0) / 2.0 * range_val + mins[i])
    return result


def preprocess_crop(crop):
    """Preprocess crop image → (1, 3, 224, 224)"""
    img = cv2.resize(crop, (224, 224))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    img = np.transpose(img, (2, 0, 1))
    return np.expand_dims(img, axis=0).astype(np.float32)


def preprocess_context(frame):
    """Preprocess full frame as context → (1, 3, 128, 128)"""
    img = cv2.resize(frame, (128, 128))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    img = np.transpose(img, (2, 0, 1))
    return np.expand_dims(img, axis=0).astype(np.float32)


def deploy_realsense(onnx_path="checkpoints/action_ai.onnx", yolo_path="yolov8n.pt",
                     confidence=0.4, use_smoothing=True):
    """
    Real-time pick-and-place inference bằng Intel RealSense.
    RealSense → YOLO detect → crop + context + bbox → Regression → 5 joint values.
    """
    norm_params = load_norm_params()
    mins, maxs = norm_params["mins"], norm_params["maxs"]

    # Load YOLO detector
    detector = ObjectDetector(yolo_path, confidence=confidence)

    # Load ONNX regression model (3 inputs: crop, context, bbox)
    print(f"[*] Loading ONNX model: {onnx_path}")
    try:
        ort_session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    except Exception as e:
        print(f"[!] Cannot load ONNX model: {e}")
        return

    image_input = ort_session.get_inputs()[0].name  # crop
    ctx_input = ort_session.get_inputs()[1].name    # context
    bbox_input = ort_session.get_inputs()[2].name   # bbox

    # Smoothing buffer
    action_buffer = deque(maxlen=5)

    print("[*] Đang kích hoạt kết nối Camera RealSense...")

    # --- Cấu hình RealSense ---
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

    try:
        pipeline.start(config)
        print("[*] Sẵn sàng điều khiển. Bấm 'q' để thoát.")
    except Exception as e:
        print(f"[!] Lỗi kết nối Camera RealSense: {e}")
        return

    try:
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()

            if not color_frame:
                continue

            frame = np.asanyarray(color_frame.get_data())
            start_t = time.time()
            h, w = frame.shape[:2]

            # YOLO detection (exclude person class=0)
            all_dets = detector.detect(frame)
            obj_dets = [d for d in all_dets if d['class_id'] != 0]

            if obj_dets:
                best = min(obj_dets, key=lambda d:
                           (d['center'][0] - w/2)**2 + (d['center'][1] - h/2)**2)
                crop = detector.crop_roi(frame, best, padding=0.2)
                x1, y1, x2, y2 = best['bbox']
                bbox = np.array([[(x1+x2)/2/w, (y1+y2)/2/h, (x2-x1)/w, (y2-y1)/h]], dtype=np.float32)
                detected = True
            else:
                crop = crop_center_fallback(frame)
                bbox = np.array([[0.5, 0.5, 0.5, 0.5]], dtype=np.float32)
                detected = False

            # Dual-stream inference: crop + context + bbox
            img_tensor = preprocess_crop(crop)
            ctx_tensor = preprocess_context(frame)
            outputs = ort_session.run(None, {image_input: img_tensor, ctx_input: ctx_tensor, bbox_input: bbox})
            raw_output = outputs[0][0]

            # Temporal smoothing
            action_buffer.append(raw_output)
            if use_smoothing and len(action_buffer) > 1:
                smoothed = np.mean(action_buffer, axis=0)
            else:
                smoothed = raw_output

            # Denormalize → actual joint values
            action = denormalize_action(smoothed, mins, maxs)

            latency = (time.time() - start_t) * 1000
            fps = 1000.0 / latency if latency > 0 else 0

            # === DRAW ===
            if detected:
                frame = detector.draw_detections(frame, [best], target_only=False)

            cv2.putText(frame, f"RealSense FPS: {fps:.1f} ({latency:.0f}ms)", (10, 30),
                         cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            status = f"TARGET: {best['class_name']} ({best['confidence']:.2f})" if detected else "NO OBJECT"
            color = (0, 255, 0) if detected else (0, 0, 255)
            cv2.putText(frame, status, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            joint_names = ["J0", "J1", "J2", "J3", "J4"]
            for i, (name, val) in enumerate(zip(joint_names, action)):
                cv2.putText(frame, f"{name}: {val:.1f}", (10, 100 + i*30),
                             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            # Serial output placeholder
            # serial_port.write(f"{action[0]},{action[1]},{action[2]},{action[3]},{action[4]}\n".encode())

            cv2.imshow("RealSense AI Pick-and-Place", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deploy Dual-Stream với Intel RealSense")
    parser.add_argument('--model', type=str, default='checkpoints/action_ai.onnx')
    parser.add_argument('--yolo', type=str, default='yolov8n.pt')
    parser.add_argument('--confidence', type=float, default=0.4)
    parser.add_argument('--no-smoothing', action='store_true')
    args = parser.parse_args()
    deploy_realsense(args.model, args.yolo, args.confidence, not args.no_smoothing)
import cv2
import numpy as np
import onnxruntime as ort
import time
try:
    import pyrealsense2 as rs
except ImportError:
    print("[!] Không tìm thấy thư viện pyrealsense2. Vui lòng cài đặt: pip install pyrealsense2")
    exit(1)

def deploy_realsense(onnx_path="checkpoints/action_ai.onnx"):
    """
    Khởi chạy nhận diện Video thời gian thực bằng camera Intel RealSense
    """
    print(f"[*] Đang tải engine ONNX Runtime ở file {onnx_path} ...")
    try:
        # Tải mô hình
        ort_session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    except Exception as e:
        print("[!] Không tìm thấy cấu trúc model hoặc lỗi Runtime. Chạy train -> export_onnx.py trước.")
        return

    # Lấy định dạng input metadata
    input_name = ort_session.get_inputs()[0].name
    
    print("[*] Đang kích hoạt kết nối Camera RealSense...")
    
    # --- Cấu hình RealSense ---
    pipeline = rs.pipeline()
    config = rs.config()
    
    # Bật luồng ảnh màu RGB (Color stream). Nếu bạn cần map Depth 3D sang không gian ảo thì cấu hình thêm rs.stream.depth ở đây
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    
    try:
        pipeline.start(config)
        print("[*] Sẵn sàng điều khiển. Bấm 'q' ở môi trường UI Video để thoát.")
    except Exception as e:
        print(f"[!] Lỗi kết nối Camera RealSense: {e}")
        return
    
    try:
        while True:
            # Thu thập khung hình từ RealSense
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            
            if not color_frame:
                continue
                
            # Chuyển dữ liệu ảnh sang mảng ma trận Numpy cho OpenCV
            frame = np.asanyarray(color_frame.get_data())
            start_t = time.time()
            
            # --- TIỀN XỬ LÝ (Preprocessing Tương Đồng Với Data Loader) ---
            # 1. Resize ảnh
            img = cv2.resize(frame, (224, 224))
            
            # 2. Chuyển Numpy BGR sang Chuẩn RGB của Neural Network
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # 3. Chuẩn hóa Numpy ImageNet
            img = img.astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            img = (img - mean) / std
            
            # 4. Neural Network yêu cầu: Channel đầu tiên: (H, W, C) -> (C, H, W)
            img = np.transpose(img, (2, 0, 1))
            
            # 5. Thêm Batch dimension: (C, H, W) -> (1, C, H, W)
            input_tensor = np.expand_dims(img, axis=0)

            # --- TÍNH TOÁN BẰNG MODEL AI (Inference) ---
            outputs = ort_session.run(None, {input_name: input_tensor})
            action_vector = outputs[0][0] 

            latency = (time.time() - start_t) * 1000
            fps = 1000.0 / latency if latency > 0 else 0
            
            # --- KẾT QUẢ IN RA MÀN HÌNH CONSOLE ---
            cv2.putText(frame, f"Realsense FPS: {fps:.1f} ({latency:.1f}ms)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            info_str = f"Hanh dong -> [0]: {action_vector[0]:.2f} | [1]: {action_vector[1]:.2f} | [2]: {action_vector[2]:.2f} | [3]: {action_vector[3]:.2f} | [4]: {action_vector[4]:.2f}"
            cv2.putText(frame, info_str, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            
            # Bạn có thể gọi code điều khiển cánh tay Robot ở đây
            # robot_arm.move(action_vector)
            
            cv2.imshow("RealSense AI Stream", frame)
            
            # Phím tắt ngắt hệ thống
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        # Đóng dòng stream của Camera an toàn
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    deploy_realsense()
