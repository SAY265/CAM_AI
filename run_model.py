"""
run_model.py — Chạy model Pick-and-Place AI (phiên bản gọn)

Sử dụng:
    # Inference trên video:
    python run_model.py --video dataset/episode_20260406_144907.mp4

    # Webcam real-time:
    python run_model.py --webcam

    # Lưu video output:
    python run_model.py --video input.mp4 --output result.mp4

Files cần có:
    checkpoints/action_ai.onnx      — Regression model (5 joint outputs)
    yolo_finetune/yolo_custom.pt    — YOLO detector (custom fine-tuned)
    processed_data/norm_params.json — Joint normalization params
"""

import cv2
import json
import numpy as np
import onnxruntime as ort
import time
import argparse
from collections import deque
from ultralytics import YOLO


# ─── Constants ───────────────────────────────────────────────────────────────
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
JOINT_NAMES   = ["Base", "Shoulder", "Elbow", "Wrist", "Gripper"]


# ─── Preprocessing ───────────────────────────────────────────────────────────
def preprocess(img_bgr, size):
    """BGR image → normalized tensor (1, 3, size, size)"""
    img = cv2.resize(img_bgr, (size, size))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    return np.expand_dims(img.transpose(2, 0, 1), 0).astype(np.float32)


def denormalize(values, mins, maxs):
    """[-1, 1] → joint angles (degrees)"""
    return [(v + 1.0) / 2.0 * (maxs[i] - mins[i]) + mins[i] for i, v in enumerate(values)]


# ─── Model ───────────────────────────────────────────────────────────────────
class RobotAI:
    def __init__(self, onnx_path, yolo_path, conf=0.35, smooth_n=5):
        # YOLO detector
        self.yolo = YOLO(yolo_path)
        self.conf = conf

        # Regression model (ONNX)
        self.sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        inputs = self.sess.get_inputs()
        self.crop_name = inputs[0].name    # (1, 3, 224, 224)
        self.ctx_name  = inputs[1].name    # (1, 3, 128, 128)
        self.bbox_name = inputs[2].name    # (1, 4)

        # Normalization params
        with open("processed_data/norm_params.json") as f:
            p = json.load(f)
        self.mins = p["mins"]
        self.maxs = p["maxs"]

        # Temporal smoothing
        self.buffer = deque(maxlen=smooth_n)

    def detect(self, frame):
        """YOLO detect → returns best bbox dict or None"""
        h, w = frame.shape[:2]
        results = self.yolo(frame, conf=self.conf, verbose=False)[0]
        if results.boxes is None or len(results.boxes) == 0:
            return None
        # Pick detection closest to frame center
        best = None
        best_dist = float('inf')
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            dist = (cx - w/2)**2 + (cy - h/2)**2
            if dist < best_dist:
                best_dist = dist
                best = {'bbox': (int(x1), int(y1), int(x2), int(y2)),
                        'cx': cx, 'cy': cy, 'conf': float(box.conf[0])}
        return best

    def crop_roi(self, frame, det, pad=0.2):
        """Crop ROI với padding từ detection"""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = det['bbox']
        bw, bh = x2 - x1, y2 - y1
        px, py = int(bw * pad), int(bh * pad)
        x1c = max(0, x1 - px)
        y1c = max(0, y1 - py)
        x2c = min(w, x2 + px)
        y2c = min(h, y2 + py)
        return frame[y1c:y2c, x1c:x2c]

    def infer(self, frame):
        """
        Frame → 5 joint angles (degrees)
        Returns: (joints, detected, inference_ms)
        """
        h, w = frame.shape[:2]
        t0 = time.time()

        det = self.detect(frame)
        if det:
            crop = self.crop_roi(frame, det)
            x1, y1, x2, y2 = det['bbox']
            bbox = np.array([[det['cx']/w, det['cy']/h,
                               (x2-x1)/w, (y2-y1)/h]], dtype=np.float32)
            detected = True
        else:
            # Fallback: dùng center crop khi không detect được
            s = min(h, w)
            cy, cx = h//2, w//2
            crop = frame[cy-s//4:cy+s//4, cx-s//4:cx+s//4]
            bbox = np.array([[0.5, 0.5, 0.5, 0.5]], dtype=np.float32)
            detected = False

        crop_t = preprocess(crop, 224)
        ctx_t   = preprocess(frame, 128)

        raw = self.sess.run(None, {
            self.crop_name: crop_t,
            self.ctx_name:  ctx_t,
            self.bbox_name: bbox
        })[0][0]

        self.buffer.append(raw)
        smoothed = np.mean(self.buffer, axis=0)
        joints = denormalize(smoothed, self.mins, self.maxs)

        ms = (time.time() - t0) * 1000
        return joints, detected, det, ms


# ─── Drawing ─────────────────────────────────────────────────────────────────
def draw_overlay(frame, joints, detected, det, ms, frame_idx=None, total=None):
    h, w = frame.shape[:2]

    # Semi-transparent panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (5, 5), (280, 210), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)

    # Header
    frame_txt = f"Frame {frame_idx}/{total}" if frame_idx else ""
    cv2.putText(frame, frame_txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    cv2.putText(frame, f"{ms:.1f}ms", (210, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    # Detection status
    status_color = (0, 255, 80) if detected else (0, 80, 255)
    status_txt   = "DETECTED" if detected else "NOT FOUND"
    cv2.putText(frame, status_txt, (12, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

    # Joint values
    for i, (name, val) in enumerate(zip(JOINT_NAMES, joints)):
        cv2.putText(frame, f"J{i} {name[:4]}: {val:+.1f}°",
                    (12, 85 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 230, 80), 1)

    # Bounding box
    if detected and det:
        x1, y1, x2, y2 = det['bbox']
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 80), 2)
        conf_txt = f"{det['conf']:.2f}"
        cv2.putText(frame, conf_txt, (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 80), 1)

    return frame


# ─── Video inference ─────────────────────────────────────────────────────────
def run_video(args):
    ai = RobotAI(args.model, args.yolo, conf=args.conf)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"[!] Cannot open: {args.video}")
        return

    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps     = cap.get(cv2.CAP_PROP_FPS)
    w, h    = int(cap.get(3)), int(cap.get(4))
    print(f"[*] Video: {total} frames @ {fps:.0f}fps | {w}x{h}")

    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(args.output, fourcc, fps, (w, h))
        print(f"[*] Output: {args.output}")

    frame_idx = 0
    detected_count = 0
    ms_list = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        joints, detected, det, ms = ai.infer(frame)
        if detected:
            detected_count += 1
        ms_list.append(ms)

        frame = draw_overlay(frame, joints, detected, det, ms, frame_idx, total)

        if args.output and writer:
            writer.write(frame)
        if not args.no_display:
            cv2.imshow("Robot AI", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        if frame_idx % 30 == 0:
            print(f"  [{frame_idx:4d}/{total}] {ms:.1f}ms | detected: {detected_count}/{frame_idx} ({detected_count/frame_idx*100:.0f}%)")

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    print(f"\n[Done] {frame_idx} frames | Detected: {detected_count}/{frame_idx} ({detected_count/max(frame_idx,1)*100:.1f}%)")
    print(f"       Avg inference: {np.mean(ms_list):.1f}ms (~{1000/np.mean(ms_list):.0f}fps)")


# ─── Webcam real-time ─────────────────────────────────────────────────────────
def run_webcam(args):
    ai = RobotAI(args.model, args.yolo, conf=args.conf)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[!] Cannot open webcam")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("[*] Webcam started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        joints, detected, det, ms = ai.infer(frame)
        frame = draw_overlay(frame, joints, detected, det, ms)

        cv2.imshow("Robot AI — Live", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# ─── Entry point ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Robot Pick-and-Place AI Inference")
    parser.add_argument('--video',   type=str,  default=None,
                        help="Path to input video file")
    parser.add_argument('--webcam',  action='store_true',
                        help="Use webcam (camera index 0)")
    parser.add_argument('--model',   type=str,  default='checkpoints/action_ai.onnx',
                        help="ONNX model path (default: checkpoints/action_ai.onnx)")
    parser.add_argument('--yolo',    type=str,  default='yolo_finetune/yolo_custom.pt',
                        help="YOLO model path (default: yolo_finetune/yolo_custom.pt)")
    parser.add_argument('--conf',    type=float, default=0.35,
                        help="YOLO confidence threshold (default: 0.35)")
    parser.add_argument('--output',  type=str,  default=None,
                        help="Save output video to this path")
    parser.add_argument('--no-display', action='store_true',
                        help="Don't show GUI window (for headless/server)")
    args = parser.parse_args()

    if not args.video and not args.webcam:
        parser.print_help()
        print("\n[!] Cần chỉ định --video hoặc --webcam")
        return

    if args.video:
        run_video(args)
    else:
        run_webcam(args)


if __name__ == "__main__":
    main()
