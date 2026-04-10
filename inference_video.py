"""
Inference Video - YOLO + Regression trên video file
Pipeline: Video → YOLOv8 detect → crop → Regression → 5 joint values

Sử dụng:
    python inference_video.py --video path/to/video.mp4
    python inference_video.py --video video.mp4 --output output.mp4
"""

import cv2
import json
import numpy as np
import os
import argparse
import time
from collections import deque
from yolo_detector import ObjectDetector, crop_center_fallback


def load_norm_params(path="processed_data/norm_params.json"):
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return None


def denormalize_action(normalized, mins, maxs):
    result = []
    for i in range(len(normalized)):
        range_val = maxs[i] - mins[i]
        result.append((normalized[i] + 1.0) / 2.0 * range_val + mins[i])
    return result


def preprocess_crop(crop):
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


def inference_on_video(video_path, model_path="checkpoints/action_ai.onnx",
                       yolo_path="yolov8n.pt", output_path=None, confidence=0.4):
    if not os.path.exists(video_path):
        print(f"[!] Video không tồn tại: {video_path}")
        return
    if not os.path.exists(model_path):
        print(f"[!] Model không tồn tại: {model_path}")
        return

    # Load components
    norm_params = load_norm_params()
    mins = norm_params["mins"] if norm_params else None
    maxs = norm_params["maxs"] if norm_params else None

    detector = ObjectDetector(yolo_path, confidence=confidence)

    import onnxruntime as ort
    ort_session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    image_input = ort_session.get_inputs()[0].name   # crop
    ctx_input = ort_session.get_inputs()[1].name     # context
    bbox_input = ort_session.get_inputs()[2].name    # bbox

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[!] Cannot open video: {video_path}")
        return

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[*] Video: {frame_count} frames, {fps:.1f} FPS, {width}x{height}")

    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        if writer.isOpened():
            print(f"[*] Output: {output_path}")
        else:
            writer = None

    action_buffer = deque(maxlen=5)
    frame_idx = 0
    predictions_log = []

    print("[*] Running inference... Press 'q' to stop\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        start_t = time.time()
        h, w = frame.shape[:2]

        # YOLO detection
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

        # Regression
        img_tensor = preprocess_crop(crop)
        ctx_tensor = preprocess_context(frame)
        outputs = ort_session.run(None, {image_input: img_tensor, ctx_input: ctx_tensor, bbox_input: bbox})
        raw_output = outputs[0][0]

        action_buffer.append(raw_output)
        smoothed = np.mean(action_buffer, axis=0) if len(action_buffer) > 1 else raw_output

        if norm_params:
            action_display = denormalize_action(smoothed, mins, maxs)
        else:
            action_display = smoothed.tolist()

        inference_time = (time.time() - start_t) * 1000

        predictions_log.append({
            'frame': frame_idx,
            'actions': action_display,
            'detected': detected,
            'inference_ms': inference_time
        })

        # Draw
        if detected:
            frame = detector.draw_detections(frame, [best], target_only=False)

        overlay = frame.copy()
        cv2.rectangle(overlay, (5, 5), (350, 200), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

        cv2.putText(frame, f"Frame: {frame_idx}/{frame_count}", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, f"Inference: {inference_time:.1f}ms", (15, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        status = f"TARGET: {best['class_name']}" if detected else "NO OBJECT"
        color = (0, 255, 0) if detected else (0, 0, 255)
        cv2.putText(frame, status, (15, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        for i, val in enumerate(action_display):
            cv2.putText(frame, f"J{i}: {val:.1f}", (15, 110 + i*22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

        cv2.imshow("YOLO + AI Inference", frame)
        if writer:
            writer.write(frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        if frame_idx % 30 == 0:
            print(f"  [{frame_idx:4d}/{frame_count:4d}] {inference_time:.1f}ms")

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    detected_count = sum(1 for p in predictions_log if p['detected'])
    print(f"\n[*] Done! {frame_idx} frames, {detected_count} detected ({detected_count/max(frame_idx,1)*100:.1f}%)")
    print(f"    Avg inference: {np.mean([p['inference_ms'] for p in predictions_log]):.1f}ms")

    log_path = output_path.replace('.mp4', '_predictions.json') if output_path else 'predictions.json'
    with open(log_path, 'w') as f:
        json.dump(predictions_log, f, indent=2)
    print(f"    Log: {log_path}")


def main():
    parser = argparse.ArgumentParser(description="YOLO + Regression inference on video")
    parser.add_argument('--video', type=str, required=True)
    parser.add_argument('--model', type=str, default='checkpoints/action_ai.onnx')
    parser.add_argument('--yolo', type=str, default='yolov8n.pt')
    parser.add_argument('--output', type=str, default=None)
    parser.add_argument('--confidence', type=float, default=0.4)
    args = parser.parse_args()
    inference_on_video(args.video, args.model, args.yolo, args.output, args.confidence)


if __name__ == "__main__":
    main()
