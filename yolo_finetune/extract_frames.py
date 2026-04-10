"""
Bước 1: Trích xuất ảnh đa dạng từ video để label cho YOLO fine-tune.
Lấy ~5 frame/episode (đầu, giữa, cuối) → ~240 ảnh từ 48 episodes.

Sử dụng:
    python yolo_finetune/extract_frames.py
"""
import os
import cv2
import glob
import random

SOURCE_DIR = "dataset"
OUTPUT_DIR = "yolo_finetune/images"


def extract_frames():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    mp4_files = sorted(glob.glob(os.path.join(SOURCE_DIR, "*.mp4")))
    print(f"[*] Tìm thấy {len(mp4_files)} video")

    total = 0
    for mp4_path in mp4_files:
        episode_name = os.path.splitext(os.path.basename(mp4_path))[0]
        cap = cv2.VideoCapture(mp4_path)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if frame_count < 5:
            cap.release()
            continue

        # Lấy 5 frame phân bố đều: đầu, 25%, giữa, 75%, cuối
        indices = [
            0,
            frame_count // 4,
            frame_count // 2,
            3 * frame_count // 4,
            frame_count - 1,
        ]
        # Thêm 1 frame random
        rand_idx = random.randint(1, frame_count - 2)
        if rand_idx not in indices:
            indices.append(rand_idx)

        indices = sorted(set(indices))

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                continue

            fname = f"{episode_name}_f{idx:04d}.jpg"
            fpath = os.path.join(OUTPUT_DIR, fname)
            cv2.imwrite(fpath, frame)
            total += 1

        cap.release()

    print(f"[*] Đã trích xuất {total} ảnh vào {OUTPUT_DIR}/")
    print(f"[*] Tiếp theo: chạy 'python yolo_finetune/label_tool.py' để label")


if __name__ == "__main__":
    extract_frames()
