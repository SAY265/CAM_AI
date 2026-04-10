"""
Cải thiện YOLO: Trích thêm frames + auto-label bằng model hiện tại + retrain.

Pipeline:
1. Trích 15 frame/episode (thay vì 6) → ~720 ảnh
2. Dùng yolo_custom.pt auto-label ảnh mới (conf >= 0.3)
3. Merge labels cũ + mới
4. Retrain với nhiều data + epochs hơn

Sử dụng:
    python yolo_finetune/improve_yolo.py
    python yolo_finetune/improve_yolo.py --epochs 100 --extract-only
    python yolo_finetune/improve_yolo.py --skip-extract
"""
import os
import cv2
import glob
import random
import shutil
import argparse
import numpy as np

SOURCE_DIR = "dataset"
IMAGES_DIR = "yolo_finetune/images"
LABELS_DIR = "yolo_finetune/labels"
CUSTOM_YOLO = "yolo_finetune/yolo_custom.pt"


def extract_more_frames(frames_per_episode=15):
    """Trích xuất nhiều frame hơn từ mỗi episode."""
    os.makedirs(IMAGES_DIR, exist_ok=True)
    
    existing = set(os.listdir(IMAGES_DIR))
    mp4_files = sorted(glob.glob(os.path.join(SOURCE_DIR, "*.mp4")))
    print(f"[*] {len(mp4_files)} videos, extracting {frames_per_episode} frames/episode")
    
    new_count = 0
    for mp4_path in mp4_files:
        episode_name = os.path.splitext(os.path.basename(mp4_path))[0]
        cap = cv2.VideoCapture(mp4_path)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if frame_count < 10:
            cap.release()
            continue
        
        # Phân bố đều + random
        step = frame_count / frames_per_episode
        indices = [int(i * step) for i in range(frames_per_episode)]
        # Thêm random jitter
        jittered = []
        for idx in indices:
            jitter = random.randint(-2, 2)
            new_idx = max(0, min(frame_count - 1, idx + jitter))
            jittered.append(new_idx)
        indices = sorted(set(jittered))
        
        for idx in indices:
            fname = f"{episode_name}_f{idx:04d}.jpg"
            if fname in existing:
                continue
            
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                continue
            
            cv2.imwrite(os.path.join(IMAGES_DIR, fname), frame)
            existing.add(fname)
            new_count += 1
        
        cap.release()
    
    total = len([f for f in os.listdir(IMAGES_DIR) if f.endswith('.jpg')])
    print(f"[+] Thêm {new_count} ảnh mới → Tổng: {total} ảnh")
    return new_count


def auto_label_with_custom_yolo(conf_threshold=0.3):
    """Dùng custom YOLO hiện tại auto-label ảnh chưa có label."""
    from ultralytics import YOLO
    
    if not os.path.exists(CUSTOM_YOLO):
        print(f"[!] Không tìm thấy {CUSTOM_YOLO}")
        return 0
    
    model = YOLO(CUSTOM_YOLO)
    os.makedirs(LABELS_DIR, exist_ok=True)
    
    # Tìm ảnh chưa có label
    all_images = sorted(glob.glob(os.path.join(IMAGES_DIR, "*.jpg")))
    unlabeled = []
    for img_path in all_images:
        base = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(LABELS_DIR, base + ".txt")
        if not os.path.exists(label_path):
            unlabeled.append(img_path)
    
    if not unlabeled:
        print("[*] Tất cả ảnh đã có label.")
        return 0
    
    print(f"[*] Auto-labeling {len(unlabeled)} ảnh (conf >= {conf_threshold})...")
    
    labeled = 0
    skipped = 0
    
    for img_path in unlabeled:
        results = model(img_path, conf=conf_threshold, verbose=False)
        
        if len(results[0].boxes) == 0:
            skipped += 1
            continue
        
        # Lấy detection có confidence cao nhất
        boxes = results[0].boxes
        best_idx = boxes.conf.argmax().item()
        best_conf = boxes.conf[best_idx].item()
        best_box = boxes.xywhn[best_idx]  # normalized xywh
        
        cx, cy, w, h = best_box.tolist()
        
        # Lưu label YOLO format
        base = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(LABELS_DIR, base + ".txt")
        with open(label_path, 'w') as f:
            f.write(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
        
        labeled += 1
    
    print(f"[+] Auto-labeled: {labeled}, Skipped (no detection): {skipped}")
    return labeled


def count_labels():
    """Đếm số labels hiện có."""
    labels = glob.glob(os.path.join(LABELS_DIR, "*.txt"))
    return len(labels)


def retrain_yolo(epochs=100, batch_size=16, freeze_backbone=10):
    """Retrain YOLO với nhiều data hơn."""
    from ultralytics import YOLO
    
    base_dir = "yolo_finetune"
    images_dir = os.path.join(base_dir, "images")
    labels_dir = os.path.join(base_dir, "labels")
    
    # Tìm labeled images
    labeled_images = []
    for img_path in sorted(glob.glob(os.path.join(images_dir, "*.jpg"))):
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(labels_dir, base_name + ".txt")
        if os.path.exists(label_path):
            labeled_images.append((img_path, label_path))
    
    if len(labeled_images) < 20:
        print(f"[!] Chỉ có {len(labeled_images)} ảnh labeled. Quá ít!")
        return
    
    print(f"[*] {len(labeled_images)} ảnh labeled")
    
    # Split train/val (85/15 cho nhiều data hơn)
    random.seed(42)
    random.shuffle(labeled_images)
    split_idx = int(len(labeled_images) * 0.85)
    train_data = labeled_images[:split_idx]
    val_data = labeled_images[split_idx:]
    
    # Xóa thư mục cũ và tạo mới
    for split_name in ["train", "val"]:
        img_dir = os.path.join(base_dir, split_name, "images")
        lbl_dir = os.path.join(base_dir, split_name, "labels")
        if os.path.exists(os.path.join(base_dir, split_name)):
            shutil.rmtree(os.path.join(base_dir, split_name))
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
    
    for split_name, data in [("train", train_data), ("val", val_data)]:
        img_dir = os.path.join(base_dir, split_name, "images")
        lbl_dir = os.path.join(base_dir, split_name, "labels")
        for img_path, lbl_path in data:
            shutil.copy2(img_path, img_dir)
            shutil.copy2(lbl_path, lbl_dir)
    
    print(f"[*] Train: {len(train_data)}, Val: {len(val_data)}")
    
    # Dataset YAML
    yaml_path = os.path.join(base_dir, "dataset.yaml")
    abs_path = os.path.abspath(base_dir).replace("\\", "/")
    with open(yaml_path, 'w') as f:
        f.write(f"path: {abs_path}\n")
        f.write("train: train/images\n")
        f.write("val: val/images\n\n")
        f.write("nc: 1\n")
        f.write("names: ['target_object']\n")
    
    # Train từ pretrained COCO (không từ custom cũ để tránh bias)
    print(f"\n[*] Training YOLOv8n: {epochs} epochs, batch={batch_size}")
    print(f"[*] Freeze backbone: {freeze_backbone} layers")
    model = YOLO("yolov8n.pt")
    
    results = model.train(
        data=yaml_path,
        epochs=epochs,
        batch=batch_size,
        imgsz=640,
        device=0,
        project=os.path.join(base_dir, "runs"),
        name="finetune_v2",
        exist_ok=True,
        pretrained=True,
        freeze=freeze_backbone,
        # Augmentation mạnh hơn
        hsv_h=0.02,
        hsv_s=0.5,
        hsv_v=0.5,
        degrees=5.0,
        translate=0.15,
        scale=0.6,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.1,
        erasing=0.3,
        # Optimization
        lr0=0.01,
        lrf=0.01,
        warmup_epochs=5,
        cos_lr=True,
        patience=30,
        workers=0,
        verbose=True,
    )
    
    # Copy best model
    best_path = os.path.join(base_dir, "runs", "finetune_v2", "weights", "best.pt")
    # Also check ultralytics save_dir
    alt_path = os.path.join("runs", "detect", base_dir, "runs", "finetune_v2", "weights", "best.pt")
    
    for path in [best_path, alt_path]:
        if os.path.exists(path):
            dest = os.path.join(base_dir, "yolo_custom.pt")
            shutil.copy2(path, dest)
            print(f"\n[*] Best model saved: {dest}")
            print(f"[*] Test: python inference_video.py --video dataset/episode_xxx.mp4 --yolo {dest}")
            return results
    
    # Search for best.pt recursively
    for root, dirs, files in os.walk("runs"):
        if "best.pt" in files and "finetune_v2" in root:
            src = os.path.join(root, "best.pt")
            dest = os.path.join(base_dir, "yolo_custom.pt")
            shutil.copy2(src, dest)
            print(f"\n[*] Best model saved: {dest} (from {src})")
            return results
    
    print("[!] Không tìm thấy best.pt!")
    return results


def main():
    parser = argparse.ArgumentParser(description="Cải thiện YOLO detection")
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--frames-per-episode', type=int, default=15)
    parser.add_argument('--conf', type=float, default=0.3, help='Auto-label confidence threshold')
    parser.add_argument('--freeze', type=int, default=10, help='Freeze N backbone layers')
    parser.add_argument('--extract-only', action='store_true')
    parser.add_argument('--skip-extract', action='store_true')
    args = parser.parse_args()
    
    print("=" * 50)
    print("  YOLO IMPROVEMENT PIPELINE")
    print("=" * 50)
    
    # Step 1: Extract frames
    if not args.skip_extract:
        print(f"\n--- Step 1: Extract {args.frames_per_episode} frames/episode ---")
        extract_more_frames(args.frames_per_episode)
    
    # Step 2: Auto-label
    print(f"\n--- Step 2: Auto-label mới (conf >= {args.conf}) ---")
    print(f"[*] Labels trước: {count_labels()}")
    auto_label_with_custom_yolo(conf_threshold=args.conf)
    print(f"[*] Labels sau: {count_labels()}")
    
    if args.extract_only:
        print("\n[*] --extract-only: Dừng ở đây.")
        return
    
    # Step 3: Retrain
    print(f"\n--- Step 3: Retrain ({args.epochs} epochs) ---")
    retrain_yolo(epochs=args.epochs, batch_size=args.batch, freeze_backbone=args.freeze)
    
    print("\n" + "=" * 50)
    print("  DONE!")
    print("=" * 50)


if __name__ == "__main__":
    main()
