"""
Bước 3: Fine-tune YOLOv8n trên vật thể custom.

Yêu cầu: Đã label xong bằng label_tool.py (ít nhất 50+ ảnh).

Sử dụng:
    python yolo_finetune/train_yolo.py
    python yolo_finetune/train_yolo.py --epochs 100
"""
import os
import glob
import shutil
import random
import argparse
from ultralytics import YOLO


def split_train_val(images_dir, labels_dir, val_ratio=0.2):
    """Tách train/val. Tạo thư mục train/ và val/ riêng."""
    base = os.path.dirname(images_dir)
    
    # Tìm tất cả ảnh đã có label
    labeled_images = []
    for img_path in sorted(glob.glob(os.path.join(images_dir, "*.jpg"))):
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(labels_dir, base_name + ".txt")
        if os.path.exists(label_path):
            labeled_images.append((img_path, label_path))
    
    if len(labeled_images) < 10:
        print(f"[!] Chỉ có {len(labeled_images)} ảnh đã label. Cần ít nhất 50+!")
        print(f"[!] Chạy 'python yolo_finetune/label_tool.py' để label thêm.")
        return None, None
    
    print(f"[*] {len(labeled_images)} ảnh đã label")
    
    # Shuffle & split
    random.seed(42)
    random.shuffle(labeled_images)
    split_idx = int(len(labeled_images) * (1 - val_ratio))
    train_data = labeled_images[:split_idx]
    val_data = labeled_images[split_idx:]
    
    # Tạo thư mục YOLO format
    for split_name, data in [("train", train_data), ("val", val_data)]:
        img_dir = os.path.join(base, split_name, "images")
        lbl_dir = os.path.join(base, split_name, "labels")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        
        for img_path, lbl_path in data:
            shutil.copy2(img_path, img_dir)
            shutil.copy2(lbl_path, lbl_dir)
    
    print(f"[*] Train: {len(train_data)}, Val: {len(val_data)}")
    return len(train_data), len(val_data)


def create_dataset_yaml(base_dir):
    """Tạo dataset.yaml cho YOLO training."""
    yaml_path = os.path.join(base_dir, "dataset.yaml")
    abs_path = os.path.abspath(base_dir).replace("\\", "/")
    
    content = f"""# Auto-generated YOLO dataset config
path: {abs_path}
train: train/images
val: val/images

nc: 1
names: ['target_object']
"""
    with open(yaml_path, 'w') as f:
        f.write(content)
    
    print(f"[*] Dataset config: {yaml_path}")
    return yaml_path


def train_yolo(epochs=50, batch_size=16, img_size=640):
    base_dir = "yolo_finetune"
    images_dir = os.path.join(base_dir, "images")
    labels_dir = os.path.join(base_dir, "labels")
    
    # Split train/val
    n_train, n_val = split_train_val(images_dir, labels_dir)
    if n_train is None:
        return
    
    # Tạo dataset.yaml
    yaml_path = create_dataset_yaml(base_dir)
    
    # Load pretrained YOLOv8n
    print(f"\n[*] Fine-tune YOLOv8n: {epochs} epochs, batch={batch_size}")
    model = YOLO("yolov8n.pt")
    
    # Train
    results = model.train(
        data=yaml_path,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        device=0,  # GPU
        project=os.path.join(base_dir, "runs"),
        name="finetune",
        exist_ok=True,
        pretrained=True,
        # Augmentation
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.4,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        # Optimization
        lr0=0.01,
        lrf=0.01,
        warmup_epochs=3,
        cos_lr=True,
        patience=20,
        workers=0,  # Windows compatibility
        verbose=True,
    )
    
    # Copy best model
    best_path = os.path.join(base_dir, "runs", "finetune", "weights", "best.pt")
    dest_path = os.path.join(base_dir, "yolo_custom.pt")
    if os.path.exists(best_path):
        shutil.copy2(best_path, dest_path)
        print(f"\n[*] Best model: {dest_path}")
        print(f"[*] Tiếp theo: cập nhật inference để dùng yolo_custom.pt")
    else:
        print(f"[!] Không tìm thấy best.pt")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8 trên vật thể custom")
    parser.add_argument('--epochs', type=int, default=50, help='Số epochs (default: 50)')
    parser.add_argument('--batch', type=int, default=16, help='Batch size (default: 16)')
    parser.add_argument('--imgsz', type=int, default=640, help='Image size (default: 640)')
    args = parser.parse_args()
    
    train_yolo(epochs=args.epochs, batch_size=args.batch, img_size=args.imgsz)
