import os
import json
import glob
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image

def prepare_data(source_dir="dataset", dest_dir="processed_data"):
    """
    Trích xuất từng khung hình từ các video và map với các nhãn tương ứng từ JSON.
    Chỉ thực hiện nếu thư mục processed_data chưa được tạo/có chứa dữ liệu.
    """
    if not os.path.exists(dest_dir):
        os.makedirs(dest_dir)
    
    global_labels = []
    labels_file = os.path.join(dest_dir, "global_labels.json")

    # Nếu đã map dữ liệu rồi thì bỏ qua bước này để tiết kiệm thời gian
    if os.path.exists(labels_file):
        print(f"[*] Dữ liệu đã được tiền xử lý tại '{dest_dir}'. Bỏ qua bước trích xuất.")
        return labels_file
    
    print("[*] Đang bắt đầu trích xuất khung hình từ video và đồng bộ với JSON...")
    
    json_files = glob.glob(os.path.join(source_dir, "*.json"))
    
    for json_path in json_files:
        base_name = os.path.basename(json_path)
        episode_name = os.path.splitext(base_name)[0]
        mp4_path = os.path.join(source_dir, f"{episode_name}.mp4")
        
        if not os.path.exists(mp4_path):
            print(f"[!] Cảnh báo: Không tìm thấy video {mp4_path} cho nhãn {json_path}")
            continue
            
        with open(json_path, 'r') as f:
            actions_list = json.load(f)
            
        cap = cv2.VideoCapture(mp4_path)
        frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Đảm bảo không đọc lố số lượng khung hình quy định trong JSON
            if frame_idx >= len(actions_list):
                break
                
            frame_filename = f"{episode_name}_frame_{frame_idx:04d}.jpg"
            frame_filepath = os.path.join(dest_dir, frame_filename)
            
            # Lưu ảnh
            cv2.imwrite(frame_filepath, frame)
            
            # Ghi nhận nhãn action. Lưu ý JSON format có dict "action" với keys "0", "1", "2", "3", "4"
            target_action = actions_list[frame_idx]["action"]
            action_vector = [
                target_action["0"],
                target_action["1"],
                target_action["2"],
                target_action["3"],
                target_action["4"]
            ]
            
            global_labels.append({
                "image_path": frame_filepath,
                "action": action_vector
            })
            
            frame_idx += 1
            
        cap.release()
        
    # Lưu global metadata
    with open(labels_file, "w") as f:
        json.dump(global_labels, f, indent=4)
        
    print(f"[*] Hoàn tất. Đã trích xuất {len(global_labels)} khung hình và nhãn.")
    return labels_file


def compute_norm_params(labels_file, dest_dir="processed_data"):
    """
    Tính min/max cho mỗi action output để normalize labels về [-1, 1].
    Lưu norm_params.json để dùng khi inference.
    """
    norm_path = os.path.join(dest_dir, "norm_params.json")
    if os.path.exists(norm_path):
        with open(norm_path, 'r') as f:
            return json.load(f)
    
    with open(labels_file, 'r') as f:
        data = json.load(f)
    
    actions = np.array([d["action"] for d in data], dtype=np.float32)
    mins = actions.min(axis=0).tolist()
    maxs = actions.max(axis=0).tolist()
    
    norm_params = {"mins": mins, "maxs": maxs}
    with open(norm_path, 'w') as f:
        json.dump(norm_params, f, indent=4)
    print(f"[*] Đã lưu norm_params.json: min={mins}, max={maxs}")
    return norm_params


def normalize_action(action, mins, maxs):
    """Normalize action từ [min, max] về [-1, 1]"""
    result = []
    for i in range(len(action)):
        range_val = maxs[i] - mins[i]
        if range_val == 0:
            result.append(0.0)
        else:
            result.append(2.0 * (action[i] - mins[i]) / range_val - 1.0)
    return result


def denormalize_action(normalized, mins, maxs):
    """Denormalize action từ [-1, 1] về giá trị thực"""
    result = []
    for i in range(len(normalized)):
        range_val = maxs[i] - mins[i]
        result.append((normalized[i] + 1.0) / 2.0 * range_val + mins[i])
    return result


class YoloCropDataset(Dataset):
    """
    Dual-stream dataset: crop (detail) + full frame (context) + bbox + action.
    """
    def __init__(self, yolo_data, crop_transform=None, ctx_transform=None, norm_params=None):
        self.data = yolo_data
        self.crop_transform = crop_transform
        self.ctx_transform = ctx_transform
        self.norm_params = norm_params

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # Load crop image (detail)
        crop = Image.open(item["crop_path"]).convert('RGB')
        if self.crop_transform:
            crop = self.crop_transform(crop)

        # Load full frame (context) - resized nhỏ hơn
        frame_path = item.get("frame_path", "")
        if frame_path and os.path.exists(frame_path):
            context = Image.open(frame_path).convert('RGB')
        else:
            context = crop  # fallback
        if self.ctx_transform:
            context = self.ctx_transform(context)

        # Bbox normalized [cx, cy, w, h]
        bbox = torch.tensor(item["bbox_norm"], dtype=torch.float32)

        # Action labels
        action = item["action"]
        if self.norm_params:
            action = normalize_action(action, self.norm_params["mins"], self.norm_params["maxs"])
        action = torch.tensor(action, dtype=torch.float32)

        return crop, context, bbox, action


class WrappedCropDataset(Dataset):
    """Wrapper để gán transform khác nhau cho train/val splits."""
    def __init__(self, subset, crop_transform=None, ctx_transform=None):
        self.subset = subset
        self.crop_transform = crop_transform
        self.ctx_transform = ctx_transform

    def __getitem__(self, index):
        crop, context, bbox, action = self.subset[index]
        if self.crop_transform:
            crop = self.crop_transform(crop)
        if self.ctx_transform:
            context = self.ctx_transform(context)
        return crop, context, bbox, action

    def __len__(self):
        return len(self.subset)


def prepare_yolo_crops(labels_file, dest_dir="processed_data"):
    """
    Chạy YOLOv8 trên tất cả frames, crop ROI vật thể, lưu kết quả.
    Chỉ chạy 1 lần - kết quả được cache trong yolo_labels.json.
    """
    crops_dir = os.path.join(dest_dir, "crops")
    yolo_labels_path = os.path.join(dest_dir, "yolo_labels.json")

    # Nếu đã xử lý rồi thì load cache
    if os.path.exists(yolo_labels_path):
        print(f"[*] YOLO crops đã có sẵn. Loading từ cache...")
        with open(yolo_labels_path, 'r') as f:
            return json.load(f)

    os.makedirs(crops_dir, exist_ok=True)

    # Lazy import để tránh load YOLO khi không cần
    from yolo_detector import ObjectDetector, crop_center_fallback
    from tqdm.auto import tqdm

    detector = ObjectDetector("yolov8n.pt", confidence=0.3)

    with open(labels_file, 'r') as f:
        data = json.load(f)

    yolo_data = []
    detected_count = 0

    print(f"[*] Đang chạy YOLO trên {len(data)} frames (chỉ chạy 1 lần)...")
    for i, item in enumerate(tqdm(data, desc="YOLO preprocessing")):
        frame = cv2.imread(item["image_path"])
        if frame is None:
            continue

        h, w = frame.shape[:2]

        # Detect tất cả vật thể (bỏ qua person class=0)
        all_dets = detector.detect(frame)
        obj_dets = [d for d in all_dets if d['class_id'] != 0]

        if obj_dets:
            detected_count += 1
            # Chọn vật thể gần tâm frame nhất (thường là target object)
            frame_cx, frame_cy = w / 2.0, h / 2.0
            best = min(obj_dets, key=lambda d:
                       (d['center'][0] - frame_cx)**2 + (d['center'][1] - frame_cy)**2)

            crop = detector.crop_roi(frame, best, padding=0.2, output_size=224)
            x1, y1, x2, y2 = best['bbox']
            bbox_norm = [
                (x1 + x2) / 2.0 / w,  # cx
                (y1 + y2) / 2.0 / h,   # cy
                (x2 - x1) / w,          # width
                (y2 - y1) / h            # height
            ]
            class_name = best['class_name']
        else:
            # Fallback: center crop
            crop = crop_center_fallback(frame, output_size=224)
            bbox_norm = [0.5, 0.5, 0.5, 0.5]
            class_name = "none"

        # Lưu crop
        crop_filename = os.path.basename(item["image_path"]).replace('.jpg', '_crop.jpg')
        crop_path = os.path.join(crops_dir, crop_filename)
        cv2.imwrite(crop_path, crop)

        yolo_data.append({
            "crop_path": crop_path,
            "frame_path": item["image_path"],
            "bbox_norm": bbox_norm,
            "action": item["action"],
            "detected": len(obj_dets) > 0,
            "class_name": class_name
        })

    # Lưu cache
    with open(yolo_labels_path, 'w') as f:
        json.dump(yolo_data, f, indent=2)

    rate = detected_count / len(data) * 100 if data else 0
    print(f"[*] YOLO preprocessing xong: {detected_count}/{len(data)} frames ({rate:.1f}%) có vật thể")
    return yolo_data


def get_crop_dataloaders(source_dir="dataset", dest_dir="processed_data", batch_size=32):
    """
    Pipeline đầy đủ cho hybrid YOLO + Regression:
    1. Trích xuất frames từ video
    2. Tính norm params
    3. YOLO preprocessing (crop vật thể)
    4. Tạo DataLoaders train/val
    """
    # 1. Trích xuất frames
    labels_file = prepare_data(source_dir, dest_dir)

    # 2. Norm params
    norm_params = compute_norm_params(labels_file, dest_dir)
    print(f"[*] Label normalization: min={norm_params['mins']}, max={norm_params['maxs']}")

    # 3. YOLO crop preprocessing
    yolo_data = prepare_yolo_crops(labels_file, dest_dir)

    # 4. Transforms - Crop (detail, 224x224)
    train_crop_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        transforms.RandomRotation(5),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15), ratio=(0.3, 3.3))
    ])
    eval_crop_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 4b. Transforms - Context (full frame, 128x128)
    train_ctx_tf = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    eval_ctx_tf = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 5. Split train/val
    base_dataset = YoloCropDataset(yolo_data, crop_transform=None, ctx_transform=None, norm_params=norm_params)
    total = len(base_dataset)
    train_size = int(0.8 * total)
    val_size = total - train_size

    train_ds, val_ds = random_split(
        base_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_dataset = WrappedCropDataset(train_ds, crop_transform=train_crop_tf, ctx_transform=train_ctx_tf)
    val_dataset = WrappedCropDataset(val_ds, crop_transform=eval_crop_tf, ctx_transform=eval_ctx_tf)

    # 6. DataLoaders
    is_windows = os.name == 'nt'
    nw = 0 if is_windows else 2
    pm = False if is_windows else True

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=nw, pin_memory=pm)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=nw, pin_memory=pm)

    print(f"[*] Train: {len(train_ds)} | Val: {len(val_ds)}")
    return train_loader, val_loader


if __name__ == "__main__":
    print("=== Test Dual-Stream DataLoader ===")
    train_loader, val_loader = get_crop_dataloaders(batch_size=8)
    for crops, contexts, bboxes, actions in train_loader:
        print(f"Crop Batch:    {crops.shape}")
        print(f"Context Batch: {contexts.shape}")
        print(f"Bbox Batch:    {bboxes.shape}")
        print(f"Action Batch:  {actions.shape}")
        break
    print("[*] OK!")
