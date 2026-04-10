"""
Test Model - Đánh giá CropActionPredictor trên tập Validation
Pipeline: YOLO crop + bbox → Regression → 5 joint values

Sử dụng:
    python test_model.py
    python test_model.py --model checkpoints/best_model.pth
"""

import os
import torch
import torch.nn as nn
import numpy as np
import argparse
from dataset_loader import get_crop_dataloaders
from model import CropActionPredictor


def evaluate_model(model_path="checkpoints/best_model.pth", batch_size=32, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[*] Device: {device}")
    print(f"[*] Loading model: {model_path}")

    model = CropActionPredictor(num_outputs=5)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))
    model.to(device)
    model.eval()

    _, val_loader = get_crop_dataloaders(batch_size=batch_size)

    criterion_mse = nn.MSELoss()
    criterion_mae = nn.L1Loss()
    criterion_smooth = nn.SmoothL1Loss()

    running_mse = 0.0
    running_mae = 0.0
    running_smooth = 0.0
    all_errors = []
    count = 0

    with torch.no_grad():
        for crops, contexts, bboxes, labels in val_loader:
            crops = crops.to(device)
            contexts = contexts.to(device)
            bboxes = bboxes.to(device)
            labels = labels.to(device)

            outputs = model(crops, contexts, bboxes)

            mse = criterion_mse(outputs, labels)
            mae = criterion_mae(outputs, labels)
            smooth = criterion_smooth(outputs, labels)

            running_mse += mse.item() * crops.size(0)
            running_mae += mae.item() * crops.size(0)
            running_smooth += smooth.item() * crops.size(0)
            count += crops.size(0)

            errors = torch.abs(outputs - labels).cpu().numpy()
            all_errors.append(errors)

    final_mse = running_mse / count
    final_mae = running_mae / count
    final_smooth = running_smooth / count

    all_errors = np.concatenate(all_errors, axis=0)
    per_joint_mae = np.mean(all_errors, axis=0)

    print("\n" + "=" * 50)
    print("  KẾT QUẢ ĐÁNH GIÁ - YOLO + Regression")
    print("=" * 50)
    print(f"  Samples:      {count}")
    print(f"  MSE Loss:     {final_mse:.6f}")
    print(f"  MAE Loss:     {final_mae:.6f}")
    print(f"  SmoothL1:     {final_smooth:.6f}")
    print(f"\n  Per-joint MAE (normalized):")
    for i, mae_val in enumerate(per_joint_mae):
        print(f"    Joint {i}: {mae_val:.6f}")
    print("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate YOLO + Regression model")
    parser.add_argument('--model', type=str, default='checkpoints/best_model.pth')
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()

    if os.path.exists(args.model):
        evaluate_model(args.model, args.batch_size)
    else:
        print(f"[!] Không tìm thấy {args.model} - Chạy train.py trước!")
