#!/usr/bin/env python
"""
PIPELINE HOÀN CHỈNH: YOLO + Regression cho Pick-and-Place Robot
1. Training: YOLO crop preprocessing → CropActionPredictor
2. Export sang ONNX (3 inputs: crop + context + bbox)
3. Deploy lên camera / RealSense

Sử dụng:
    python run_pipeline.py --train               # Training (auto-resume)
    python run_pipeline.py --train --fresh        # Training mới từ đầu
    python run_pipeline.py --export              # Export sang ONNX
    python run_pipeline.py --deploy              # Deploy lên camera
    python run_pipeline.py --test                # Test model
    python run_pipeline.py --full                # Chạy toàn bộ
"""

import os
import sys
import argparse
import subprocess
import warnings
warnings.filterwarnings('ignore')

PYTHON_EXECUTABLE = sys.executable


def print_banner(title):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60 + "\n")


def run_command(cmd, description=""):
    if description:
        print(f"[>] {description}...")
    try:
        result = subprocess.run(cmd, shell=True, capture_output=False)
        return result.returncode == 0
    except Exception as e:
        print(f"[!] Error: {e}")
        return False


def train_model(fresh=False):
    print_banner("TRAINING: YOLO + Regression Pipeline")
    
    flag = "--fresh" if fresh else ""
    cmd = f'"{PYTHON_EXECUTABLE}" train.py --epochs 100 --batch-size 32 --lr 1e-4 {flag}'
    
    if fresh:
        print("[*] Training mới từ đầu...")
    else:
        print("[*] Auto-resume từ checkpoint (nếu có)...")
    
    if run_command(cmd, "Training CropActionPredictor"):
        print("[OK] Training hoàn tất!")
        return True
    print("[!] Training thất bại!")
    return False


def export_onnx():
    print_banner("EXPORT SANG ONNX (3 inputs: crop + context + bbox)")
    
    if not os.path.exists("checkpoints/best_model.pth"):
        print("[!] Không tìm thấy checkpoints/best_model.pth")
        print("    Chạy: python run_pipeline.py --train")
        return False
    
    if run_command(f'"{PYTHON_EXECUTABLE}" export_onnx.py', "Đang export"):
        if os.path.exists("checkpoints/action_ai.onnx"):
            size = os.path.getsize("checkpoints/action_ai.onnx") / (1024 * 1024)
            print(f"[OK] Export thành công: checkpoints/action_ai.onnx ({size:.2f} MB)")
            return True
    print("[!] Export thất bại!")
    return False


def deploy_camera():
    print_banner("DEPLOY: YOLO + Regression Live Camera")
    
    if not os.path.exists("checkpoints/action_ai.onnx"):
        print("[!] Không tìm thấy ONNX model. Chạy --export trước.")
        return False
    
    if run_command(f'"{PYTHON_EXECUTABLE}" deploy_live.py', "Đang deploy"):
        return True
    return False


def deploy_realsense():
    print_banner("DEPLOY: RealSense Camera")
    
    if not os.path.exists("checkpoints/action_ai.onnx"):
        print("[!] Không tìm thấy ONNX model. Chạy --export trước.")
        return False
    
    try:
        import pyrealsense2
        print("[OK] pyrealsense2 đã cài đặt")
    except ImportError:
        print("[!] Chưa cài pyrealsense2: pip install pyrealsense2")
        return False
    
    return run_command(f'"{PYTHON_EXECUTABLE}" deploy_realsense.py', "Đang deploy RealSense")


def test_model():
    print_banner("TEST: Đánh giá Model trên Validation Set")
    
    if not os.path.exists("checkpoints/best_model.pth"):
        print("[!] Không tìm thấy model. Chạy --train trước.")
        return False
    
    return run_command(f'"{PYTHON_EXECUTABLE}" test_model.py', "Đang test")


def show_status():
    print_banner("TRẠNG THÁI HỆ THỐNG - YOLO + Regression")
    
    files = {
        "Model weights": "checkpoints/best_model.pth",
        "Latest checkpoint": "checkpoints/latest_checkpoint.pth",
        "ONNX model": "checkpoints/action_ai.onnx",
        "YOLO labels cache": "processed_data/yolo_labels.json",
        "Norm params": "processed_data/norm_params.json",
        "Global labels": "processed_data/global_labels.json",
        "Dataset": "dataset/episode_20260406_144907.json",
    }
    
    for name, path in files.items():
        if os.path.exists(path):
            size = os.path.getsize(path)
            if size > 1024 * 1024:
                s = f"{size / (1024 * 1024):.2f} MB"
            elif size > 1024:
                s = f"{size / 1024:.2f} KB"
            else:
                s = f"{size} B"
            print(f"  [OK] {name:22s} {path} ({s})")
        else:
            print(f"  [--] {name:22s} {path}")
    
    # Check crops
    crops_dir = "processed_data/crops"
    if os.path.isdir(crops_dir):
        n = len([f for f in os.listdir(crops_dir) if f.endswith('.jpg')])
        print(f"  [OK] {'YOLO crops':22s} {crops_dir}/ ({n} images)")
    else:
        print(f"  [--] {'YOLO crops':22s} {crops_dir}/ (chưa tạo)")
    
    print("\n  Libraries:")
    for lib, name in {"torch": "PyTorch", "ultralytics": "YOLOv8", "cv2": "OpenCV",
                       "onnxruntime": "ONNX Runtime"}.items():
        try:
            __import__(lib)
            print(f"    [OK] {name}")
        except ImportError:
            print(f"    [--] {name}")


def main():
    parser = argparse.ArgumentParser(
        description="YOLO + Regression Pick-and-Place Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""EXAMPLES:
  python run_pipeline.py --train               # Training (auto-resume)
  python run_pipeline.py --train --fresh        # Training mới
  python run_pipeline.py --export              # Export ONNX
  python run_pipeline.py --deploy              # Deploy webcam
  python run_pipeline.py --test                # Evaluate model
  python run_pipeline.py --status              # Check status
  python run_pipeline.py --full                # Train + Export + Test
        """
    )
    
    parser.add_argument('--train', action='store_true', help='Training model')
    parser.add_argument('--fresh', action='store_true', help='Training mới từ đầu')
    parser.add_argument('--export', action='store_true', help='Export ONNX')
    parser.add_argument('--deploy', action='store_true', help='Deploy camera')
    parser.add_argument('--realsense', action='store_true', help='Deploy RealSense')
    parser.add_argument('--test', action='store_true', help='Test model')
    parser.add_argument('--status', action='store_true', help='Check status')
    parser.add_argument('--full', action='store_true', help='Full pipeline')
    
    args = parser.parse_args()
    
    print("\n" + "=" * 60)
    print("  YOLO + REGRESSION | PICK-AND-PLACE ROBOT AI")
    print("=" * 60)
    
    if len(sys.argv) == 1:
        show_status()
        return
    
    success = True
    
    if args.status:
        show_status()
    
    if args.full:
        success = train_model(fresh=args.fresh)
        if success:
            success = export_onnx()
        if success:
            success = test_model()
    else:
        if args.train:
            success = train_model(fresh=args.fresh)
        if args.export and success:
            success = export_onnx()
        if args.test and success:
            success = test_model()
        if args.deploy and success:
            success = deploy_camera()
        if args.realsense and success:
            success = deploy_realsense()
    
    print("\n" + "=" * 60)
    if success:
        print("  [OK] Hoàn tất!")
    else:
        print("  [!] Có lỗi xảy ra!")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
