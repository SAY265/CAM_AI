"""
📋 Configuration File cho Training & Deployment

Sửa các giá trị dưới đây để tùy chỉnh hành vi training và deployment
"""

# ============ TRAINING PARAMETERS ============
TRAINING_CONFIG = {
    # Số epoch training (số vòng qua toàn bộ dataset)
    'num_epochs': 100,
    
    # Số ảnh trong mỗi batch training
    # Lớn hơn = nhanh hơn nhưng tiêu tốn RAM/VRAM nhiều hơn
    # Nhỏ hơn = chậm hơn nhưng tiết kiệm bộ nhớ
    'batch_size': 32,
    
    # Learning rate (tốc độ học)
    # Lớn = học nhanh nhưng có thể bị bất ổn
    # Nhỏ = học chậm nhưng ổn định hơn
    'learning_rate': 1e-4,
    
    # Patience cho Early Stopping (dừng sớm nếu không tiến bộ)
    # Nếu validation loss không giảm trong N epochs thì dừng
    'patience': 10,
    
    # Dropout rate (giảm overfitting) - TĂNG LÊN 0.5
    'dropout_rate': 0.5,
    
    # Validation split (bao nhiêu % dữ liệu dùng để validate)
    'validation_split': 0.2,
    
    # Thư mục lưu checkpoint
    'checkpoint_dir': 'checkpoints',
}

# ============ MODEL PARAMETERS ============
MODEL_CONFIG = {
    # Số output (5 joint parameters)
    'num_outputs': 5,
    
    # Dual-Stream Architecture v3
    # Crop stream: MobileNetV3-Large (224x224) → 960-dim
    # Context stream: MobileNetV3-Small (128x128) → 576-dim
    # Bbox encoder: 4 → 64-dim
    # SE attention fusion → 1600-dim → regression head → 5 outputs
    'crop_backbone': 'mobilenet_v3_large',
    'context_backbone': 'mobilenet_v3_small',
    
    # Input sizes
    'crop_size': 224,
    'context_size': 128,
    'bbox_dim': 4,
    
    # Số channels (RGB = 3)
    'input_channels': 3,
    
    # Regression head architecture
    'hidden_dim': 256,
}

# ============ DATA PARAMETERS ============
DATA_CONFIG = {
    # Thư mục chứa dữ liệu gốc (JSON + MP4 files)
    'source_dir': 'dataset',
    
    # Thư mục chứa dữ liệu đã xử lý
    'processed_dir': 'processed_data',
    
    # Tỉ lệ train/val/test
    'train_split': 0.7,
    'val_split': 0.15,
    'test_split': 0.15,
}

# ============ DEPLOYMENT PARAMETERS ============
DEPLOYMENT_CONFIG = {
    # ONNX model path
    'onnx_model_path': 'checkpoints/action_ai.onnx',
    
    # RealSense settings
    'realsense': {
        # Độ rộng camera
        'width': 640,
        
        # Độ cao camera
        'height': 480,
        
        # FPS của camera
        'fps': 30,
        
        # Enable depth stream (tùy chọn)
        'enable_depth': False,
    },
    
    # Inference settings
    'inference': {
        # Provider để chạy ONNX (CPUExecutionProvider hoặc CUDAExecutionProvider)
        'provider': 'CPUExecutionProvider',
        
        # Input normalization (ImageNet standard)
        'mean': [0.485, 0.456, 0.406],
        'std': [0.229, 0.224, 0.225],
    }
}

# ============ LOGGING & MONITORING ============
LOGGING_CONFIG = {
    # TensorBoard log directory
    'log_dir': 'runs',
    
    # Experiment name
    'experiment_name': 'action_ai_experiment',
    
    # Print frequency (print loss mỗi N batches)
    'print_freq': 10,
    
    # Checkpoint save frequency (save mỗi N epochs)
    'checkpoint_freq': 1,
}

# ============ DEVICE SETTINGS ============
DEVICE_CONFIG = {
    # Tự động phát hiện nếu là 'auto'
    # Hoặc chỉ định 'cuda' hoặc 'cpu'
    'device': 'auto',
    
    # Nếu sử dụng CUDA, device ID nào? (0, 1, 2, ...)
    'cuda_device': 0,
    
    # Số CPU threads cho DataLoader
    'num_workers': 4,
}

# ============ UTILITY FUNCTIONS ============
def get_training_config():
    """Lấy training config"""
    return TRAINING_CONFIG

def get_model_config():
    """Lấy model config"""
    return MODEL_CONFIG

def get_data_config():
    """Lấy data config"""
    return DATA_CONFIG

def get_deployment_config():
    """Lấy deployment config"""
    return DEPLOYMENT_CONFIG

def get_logging_config():
    """Lấy logging config"""
    return LOGGING_CONFIG

def get_device_config():
    """Lấy device config"""
    return DEVICE_CONFIG

# ============ PRESETS ============
# Có thể tạo các preset khác nhau cho các use case

PRESET_QUICK = {
    'num_epochs': 10,
    'batch_size': 64,
    'learning_rate': 1e-3,
    'patience': 3,
}

PRESET_PRODUCTION = {
    'num_epochs': 300,
    'batch_size': 16,
    'learning_rate': 1e-4,
    'patience': 20,
}

PRESET_BALANCED = {
    'num_epochs': 100,
    'batch_size': 32,
    'learning_rate': 1e-4,
    'patience': 10,
}

if __name__ == "__main__":
    # Test config
    print("[*] Training Config:")
    for key, value in TRAINING_CONFIG.items():
        print(f"    {key}: {value}")
    
    print("\n[*] Model Config:")
    for key, value in MODEL_CONFIG.items():
        print(f"    {key}: {value}")
    
    print("\n[*] Data Config:")
    for key, value in DATA_CONFIG.items():
        print(f"    {key}: {value}")
