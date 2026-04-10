================================================================================
    HƯỚNG DẪN FINE-TUNE YOLO ĐỂ DETECT VẬT THỂ CUSTOM
================================================================================

VẤN ĐỀ:
    YOLO pretrained (COCO) không biết vật thể thực tế → nhận nhầm thành 
    cup, bowl, knife... → bounding box sai vị trí.

GIẢI PHÁP:
    Fine-tune YOLOv8n trên chính vật thể của bạn.
    Chỉ cần label ~100-200 ảnh (khoảng 15-30 phút).

================================================================================

BƯỚC 1: Trích xuất ảnh (ĐÃ LÀM)
    > python yolo_finetune/extract_frames.py
    → 288 ảnh trong yolo_finetune/images/

BƯỚC 2: Label vật thể
    > python yolo_finetune/label_tool.py

    Hướng dẫn label:
    - Cửa sổ mở lên từng ảnh
    - KÉOICHUỘT TRÁI vẽ bounding box QUANH VẬT THỂ CẦN GẮP
    - Vẽ box bao quanh vật thể, có thể hơi rộng hơn 1 chút
    - SPACE hoặc ENTER = Lưu label, sang ảnh tiếp
    - R = Vẽ lại box
    - S = Bỏ qua ảnh (nếu không thấy vật thể)
    - Q = Thoát (có thể tiếp tục sau bằng --resume)

    Nếu thoát giữa chừng:
    > python yolo_finetune/label_tool.py --resume

    SỐ LƯỢNG TỐI THIỂU: Label ít nhất 50 ảnh, lý tưởng 150+

BƯỚC 3: Train YOLO
    > python yolo_finetune/train_yolo.py

    Tùy chọn:
    > python yolo_finetune/train_yolo.py --epochs 100 --batch 16

    Thời gian: ~10-20 phút trên GTX 1650
    Output: yolo_finetune/yolo_custom.pt

BƯỚC 4: Test YOLO mới
    > python inference_video.py --video dataset/episode_xxx.mp4 --yolo yolo_finetune/yolo_custom.pt --output test_custom.mp4

BƯỚC 5 (Tùy chọn): Re-train regression model
    Nếu muốn tối ưu thêm, re-process data với YOLO mới:
    1. Xóa processed_data/yolo_labels.json (cache cũ)
    2. Cập nhật yolo_detector.py: model_path = "yolo_finetune/yolo_custom.pt"
    3. Chạy lại python train.py

================================================================================
