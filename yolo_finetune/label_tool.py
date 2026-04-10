"""
Bước 2: Tool label bounding box cho YOLO fine-tune.
Kéo chuột vẽ box quanh vật thể cần detect.

Điều khiển:
    - Kéo chuột trái  : Vẽ bounding box
    - SPACE / ENTER    : Lưu label & sang ảnh tiếp
    - R                : Reset box (vẽ lại)
    - S                : Skip ảnh (không label)
    - Q / ESC          : Thoát & lưu

Output: yolo_finetune/labels/ (YOLO format: class cx cy w h normalized)

Sử dụng:
    python yolo_finetune/label_tool.py
    python yolo_finetune/label_tool.py --resume    # Tiếp tục từ ảnh chưa label
"""
import os
import cv2
import glob
import argparse

IMAGES_DIR = "yolo_finetune/images"
LABELS_DIR = "yolo_finetune/labels"
CLASS_ID = 0  # Chỉ 1 class: "target_object"
WINDOW_NAME = "Label Tool - Keo chuot ve box, SPACE=Save, S=Skip, Q=Quit"


class LabelTool:
    def __init__(self, resume=False):
        os.makedirs(LABELS_DIR, exist_ok=True)
        
        self.images = sorted(glob.glob(os.path.join(IMAGES_DIR, "*.jpg")))
        if not self.images:
            print("[!] Không tìm thấy ảnh trong", IMAGES_DIR)
            return
        
        # Nếu resume, bỏ qua ảnh đã có label
        if resume:
            unlabeled = []
            for img_path in self.images:
                label_path = self._label_path(img_path)
                if not os.path.exists(label_path):
                    unlabeled.append(img_path)
            self.images = unlabeled
            print(f"[*] Resume: còn {len(self.images)} ảnh chưa label")
        
        print(f"[*] Tổng: {len(self.images)} ảnh cần label")
        print(f"[*] Controls: Kéo chuột=Box, SPACE=Save, R=Reset, S=Skip, Q=Quit")
        
        self.drawing = False
        self.start_x = 0
        self.start_y = 0
        self.end_x = 0
        self.end_y = 0
        self.box_drawn = False
        self.current_frame = None
        
        self.labeled_count = 0
        self.skipped_count = 0
    
    def _label_path(self, img_path):
        base = os.path.splitext(os.path.basename(img_path))[0]
        return os.path.join(LABELS_DIR, base + ".txt")
    
    def _mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_x = x
            self.start_y = y
            self.end_x = x
            self.end_y = y
            self.box_drawn = False
        
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.end_x = x
            self.end_y = y
        
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.end_x = x
            self.end_y = y
            # Chỉ coi là box hợp lệ nếu kích thước > 10 pixels
            if abs(self.end_x - self.start_x) > 10 and abs(self.end_y - self.start_y) > 10:
                self.box_drawn = True
    
    def _save_label(self, img_path, h, w):
        x1 = min(self.start_x, self.end_x)
        y1 = min(self.start_y, self.end_y)
        x2 = max(self.start_x, self.end_x)
        y2 = max(self.start_y, self.end_y)
        
        # YOLO format: class cx cy w h (all normalized 0-1)
        cx = ((x1 + x2) / 2.0) / w
        cy = ((y1 + y2) / 2.0) / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        
        label_path = self._label_path(img_path)
        with open(label_path, 'w') as f:
            f.write(f"{CLASS_ID} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        
        self.labeled_count += 1
    
    def run(self):
        if not self.images:
            return
        
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, 960, 720)
        cv2.setMouseCallback(WINDOW_NAME, self._mouse_callback)
        
        idx = 0
        while idx < len(self.images):
            img_path = self.images[idx]
            self.current_frame = cv2.imread(img_path)
            if self.current_frame is None:
                idx += 1
                continue
            
            h, w = self.current_frame.shape[:2]
            self.box_drawn = False
            self.drawing = False
            
            while True:
                display = self.current_frame.copy()
                
                # Vẽ box nếu đang kéo hoặc đã vẽ xong
                if self.drawing or self.box_drawn:
                    color = (0, 255, 0) if self.box_drawn else (0, 255, 255)
                    cv2.rectangle(display, (self.start_x, self.start_y),
                                  (self.end_x, self.end_y), color, 2)
                
                # Info bar
                info = f"[{idx+1}/{len(self.images)}] {os.path.basename(img_path)} | Labeled: {self.labeled_count} | Skipped: {self.skipped_count}"
                cv2.putText(display, info, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                
                if self.box_drawn:
                    cv2.putText(display, "SPACE=Save | R=Reset | S=Skip", (10, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                else:
                    cv2.putText(display, "Keo chuot ve box quanh vat the", (10, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
                
                cv2.imshow(WINDOW_NAME, display)
                key = cv2.waitKey(30) & 0xFF
                
                if key == ord(' ') or key == 13:  # SPACE or ENTER
                    if self.box_drawn:
                        self._save_label(img_path, h, w)
                        print(f"  [{idx+1}] Saved: {os.path.basename(img_path)}")
                        idx += 1
                        break
                
                elif key == ord('r'):  # Reset
                    self.box_drawn = False
                    self.drawing = False
                
                elif key == ord('s'):  # Skip
                    self.skipped_count += 1
                    print(f"  [{idx+1}] Skipped: {os.path.basename(img_path)}")
                    idx += 1
                    break
                
                elif key == ord('q') or key == 27:  # Quit
                    print(f"\n[*] Thoát. Labeled: {self.labeled_count}, Skipped: {self.skipped_count}")
                    cv2.destroyAllWindows()
                    return
        
        cv2.destroyAllWindows()
        print(f"\n[*] Hoàn tất! Labeled: {self.labeled_count}, Skipped: {self.skipped_count}")
        print(f"[*] Labels lưu tại: {LABELS_DIR}/")
        print(f"[*] Tiếp theo: chạy 'python yolo_finetune/train_yolo.py' để fine-tune")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true', help='Chỉ label ảnh chưa có label')
    args = parser.parse_args()
    
    tool = LabelTool(resume=args.resume)
    tool.run()
