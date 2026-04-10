"""
Auto-label: Dùng YOLO pretrained detect tự động, bạn chỉ cần duyệt Y/N.
Nhanh hơn 10x so với label thủ công!

Điều khiển:
    Y / SPACE  : Chấp nhận box (đúng rồi)
    N          : Bỏ qua (detect sai, không có vật)
    R          : Vẽ lại box thủ công (kéo chuột)
    A          : Auto-accept TẤT CẢ còn lại (nếu thấy đa số đúng)
    Q / ESC    : Thoát

Sử dụng:
    python yolo_finetune/auto_label.py
"""
import os
import sys
import cv2
import glob
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from yolo_detector import ObjectDetector

IMAGES_DIR = "yolo_finetune/images"
LABELS_DIR = "yolo_finetune/labels"
CLASS_ID = 0
WINDOW = "Auto Label - Y=Accept, N=Skip, R=Redraw, A=AcceptAll, Q=Quit"


class AutoLabeler:
    def __init__(self):
        os.makedirs(LABELS_DIR, exist_ok=True)
        self.detector = ObjectDetector("yolov8n.pt", confidence=0.25)
        
        self.images = sorted(glob.glob(os.path.join(IMAGES_DIR, "*.jpg")))
        # Bỏ qua ảnh đã có label
        unlabeled = []
        for img_path in self.images:
            label_path = self._label_path(img_path)
            if not os.path.exists(label_path):
                unlabeled.append(img_path)
        
        already = len(self.images) - len(unlabeled)
        self.images = unlabeled
        print(f"[*] Đã label: {already}, Còn lại: {len(self.images)}")
        
        self.accepted = 0
        self.skipped = 0
        self.redrawn = 0
        
        # For manual redraw
        self.drawing = False
        self.sx = self.sy = self.ex = self.ey = 0
        self.box_drawn = False
        self.manual_frame = None
    
    def _label_path(self, img_path):
        base = os.path.splitext(os.path.basename(img_path))[0]
        return os.path.join(LABELS_DIR, base + ".txt")
    
    def _save_label(self, img_path, x1, y1, x2, y2, h, w):
        cx = ((x1 + x2) / 2.0) / w
        cy = ((y1 + y2) / 2.0) / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        with open(self._label_path(img_path), 'w') as f:
            f.write(f"{CLASS_ID} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
    
    def _mouse_cb(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.sx, self.sy = x, y
            self.ex, self.ey = x, y
            self.box_drawn = False
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.ex, self.ey = x, y
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.ex, self.ey = x, y
            if abs(self.ex - self.sx) > 10 and abs(self.ey - self.sy) > 10:
                self.box_drawn = True
    
    def _detect_best(self, frame):
        """Detect vật thể gần tâm nhất (bỏ person)."""
        h, w = frame.shape[:2]
        all_dets = self.detector.detect(frame)
        obj_dets = [d for d in all_dets if d['class_id'] != 0]
        
        if not obj_dets:
            return None
        
        best = min(obj_dets, key=lambda d:
                   (d['center'][0] - w/2)**2 + (d['center'][1] - h/2)**2)
        return best
    
    def _draw_preview(self, frame, det, idx, mode="auto"):
        display = frame.copy()
        h, w = frame.shape[:2]
        
        if det:
            x1, y1, x2, y2 = det['bbox']
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 3)
            label = f"{det['class_name']} {det['confidence']:.2f}"
            cv2.putText(display, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Info bar
        info = f"[{idx+1}/{len(self.images)}] OK:{self.accepted} Skip:{self.skipped} Redraw:{self.redrawn}"
        cv2.putText(display, info, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        if mode == "auto":
            cv2.putText(display, "Y=Accept  N=Skip  R=Redraw  A=AcceptAll  Q=Quit",
                        (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        else:
            cv2.putText(display, "Keo chuot ve box, SPACE=Save, ESC=Cancel",
                        (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
        
        return display
    
    def _manual_redraw(self, frame, idx):
        """Cho người dùng vẽ box thủ công."""
        self.box_drawn = False
        self.drawing = False
        h, w = frame.shape[:2]
        
        while True:
            display = frame.copy()
            if self.drawing or self.box_drawn:
                color = (0, 255, 0) if self.box_drawn else (0, 255, 255)
                cv2.rectangle(display, (self.sx, self.sy), (self.ex, self.ey), color, 2)
            
            cv2.putText(display, f"[{idx+1}] REDRAW - Keo chuot ve box", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
            cv2.putText(display, "SPACE=Save  ESC=Cancel", (10, h - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
            cv2.imshow(WINDOW, display)
            key = cv2.waitKey(30) & 0xFF
            
            if (key == ord(' ') or key == 13) and self.box_drawn:
                x1 = min(self.sx, self.ex)
                y1 = min(self.sy, self.ey)
                x2 = max(self.sx, self.ex)
                y2 = max(self.sy, self.ey)
                return (x1, y1, x2, y2)
            elif key == 27:  # ESC - cancel
                return None
    
    def run(self):
        if not self.images:
            print("[*] Tất cả ảnh đã được label!")
            return
        
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 960, 720)
        cv2.setMouseCallback(WINDOW, self._mouse_cb)
        
        auto_accept_all = False
        idx = 0
        
        while idx < len(self.images):
            img_path = self.images[idx]
            frame = cv2.imread(img_path)
            if frame is None:
                idx += 1
                continue
            
            h, w = frame.shape[:2]
            det = self._detect_best(frame)
            
            # Auto-accept mode
            if auto_accept_all and det:
                x1, y1, x2, y2 = det['bbox']
                self._save_label(img_path, x1, y1, x2, y2, h, w)
                self.accepted += 1
                if idx % 20 == 0:
                    print(f"  Auto-accept [{idx+1}/{len(self.images)}]...")
                idx += 1
                continue
            
            # Hiện preview
            display = self._draw_preview(frame, det, idx)
            cv2.imshow(WINDOW, display)
            
            key = cv2.waitKey(0) & 0xFF
            
            if key == ord('y') or key == ord(' '):  # Accept
                if det:
                    x1, y1, x2, y2 = det['bbox']
                    self._save_label(img_path, x1, y1, x2, y2, h, w)
                    self.accepted += 1
                    idx += 1
                
            elif key == ord('n'):  # Skip
                self.skipped += 1
                idx += 1
                
            elif key == ord('r'):  # Redraw manually
                result = self._manual_redraw(frame, idx)
                if result:
                    x1, y1, x2, y2 = result
                    self._save_label(img_path, x1, y1, x2, y2, h, w)
                    self.redrawn += 1
                    idx += 1
                
            elif key == ord('a'):  # Auto-accept all remaining
                if det:
                    x1, y1, x2, y2 = det['bbox']
                    self._save_label(img_path, x1, y1, x2, y2, h, w)
                    self.accepted += 1
                    idx += 1
                auto_accept_all = True
                print("[*] Auto-accept mode ON — accepting all remaining...")
                
            elif key == ord('q') or key == 27:  # Quit
                break
        
        cv2.destroyAllWindows()
        
        total_labeled = self.accepted + self.redrawn
        print(f"\n{'='*50}")
        print(f"  HOÀN TẤT AUTO-LABEL")
        print(f"  Accepted : {self.accepted}")
        print(f"  Redrawn  : {self.redrawn}")
        print(f"  Skipped  : {self.skipped}")
        print(f"  Total    : {total_labeled} labeled")
        print(f"{'='*50}")
        
        if total_labeled >= 50:
            print(f"\n[*] Đủ data! Chạy: python yolo_finetune/train_yolo.py")
        else:
            print(f"\n[!] Cần thêm label. Chạy lại: python yolo_finetune/auto_label.py")


if __name__ == "__main__":
    labeler = AutoLabeler()
    labeler.run()
