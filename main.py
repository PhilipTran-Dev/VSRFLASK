import cv2
import time
import threading
import os
import pygame
import requests
from ultralytics import YOLO
from flask import Flask, Response

# --- CẤU HÌNH ---
app = Flask(__name__) 

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'assets', 'model', 'yolov8s_final.onnx')
SOUND_FOLDER = os.path.join(BASE_DIR, 'assets', 'sounds')

# Địa chỉ Backend Java (Spring Boot)
API_URL = 'http://localhost:8080/api/traffic-data' 

CONFIDENCE_THRESHOLD = 0.50
DELAY_TIME = 4.0
INPUT_SIZE = 640

# --- KHỞI TẠO ---
print("Đang khởi tạo hệ thống...")
try:
    pygame.mixer.init()
except Exception as e:
    print(f"Lỗi khởi tạo âm thanh: {e}")

print(f"Đang tải Model...")
try:
    model = YOLO(MODEL_PATH, task='detect')
    print("Model đã tải thành công!")
except Exception as e:
    print(f"Lỗi tải Model: {e}")
    exit()

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

last_alert_time = {}

# --- HÀM HỖ TRỢ ---
def play_sound(sign_id):
    """Phát âm thanh cảnh báo"""
    def _play():
        sound_path = os.path.join(SOUND_FOLDER, f"{int(sign_id)}.mp3")
        if os.path.exists(sound_path):
            try:
                pygame.mixer.music.load(sound_path)
                pygame.mixer.music.play()
            except Exception as e:
                print(f"Lỗi âm thanh: {e}")
    threading.Thread(target=_play, daemon=True).start()

def send_to_backend(label, sign_id, score):
    """Gửi dữ liệu sang Java Backend"""
    def _send():
        try:
            # 1. Tạo gói tin JSON
            payload = {
                "signId": int(sign_id),
                "signName": str(label),
                "confidence": float(score),
                "deviceId": "CAMERA_01",
                "timestamp": int(time.time() * 1000) # Thời gian (ms)
            }

            # 2. Gửi request POST
            headers = {'Content-Type': 'application/json'}
            response = requests.post(API_URL, json=payload, headers=headers, timeout=2)
            
            # 3. Kiểm tra kết quả
            if response.status_code == 200:
                print(f"[API] Gửi thành công: {label}")
            else:
                print(f"[API] Server trả về lỗi: {response.status_code}")

        except requests.exceptions.ConnectionError:
            print(f"[API] Không thể kết nối tới Java Backend (Kiểm tra lại cổng 8080)")
        except Exception as e:
            print(f"[API] Lỗi khác: {e}")

    threading.Thread(target=_send, daemon=True).start()

# --- XỬ LÝ VIDEO STREAMING ---
def generate_frames():
    while True:
        success, frame = cap.read()
        if not success:
            break
        
        # 1. Nhận diện AI
        results = model.predict(frame, conf=CONFIDENCE_THRESHOLD, verbose=False, imgsz=INPUT_SIZE)

        # 2. Vẽ khung và Xử lý logic
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                
                # Lấy tên nhãn
                if hasattr(model.names, 'get'):
                    label = model.names.get(cls_id, f"{cls_id}")
                else:
                    label = str(cls_id)

                # Vẽ lên hình
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                # Logic Cảnh báo & Gửi API
                current_time = time.time()
                if cls_id not in last_alert_time or (current_time - last_alert_time[cls_id] > DELAY_TIME):
                    print(f"PHÁT HIỆN: {label}")
                    last_alert_time[cls_id] = current_time
                    
                    # Gọi 2 hàm chạy song song
                    play_sound(cls_id)
                    send_to_backend(label, cls_id, conf)

        # 3. Mã hóa hình ảnh thành JPEG để gửi qua Web
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        # 4. Trả về luồng dữ liệu
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# --- ĐỊNH NGHĨA ROUTE WEB ---
@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/')
def index():
    return "<h1>Hệ thống AI đang chạy</h1><img src='/video_feed' width='640' />"

# --- CHẠY SERVER ---
if __name__ == '__main__':
    print("Web Streaming đang chạy tại: http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)