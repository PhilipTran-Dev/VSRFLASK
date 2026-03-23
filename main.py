import cv2
import time
import threading
import os
import requests
import numpy as np
from ultralytics import YOLO
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

# ================================================================
# CẤU HÌNH
# ================================================================
app = Flask(__name__)
CORS(app)

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH   = os.path.join(BASE_DIR, 'assets', 'model', 'yolov8s_final.onnx')
SOUND_FOLDER = os.path.join(BASE_DIR, 'assets', 'sounds')

API_URL              = 'http://localhost:8080/api/traffic-data'
CONFIDENCE_THRESHOLD = 0.30
DELAY_TIME           = 4.0
INPUT_SIZE           = 640

# ================================================================
# KHỞI TẠO MODEL
# ================================================================
print("Đang tải Model YOLO...")
try:
    model = YOLO(MODEL_PATH, task='detect')
    print("✅ Model đã tải thành công!")
except Exception as e:
    print(f"❌ Lỗi tải Model: {e}")
    exit()

last_alert_time = {}

# ================================================================
# GỬI DỮ LIỆU SANG JAVA BACKEND (chạy nền)
# ================================================================
def send_to_backend(label, sign_id, score):
    def _send():
        try:
            payload = {
                # sign_id = label ("103a", "102"...) → khớp signCode MongoDB
                "signId":     str(sign_id),
                "signName":   str(label),
                "confidence": float(score),
                "deviceId":   "CAMERA_01",
                "timestamp":  int(time.time() * 1000)
            }
            response = requests.post(
                API_URL,
                json=payload,
                headers={'Content-Type': 'application/json'},
                timeout=2
            )
            if response.status_code == 200:
                print(f"[API] ✅ Gửi thành công: {label} (signId='{sign_id}')")
            else:
                print(f"[API] ❌ Lỗi {response.status_code}")
        except requests.exceptions.ConnectionError:
            print("[API] ⚠️  Không kết nối được Java Backend")
        except Exception as e:
            print(f"[API] Lỗi: {e}")
    threading.Thread(target=_send, daemon=True).start()

# ================================================================
# ROUTE: Trang chủ → trả index.html
# ================================================================
@app.route('/')
def index():
    return send_from_directory(BASE_DIR, 'index.html')

# ================================================================
# ROUTE: Serve file âm thanh xuống điện thoại
# ================================================================
@app.route('/sounds/<filename>')
def serve_sound(filename):
    return send_from_directory(SOUND_FOLDER, filename)

# ================================================================
# ROUTE: Nhận frame từ điện thoại → chạy YOLO → trả kết quả
# ================================================================
@app.route('/detect', methods=['POST', 'OPTIONS'])
def detect():
    if request.method == 'OPTIONS':
        return '', 204

    file = request.files.get('frame')
    if not file:
        return jsonify({"detections": []}), 400

    img_array = np.frombuffer(file.read(), np.uint8)
    frame     = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"detections": []}), 400

    print(f"[FRAME] Nhận được ảnh: {frame.shape}")

    results      = model.predict(frame, conf=CONFIDENCE_THRESHOLD, verbose=False, imgsz=INPUT_SIZE)
    detections   = []
    current_time = time.time()

    print(f"[YOLO] Số boxes phát hiện: {sum(len(r.boxes) for r in results)}")

    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            label  = model.names.get(cls_id, str(cls_id))
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            should_alert = (
                cls_id not in last_alert_time or
                (current_time - last_alert_time[cls_id] > DELAY_TIME)
            )
            if should_alert:
                last_alert_time[cls_id] = current_time
                # ✅ signId = label ("103a", "102"...) → findBySignCode() MongoDB tìm đúng
                send_to_backend(label, label, conf)
                print(f"[DETECT] label='{label}' | signId='{label}' | soundFile='{cls_id}.mp3'")

            detections.append({
                "label":       label,
                "confidence":  round(conf, 2),
                "shouldAlert": should_alert,
                # ✅ soundFile = cls_id (0-based) → khớp file 0.mp3, 1.mp3, 2.mp3...
                "soundFile":   f"{cls_id}.mp3",
                "box":         {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
            })

    return jsonify({"detections": detections})

# ================================================================
# CHẠY SERVER
# ================================================================
if __name__ == '__main__':
    print("🚀 Server chạy tại: http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)