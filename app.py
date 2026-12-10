# app.py
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import os
from datetime import datetime

from ultralytics import YOLO

app = Flask(__name__)
CORS(app)

model = YOLO("./runs/segment/train1/weights/best.pt")

@app.route('/detect', methods=['POST'])
def detect_objects():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    
    # Buat nama file unik menggunakan timestamp
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
    temp_img_path = f"temp_upload_{timestamp}.jpg"

    try:
        img = Image.open(file.stream).convert("RGB")
        new_size = (640, 640)
        img = img.resize(new_size, Image.Resampling.LANCZOS)
        width, height = img.size
        img.save(temp_img_path)
        results = model.predict(source=temp_img_path, save=True, save_txt=True)

        detections = []
        
        # Loop melalui setiap hasil deteksi
        for r in results:
            # Pastikan ada masks yang terdeteksi
            if r.masks is not None:
                # Loop melalui setiap mask/poligon
                for i, mask in enumerate(r.masks):
                    # Dapatkan ID kelas dan nama kelas dari bounding box yang sesuai
                    class_id = int(r.boxes[i].cls[0])
                    class_name = r.names[class_id]
                    confidence = float(r.boxes[i].conf[0])
                    
                    # === BAGIAN YANG DIUBAH MULAI DI SINI ===
                    bbox_coords = r.boxes[i].xyxy[0].tolist()
                    polygon_coords = mask.xy[0].tolist()
                    
                    detection_data = {
                        "class": class_name,
                        "class_name": class_name,
                        "confidence": confidence,
                        "bbox": bbox_coords,
                        "polygon": polygon_coords
                    }
                    detections.append(detection_data)

        # Mengembalikan format yang cocok untuk Next.js (predictions) sekaligus format lama (detections)
        return jsonify({
            "predictions": detections,
            "detections": detections,
            "width": width,
            "height": height
        })
        # === BAGIAN YANG DIUBAH SELESAI ===

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(port=5000, debug=True)