# -*- coding: utf-8 -*-
"""
AI Traffic Management System Backend
This script sets up a Flask server to expose an API endpoint for traffic management.
It loads a trained YOLO model to count vehicles and uses a rule-based system
to recommend a traffic signal.
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import base64
import numpy as np
import cv2
from ultralytics import YOLO
import joblib

# Initialize the Flask application
app = Flask(__name__)
CORS(app)  # Enable Cross-Origin Resource Sharing for the frontend

# --- Model Loading ---
# This block loads your trained models once when the server starts.

YOLO_MODEL_PATH = r'C:\Users\Dell\Desktop\TRAFFIC\backend\models\best.pt'
LR_MODEL_PATH = r'C:\Users\Dell\Desktop\TRAFFIC\backend\models\logistic_regression.joblib'

yolo_model = None
lr_model = None
try:
    print("Loading YOLO model...")
    yolo_model = YOLO(YOLO_MODEL_PATH)
    print("YOLO model loaded successfully.")

    print("Loading Logistic Regression model...")
    lr_model = joblib.load(LR_MODEL_PATH)
    print("Logistic Regression model loaded successfully.")

except Exception as e:
    print(f"Error loading models: {e}")
    yolo_model = None
    lr_model = None


# --- Traffic Signal Logic ---
def get_traffic_signal(vehicle_count):
    """
    Determines the traffic signal based on the vehicle count.
    Green: >= 10 (High Density)
    Yellow: 6-9 (Medium Density)
    Dark Blue: 3-5 (Low Density)
    Red: 0-2 (Very Low Density)
    """
    if vehicle_count >= 10:
        return 'green'
    elif vehicle_count >= 6:
        return 'yellow'
    elif vehicle_count >= 3:
        return 'dark blue'
    else:
        return 'red'


# --- API Endpoint ---
@app.route('/predict-traffic', methods=['POST'])
def predict_traffic():
    """
    Receives an image, processes it with YOLO, and returns
    a traffic signal prediction and bounding boxes.
    """
    if yolo_model is None or lr_model is None:
        return jsonify({'error': 'Models not loaded on the server.'}), 500

    if not request.json or 'image' not in request.json:
        return jsonify({'error': 'Invalid request. "image" data not found.'}), 400

    image_data_b64 = request.json['image']
    if 'base64,' in image_data_b64:
        image_data_b64 = image_data_b64.split('base64,')[1]

    try:
        image_bytes = base64.b64decode(image_data_b64)
        image_np = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(image_np, cv2.IMREAD_COLOR)

        if image is None:
            return jsonify({'error': 'Failed to decode image data.'}), 400

        # Run YOLO
        results = yolo_model(image)

        vehicle_count = 0
        detections = []
        for result in results:
            if hasattr(result, 'boxes'):
                for box in result.boxes:
                    # Assuming 'vehicle' is class 0 (adjust if needed)
                    if int(box.cls[0]) == 0:
                        vehicle_count += 1
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        detections.append({
                            'x1': x1,
                            'y1': y1,
                            'x2': x2,
                            'y2': y2,
                            'confidence': float(box.conf[0]),
                            'class_name': result.names[int(box.cls[0])]
                        })

        suggested_signal = get_traffic_signal(vehicle_count)

        response_data = {
            'signal': suggested_signal,
            'vehicle_count': vehicle_count,
            'detections': detections
        }
        return jsonify(response_data)

    except Exception as e:
        print(f"An error occurred: {e}")
        return jsonify({'error': f"Internal server error: {e}"}), 500


# --- Server Startup ---
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
