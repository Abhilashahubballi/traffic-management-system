# AI-Based Traffic Management System

## 📌 Overview
This project is an AI-powered traffic management system that uses a YOLO-based object detection model to detect vehicles in real time and recommend traffic signal decisions based on traffic density.
A Flask backend exposes an API that receives an input image, counts vehicles using the trained model, and returns the recommended signal color. A simple frontend allows users to upload images and view the system's recommendations.

## 🚦 Features
- Real-time vehicle detection using a trained YOLO model (`best.pt`)
- Vehicle counting and density-based decision logic
- REST API built with Flask
- Frontend interface to upload an image and view prediction
- Ready-to-run backend with `requirements.txt`

## 🛠 Tech Stack
- **Backend**: Python, Flask
- **Computer Vision / AI**: YOLO (ultralytics), OpenCV, NumPy
- **ML Model**: Logistic Regression (for decision support)
- **Frontend**: HTML, CSS, JavaScript
- **Others**: scikit-learn

## 📂 Project Structure
```bash
traffic-management-system/
├── backend/
│   ├── app.py                # Flask API server
│   ├── requirements.txt      # Python dependencies
│   └── models/
│       ├── best.pt           # Trained YOLO model weights
│       └── logistic_regression.joblib  # Trained Logistic Regression model
├── frontend/
│   ├── index.html            # Landing page
│   └── traffic_manager.html  # Traffic management UI
└── docs/
    ├── flowchart.drawio.png                  # System flowchart
    └── system architecture.drawio (1).png    # System architecture diagram
```

## ▶ How to Run (Backend)

1. **Create and activate a virtual environment (optional but recommended)**

```bash
python -m venv venv
source venv/bin/activate      # On Linux/Mac
venv\Scripts\activate       # On Windows
```

2. **Install dependencies**

```bash
pip install -r backend/requirements.txt
```

3. **Run the Flask server**

```bash
cd backend
python app.py
```

By default, the API will run on `http://127.0.0.1:5000/` (or as configured inside `app.py`).

## 🌐 How to Use (Frontend)

1. Open `frontend/traffic_manager.html` in a browser (or serve it via a simple HTTP server).
2. Upload a traffic image through the UI.
3. The frontend sends the image (Base64) to the Flask backend.
4. The backend:
   - Runs YOLO inference to detect vehicles
   - Counts the vehicles
   - Applies rule-based logic / Logistic Regression model
   - Returns a recommended traffic signal color.
5. The UI displays the predicted signal and vehicle count.

## 🧪 Dataset & Training (High Level)
- The YOLO model was trained on a custom vehicle detection dataset with annotated images (cars, bikes, buses, trucks, etc.).
- The dataset and training scripts are not included in this repository to keep the repo lightweight.
- The final trained weights are stored as `backend/models/best.pt`.

If you want to retrain the model, you can:
- Collect and annotate your own dataset
- Use Ultralytics YOLO training pipeline
- Replace `best.pt` with your new weights.

## 🚀 Future Improvements
- Deploy backend on a cloud platform (AWS / Render / Railway).
- Add live video stream support (CCTV or webcam).
- Build an analytics dashboard for historical traffic data.
- Integrate more advanced decision-making (e.g., reinforcement learning).

