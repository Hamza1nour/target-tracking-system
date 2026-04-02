#🎯 Target Tracking System (AI-Based)

An AI-powered system that detects, identifies, and tracks a specific target person in video streams using only a few reference images.

This project demonstrates how modern computer vision and deep learning techniques can be combined into a complete end-to-end pipeline — from detection to tracking and visualization.

🚀 Key Features
🔍 Person Detection using YOLOv8
🧠 Face Identification (Few-Shot Learning) using DeepFace
🎯 Target Tracking using OpenCV (CSRT Tracker)
📹 Multi-Camera Simulation Dashboard (Flask + SocketIO)
⚡ Works on pre-recorded videos (no hardware required)
🧩 Modular and scalable architecture
🧠 Core Idea

Instead of training a custom model, this system:

Takes a few images of a target person
Extracts facial embeddings
Searches for that person inside video frames
Tracks them once detected

➡️ This simulates real-world surveillance systems in a simplified way.

⚠️ Disclaimer

The use of public figures (e.g., Trump, Putin) in testing is only for demonstration purposes, due to the availability of large amounts of public images and videos.

This project is not intended for surveillance or commercial use, but purely for learning and experimentation.

🏗️ Project Structure
target-person/
│
├── TARGET/                # Reference images of the target
├── videos/                # Input videos
├── outputs/               # Output processed videos
│
├── models/
│   └── yolo/
│       └── yolov8n.pt
│
├── src/
│   ├── app.py             # Web dashboard (Flask + SocketIO)
│   ├── main.py            # Main pipeline (face detection + tracking)
│   ├── detect.py          # YOLO person detection
│   ├── track.py           # DeepSORT tracking
│   ├── reid.py            # Re-identification logic
│   ├── system.py          # Multi-camera system
│   │
│   ├── utils/
│   │   └── config.py      # Configurations
│   │
│   └── templates/
│       └── index.html     # Dashboard UI
│
├── requirements.txt
└── README.md
⚙️ Installation
git clone https://github.com/Hamza1nour/target-person.git
cd target-person

pip install -r requirements.txt
📥 Setup
Add target images:
TARGET/
Add your video:
videos/input_video.mp4
Make sure YOLO model exists:
models/yolo/yolov8n.pt
▶️ How to Run
1. Run preprocessing + tracking
python -m src.main
2. Run the dashboard
python -m src.app

Then open:

http://localhost:5000
🖥️ System Workflow
Load target images
Extract embeddings
Process video frames
Detect faces
Match with target
Initialize tracker
Display results in dashboard
📊 Technologies Used
Python
OpenCV
YOLOv8 (Ultralytics)
DeepFace
Flask + SocketIO
NumPy / Scikit-learn
💡 Future Improvements
Real-time camera / RTSP support
Stronger ReID model (DeepSORT / custom embeddings)
Multi-target tracking
Performance optimization (GPU / batching)
Deployment (Docker / API)
👨‍💻 Author

Hamza Nour

I build AI-based systems and projects focused on real-world applications and learning by doing.

📌 GitHub:
https://github.com/Hamza1nour

⭐ Final Note

This project is not just about detection —
it’s about building a complete AI system pipeline from scratch.