
# 🎯 Target Tracking System (AI-Based)

An AI-based system for detecting, identifying, and tracking a specific person in videos using a few reference images and computer vision techniques.

This project demonstrates how to build a complete pipeline that combines detection, face recognition, tracking, and visualization.

---

## 🚀 Features

- 🔍 Person detection using YOLOv8  
- 🧠 Face identification using DeepFace (few-shot approach)  
- 🎯 Target tracking using OpenCV CSRT Tracker  
- 📹 Multi-camera simulation dashboard (Flask + SocketIO)  
- ⚡ Works on pre-recorded videos (no real camera needed)  
- 🧩 Modular and simple code structure  

---

## 🧠 Core Idea

The system works as follows:

1. Load a few images of the target person  
2. Extract face embeddings  
3. Scan video frames to detect faces  
4. Compare detected faces with the target  
5. Start tracking once the target is found  
6. Display results in a dashboard  

This simulates how real-world tracking systems operate in a simplified way.

---

## ⚠️ Disclaimer

Public figures may be used in testing only because there are many available images and videos online.

This project is built for learning and experimentation purposes only and is not intended for real surveillance or commercial use.

---

## 📁 Project Structure

```

target-tracking-system/
├── app.py
├── config.py
├── detect.py
├── index.html
├── main.py
├── reid.py
├── system.py
├── track.py
├── requirements.txt
└── README.md

```

---

## 🛠 Technologies Used

- Python  
- OpenCV  
- YOLOv8 (Ultralytics)  
- DeepFace  
- Flask  
- Flask-SocketIO  
- NumPy  
- Scikit-learn  

---

## ⚙️ Setup

Before running the project:

1. Add target images in a folder (update path in `config.py`)  
2. Add your input video  
3. Make sure YOLO model exists (`yolov8n.pt`)  

---

## ▶️ How to Run

Run the tracking system:

```

python main.py

```

Run the dashboard:

```

python app.py

```

Then open:

```

[http://localhost:5000](http://localhost:5000)

```

---

## 📌 Notes

- The system works on **pre-recorded videos**, not real-time camera streams  
- Tracking starts only after the target is detected  
- Dashboard simulates multiple cameras  

---

## 🔮 Future Improvements

- Real-time camera / RTSP support  
- Multi-target tracking  
- Better ReID models  
- Performance optimization  
- Deployment (API / Docker)  

---

## 👨‍💻 Author

**Hamza Nour**

GitHub: https://github.com/Hamza1nour  

---

## ⭐ Final Note

This project is not just about detecting a person.

It is about building a complete AI system that connects detection, identification, tracking, and visualization into one working pipeline.
