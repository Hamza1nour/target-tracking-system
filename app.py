import logging
import threading
import time
from typing import Generator, List

import cv2
from flask import Flask, Response, render_template
from flask_socketio import SocketIO

app = Flask(__name__)
socketio = SocketIO(app, async_mode="eventlet")

logging.basicConfig(
    filename="system.log",
    level=logging.INFO,
    format="%(asctime)s - Camera %(camera)s - %(status)s - Frame %(frame)d"
)

camera_status = {}
system = None


class BaseCamera(threading.Thread):
    """
    Base camera thread for reading frames from a video source
    and exposing them as JPEG bytes.
    """

    def __init__(self, cam_id: int, source: str, default_status: str, delay: float):
        super().__init__(daemon=True)
        self.cam_id = cam_id
        self.source = source
        self.cap = cv2.VideoCapture(source)
        self.delay = delay
        self.frame = None
        self.frame_count = 0
        self.running = True

        camera_status[self.cam_id] = default_status

    def encode_frame(self, frame) -> None:
        success, jpeg = cv2.imencode(".jpg", frame)
        if success:
            self.frame = jpeg.tobytes()

    def stop(self) -> None:
        self.running = False

    def run(self) -> None:
        raise NotImplementedError


class ProcessedCamera(BaseCamera):
    """
    Camera thread for displaying the processed output video.
    """

    def __init__(self, cam_id: int, source: str, speed_factor: float = 2.0):
        cap = cv2.VideoCapture(source)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()

        delay = (1 / fps) / speed_factor if fps > 0 else 0.02
        super().__init__(
            cam_id=cam_id,
            source=source,
            default_status="Target detected",
            delay=delay
        )

    def run(self) -> None:
        if not self.cap.isOpened():
            print(f"Could not open processed camera source: {self.source}")
            return

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                break

            self.frame_count += 1
            self.encode_frame(frame)
            time.sleep(self.delay)

        self.cap.release()


class SimpleCamera(BaseCamera):
    """
    Camera thread for displaying regular input videos without processing.
    """

    def __init__(self, cam_id: int, source: str):
        cap = cv2.VideoCapture(source)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()

        delay = 1 / fps if fps > 0 else 0.04
        super().__init__(
            cam_id=cam_id,
            source=source,
            default_status="No target",
            delay=delay
        )

    def run(self) -> None:
        if not self.cap.isOpened():
            print(f"Could not open simple camera source: {self.source}")
            return

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                break

            self.frame_count += 1
            self.encode_frame(frame)
            time.sleep(self.delay)

        self.cap.release()


def generate_frames(cam_id: int) -> Generator[bytes, None, None]:
    """
    Stream JPEG frames for a given camera as multipart HTTP response.
    """
    global system

    if system is None:
        return

    if cam_id < 1 or cam_id > len(system.cameras):
        return

    cam = system.cameras[cam_id - 1]

    while True:
        if cam.frame is not None:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + cam.frame + b"\r\n"
            )
        else:
            time.sleep(0.01)


@app.route("/")
def index():
    return render_template("index.html", camera_status=camera_status)


@app.route("/video/<int:cam_id>")
def video_feed(cam_id: int):
    return Response(
        generate_frames(cam_id),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


class SystemManager:
    """
    Manage all camera threads in the dashboard.
    """

    def __init__(self, sources: List[str]):
        self.cameras = []

        for i, src in enumerate(sources):
            if i == 0:
                self.cameras.append(ProcessedCamera(i + 1, src, speed_factor=2.0))
            else:
                self.cameras.append(SimpleCamera(i + 1, src))

    def start(self) -> None:
        for cam in self.cameras:
            cam.start()

    def stop(self) -> None:
        for cam in self.cameras:
            cam.stop()


if __name__ == "__main__":
    sources = [
        "outputs/tracked_video.avi",
        "videos/video2.mp4",
        "videos/video3.mp4",
        "videos/video4.mp4",
    ]

    system = SystemManager(sources)
    system.start()

    socketio.run(app, host="0.0.0.0", port=5000, debug=True)