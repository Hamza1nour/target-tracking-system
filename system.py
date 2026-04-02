import threading
from typing import List

import cv2
from deepface import DeepFace

from src.main import extract_box_coordinates, is_target, load_target_embeddings
from src.utils.config import (
    TARGET_PATH,
    VIDEO_PATH,
    FRAME_INTERVAL,
    MODEL_NAME,
    DETECTOR_BACKEND,
    FACE_THRESHOLD,
)


class CameraStream(threading.Thread):
    """
    Process a single camera/video source:
    - detect target face every FRAME_INTERVAL frames
    - initialize CSRT tracker when target is found
    - continue tracking between detections
    """

    def __init__(self, cam_id: int, source: str, target_embeddings: List[List[float]]):
        super().__init__(daemon=True)
        self.cam_id = cam_id
        self.source = source
        self.cap = cv2.VideoCapture(source)
        self.target_embeddings = target_embeddings

        self.tracking = False
        self.tracker = None
        self.frame_count = 0
        self.running = True

    def stop(self) -> None:
        self.running = False

    def run(self) -> None:
        if not self.cap.isOpened():
            print(f"Could not open source for Camera {self.cam_id}: {self.source}")
            return

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                break

            self.frame_count += 1

            if self.tracking and self.tracker is not None:
                success, box = self.tracker.update(frame)

                if success:
                    x, y, w, h = map(int, box)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        f"TARGET (Camera {self.cam_id})",
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 255, 0),
                        2
                    )
                else:
                    self.tracking = False
                    self.tracker = None

            if not self.tracking and self.frame_count % FRAME_INTERVAL == 0:
                try:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    reps = DeepFace.represent(
                        rgb_frame,
                        model_name=MODEL_NAME,
                        detector_backend=DETECTOR_BACKEND
                    )

                    best_sim = 0.0
                    best_box = None

                    for rep in reps:
                        emb = rep["embedding"]
                        box = rep["facial_area"]
                        matched, sim = is_target(
                            emb,
                            self.target_embeddings,
                            threshold=FACE_THRESHOLD
                        )

                        if matched and sim > best_sim:
                            best_sim = sim
                            best_box = box

                    coords = extract_box_coordinates(best_box)

                    if coords is not None:
                        x, y, w, h = coords

                        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                        cv2.putText(
                            frame,
                            f"TARGET DETECTED (Camera {self.cam_id})",
                            (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.9,
                            (0, 0, 255),
                            2
                        )

                        self.tracker = cv2.TrackerCSRT_create()
                        self.tracker.init(frame, (x, y, w, h))
                        self.tracking = True

                        print(f"Target detected in Camera {self.cam_id}")

                except Exception as e:
                    print(f"Camera {self.cam_id} detection error: {e}")

            cv2.imshow(f"Camera {self.cam_id}", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                self.stop()
                break

        self.cap.release()
        cv2.destroyAllWindows()


class SystemManager:
    """
    Manage multiple camera streams using shared target embeddings.
    """

    def __init__(self, sources: List[str]):
        self.target_embeddings = load_target_embeddings(TARGET_PATH)
        self.cameras = [
            CameraStream(i + 1, src, self.target_embeddings)
            for i, src in enumerate(sources)
        ]

    def start(self) -> None:
        for cam in self.cameras:
            cam.start()

    def stop(self) -> None:
        for cam in self.cameras:
            cam.stop()


if __name__ == "__main__":
    sources = [
        VIDEO_PATH,
    ]

    system = SystemManager(sources)
    system.start()