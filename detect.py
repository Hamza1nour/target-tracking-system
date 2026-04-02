from typing import Any, Dict, List

import cv2
from ultralytics import YOLO

from src.utils.config import VIDEO_PATH, OUTPUT_PATH, YOLO_WEIGHTS, DETECT_CONF


def get_person_detections(
    model: YOLO,
    frame,
    conf_thresh: float = DETECT_CONF
) -> List[Dict[str, Any]]:
    """
    Detect persons in a frame using YOLO.

    """
    detections = []

    try:
        results = model(frame, verbose=False)

        for result in results:
            for box in result.boxes:
                cls = int(box.cls[0])

                if cls != 0:
                    continue

                conf = float(box.conf[0])
                if conf < conf_thresh:
                    continue

                x1, y1, x2, y2 = box.xyxy[0]

                detections.append({
                    "x1": int(x1),
                    "y1": int(y1),
                    "x2": int(x2),
                    "y2": int(y2),
                    "conf": conf,
                    "cls": cls,
                })

    except Exception as e:
        print(f"Detection error: {e}")

    return detections


def main() -> None:
    """
    Run person detection on the input video and save the output video.
    """
    model = YOLO(YOLO_WEIGHTS)

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Could not open video: {VIDEO_PATH}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    out = cv2.VideoWriter(
        OUTPUT_PATH,
        cv2.VideoWriter_fourcc(*"XVID"),
        fps,
        (width, height)
    )

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = get_person_detections(model, frame)

        for det in detections:
            cv2.rectangle(
                frame,
                (det["x1"], det["y1"]),
                (det["x2"], det["y2"]),
                (0, 255, 0),
                2
            )
            cv2.putText(
                frame,
                f'Person {det["conf"]:.2f}',
                (det["x1"], det["y1"] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        out.write(frame)
        cv2.imshow("Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print(f"Output saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()