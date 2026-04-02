import os
import json
from typing import List, Tuple, Optional

import cv2
from deepface import DeepFace
from sklearn.metrics.pairwise import cosine_similarity

from src.utils.config import (
    VIDEO_PATH,
    OUTPUT_PATH,
    TARGET_PATH,
    FACE_THRESHOLD,
    FRAME_INTERVAL,
    MODEL_NAME,
    DETECTOR_BACKEND,
)


def load_target_embeddings(
    target_folder: str,
    model_name: str = MODEL_NAME
) -> List[List[float]]:
    """
    Load target images from a folder and extract face embeddings.
    """
    embeddings = []

    if not os.path.exists(target_folder):
        print(f"Target folder not found: {target_folder}")
        return embeddings

    for fname in os.listdir(target_folder):
        path = os.path.join(target_folder, fname)

        if not os.path.isfile(path):
            continue

        try:
            reps = DeepFace.represent(
                img_path=path,
                model_name=model_name,
                detector_backend=DETECTOR_BACKEND
            )

            if reps and "embedding" in reps[0]:
                embeddings.append(reps[0]["embedding"])
                print(f"Target embedding loaded: {fname}")

        except Exception as e:
            print(f"Error loading target image '{fname}': {e}")

    return embeddings


def is_target(
    face_emb: List[float],
    target_embeddings: List[List[float]],
    threshold: float = FACE_THRESHOLD
) -> Tuple[bool, float]:
    """
    Compare a face embedding against all target embeddings.
    Returns:
        (is_match, max_similarity)
    """
    if not target_embeddings:
        return False, 0.0

    sims = cosine_similarity([face_emb], target_embeddings)
    max_sim = float(sims.max())

    return max_sim > threshold, max_sim


def preprocess_target_video(
    video_path: str = VIDEO_PATH,
    output_path: str = "preprocessed.json"
) -> List[dict]:
    """
    Run face matching on the whole video once and save results to JSON.
    """
    target_embeddings = load_target_embeddings(TARGET_PATH, model_name=MODEL_NAME)
    if not target_embeddings:
        print("No target embeddings loaded.")
        return []

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Could not open video: {video_path}")
        return []

    frame_count = 0
    results = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            reps = DeepFace.represent(
                rgb_frame,
                model_name=MODEL_NAME,
                detector_backend=DETECTOR_BACKEND
            )

            for rep in reps:
                emb = rep["embedding"]
                box = rep["facial_area"]
                matched, sim = is_target(
                    emb,
                    target_embeddings,
                    threshold=FACE_THRESHOLD
                )

                if matched:
                    results.append({
                        "frame": frame_count,
                        "box": box,
                        "similarity": sim
                    })

        except Exception as e:
            print(f"Frame {frame_count}: {e}")

    cap.release()

    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)

    print(f"Preprocessing complete. Results saved to: {output_path}")
    return results


def extract_box_coordinates(box) -> Optional[Tuple[int, int, int, int]]:
    """
    Convert DeepFace facial_area output into (x, y, w, h).
    """
    if box is None:
        return None

    if isinstance(box, dict):
        return (
            int(box["x"]),
            int(box["y"]),
            int(box["w"]),
            int(box["h"]),
        )

    try:
        x, y, w, h = map(int, box)
        return x, y, w, h
    except Exception:
        return None


def main() -> None:
    """
    Main runtime:
    - loads target embeddings
    - scans frames every FRAME_INTERVAL
    - initializes tracker when target is found
    - tracks target in between detections
    """
    target_embeddings = load_target_embeddings(TARGET_PATH, model_name=MODEL_NAME)
    if not target_embeddings:
        print("No target embeddings loaded.")
        return

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Could not open video: {VIDEO_PATH}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter(
        OUTPUT_PATH,
        cv2.VideoWriter_fourcc(*"XVID"),
        fps,
        (width, height)
    )

    print(f"Video opened: {VIDEO_PATH}")

    tracker = None
    tracking = False
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        if tracking and tracker is not None:
            success, box = tracker.update(frame)

            if success:
                x, y, w, h = map(int, box)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    "TARGET (tracking)",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2
                )
            else:
                tracking = False
                tracker = None

        if not tracking and frame_count % FRAME_INTERVAL == 0:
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
                        target_embeddings,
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
                        "TARGET",
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 0, 255),
                        2
                    )

                    tracker = cv2.TrackerCSRT_create()
                    tracker.init(frame, (x, y, w, h))
                    tracking = True

            except Exception as e:
                print(f"Frame {frame_count}: {e}")

        cv2.imshow("Tracking", frame)
        out.write(frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print(f"Output saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()