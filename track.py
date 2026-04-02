from typing import List, Dict, Any
from deep_sort_realtime.deepsort_tracker import DeepSort


class PersonTracker:
    """Wrapper around DeepSort for person tracking."""

    def __init__(self, max_age: int = 30):
        self.tracker = DeepSort(max_age=max_age)

    def update(self, detections: List[Dict[str, Any]], frame) -> List[Dict[str, int]]:
        """
        Update tracker with new detections.
        """
        if not detections:
            return []

        dets = [
            [[det["x1"], det["y1"], det["x2"], det["y2"]], det["conf"], det["cls"]]
            for det in detections
        ]

        tracks = self.tracker.update_tracks(dets, frame=frame)

        results = []
        for track in tracks:
            if not track.is_confirmed():
                continue

            x1, y1, x2, y2 = track.to_ltrb()
            results.append({
                "id": track.track_id,
                "x1": int(x1),
                "y1": int(y1),
                "x2": int(x2),
                "y2": int(y2),
            })

        return results