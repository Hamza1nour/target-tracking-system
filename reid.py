import os
from typing import List

import cv2
import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort

from src.utils.config import TARGET_PATH, FACE_THRESHOLD


class TargetReID:
    """
    Target re-identification using DeepSort's internal embedder.
    Loads reference images from TARGET_PATH and compares crops
    using embedding distance.
    """

    def __init__(self, target_folder: str = TARGET_PATH, max_age: int = 30):
        self.tracker = DeepSort(max_age=max_age)
        self.embedder = self.tracker.embedder
        self.target_embeddings = self._load_target_embeddings(target_folder)

    def _fix_image(self, img):
        """
        Convert image to RGB uint8 format expected by the embedder.
        """
        if img is None or img.size == 0:
            return None

        if len(img.shape) == 2 or (len(img.shape) == 3 and img.shape[2] == 1):
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        return img.astype(np.uint8)

    def _load_target_embeddings(self, folder: str) -> List[np.ndarray]:
        """
        Load all target images from the folder and extract embeddings.
        """
        embeddings = []

        if not os.path.exists(folder):
            print(f"Target folder not found: {folder}")
            return embeddings

        for fname in os.listdir(folder):
            path = os.path.join(folder, fname)

            if not os.path.isfile(path):
                continue

            img = cv2.imread(path)
            img = self._fix_image(img)

            if img is None:
                print(f"Skipping invalid image: {fname}")
                continue

            try:
                emb_list = self.embedder.predict([img])

                if emb_list is not None and len(emb_list) > 0:
                    embeddings.append(emb_list[0])
                    print(f"Target embedding loaded: {fname}")

            except Exception as e:
                print(f"Error processing target image '{fname}': {e}")

        return embeddings

    def is_target(self, frame_crop, threshold: float = FACE_THRESHOLD) -> bool:
        """
        Check whether a cropped image matches any target embedding.
        """
        if not self.target_embeddings:
            return False

        frame_crop = self._fix_image(frame_crop)
        if frame_crop is None:
            return False

        try:
            emb_list = self.embedder.predict([frame_crop])
            if emb_list is None or len(emb_list) == 0:
                return False

            emb = emb_list[0]

            for target_emb in self.target_embeddings:
                dist = np.linalg.norm(emb - target_emb)
                if dist < threshold:
                    return True

        except Exception as e:
            print(f"ReID error: {e}")

        return False