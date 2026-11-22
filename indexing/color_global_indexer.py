import os
import pickle

import cv2
import numpy as np
from tqdm import tqdm

import config


class ColorGlobalIndexer:
    def __init__(self):
        self._path = os.path.join(config.INDEX_DIR, "color_global.pkl")

    def extract(self, img_path: str) -> np.ndarray:
        img = cv2.imread(img_path)
        if img is None:
            return np.zeros(config.COLOR_BINS * 3, dtype=np.float32)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hists = []
        for ch in range(3):
            h = cv2.calcHist([hsv], [ch], None, [config.COLOR_BINS], [0, 256])
            hists.append(h.flatten())
        vec = np.concatenate(hists).astype(np.float32)
        norm = vec.sum()
        return vec / (norm + 1e-8)

    def build(self, metadata: dict) -> None:
        os.makedirs(config.INDEX_DIR, exist_ok=True)
        ids = [int(k) for k in sorted(metadata, key=lambda x: int(x))]
        dim = config.COLOR_BINS * 3
        matrix = np.zeros((len(ids), dim), dtype=np.float32)

        for row, img_id in enumerate(tqdm(ids, desc="Global color hist")):
            p = os.path.join(config.BASE_DIR, metadata[str(img_id)]["path"])
            matrix[row] = self.extract(p)

        payload = {
            "hist_matrix": matrix,
            "row_to_id": ids,
            "id_to_row": {img_id: row for row, img_id in enumerate(ids)},
        }
        with open(self._path, "wb") as f:
            pickle.dump(payload, f)
        print(f"Global color index: {len(ids)} images → {self._path}")

    def already_built(self) -> bool:
        return os.path.exists(self._path)
