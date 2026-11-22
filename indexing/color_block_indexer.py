import os
import pickle

import cv2
import numpy as np
from tqdm import tqdm

import config

_GRID = config.COLOR_BLOCKS  # 4×4 = 16 blocks


class ColorBlockIndexer:
    def __init__(self):
        self._path = os.path.join(config.INDEX_DIR, "color_block.pkl")

    def extract(self, img_path: str) -> np.ndarray:
        img = cv2.imread(img_path)
        if img is None:
            return np.zeros(_GRID * _GRID * config.COLOR_BINS * 3, dtype=np.float32)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, w = hsv.shape[:2]
        bh, bw = h // _GRID, w // _GRID
        parts = []
        for r in range(_GRID):
            for c in range(_GRID):
                block = hsv[r*bh:(r+1)*bh, c*bw:(c+1)*bw]
                for ch in range(3):
                    hist = cv2.calcHist([block], [ch], None, [config.COLOR_BINS], [0, 256])
                    parts.append(hist.flatten())
        vec = np.concatenate(parts).astype(np.float32)
        norm = vec.sum()
        return vec / (norm + 1e-8)

    def build(self, metadata: dict) -> None:
        os.makedirs(config.INDEX_DIR, exist_ok=True)
        ids = [int(k) for k in sorted(metadata, key=lambda x: int(x))]
        dim = _GRID * _GRID * config.COLOR_BINS * 3
        matrix = np.zeros((len(ids), dim), dtype=np.float32)

        for row, img_id in enumerate(tqdm(ids, desc="Block color hist")):
            p = os.path.join(config.BASE_DIR, metadata[str(img_id)]["path"])
            matrix[row] = self.extract(p)

        payload = {
            "hist_matrix": matrix,
            "row_to_id": ids,
            "id_to_row": {img_id: row for row, img_id in enumerate(ids)},
        }
        with open(self._path, "wb") as f:
            pickle.dump(payload, f)
        print(f"Block color index: {len(ids)} images → {self._path}")

    def already_built(self) -> bool:
        return os.path.exists(self._path)
