import json
import os
import pickle
from typing import List, Optional, Tuple

import cv2
import numpy as np

import config
from retrieval.base import BaseRetriever, RetrievalResult

_GRID = config.COLOR_BLOCKS


def _chi_squared(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    diff = query - matrix
    denom = query + matrix + 1e-8
    return 0.5 * np.sum(diff ** 2 / denom, axis=1)


class ColorBlockRetriever(BaseRetriever):
    name = "color_block"

    def __init__(self):
        self.payload = None
        self.metadata = None
        self.cluster_payload = None

    def load(self) -> None:
        with open(config.METADATA_PATH) as f:
            self.metadata = json.load(f)
        with open(os.path.join(config.INDEX_DIR, "color_block.pkl"), "rb") as f:
            self.payload = pickle.load(f)
        with open(os.path.join(config.INDEX_DIR, "clusters_kmeans.pkl"), "rb") as f:
            self.cluster_payload = pickle.load(f)

    def _extract(self, img) -> np.ndarray:
        arr = np.array(img.convert("RGB"))[:, :, ::-1]
        hsv = cv2.cvtColor(arr, cv2.COLOR_BGR2HSV)
        h, w = hsv.shape[:2]
        bh, bw = max(1, h // _GRID), max(1, w // _GRID)
        parts = []
        for r in range(_GRID):
            for c in range(_GRID):
                block = hsv[r*bh:(r+1)*bh, c*bw:(c+1)*bw]
                for ch in range(3):
                    hist = cv2.calcHist([block], [ch], None, [config.COLOR_BINS], [0, 256])
                    parts.append(hist.flatten())
        vec = np.concatenate(parts).astype(np.float32)
        return vec / (vec.sum() + 1e-8)

    def query(
        self,
        query_img_path: str,
        top_k: int = config.TOP_K,
        region: Optional[Tuple[int, int, int, int]] = None,
    ) -> List[RetrievalResult]:
        img = self._crop(query_img_path, region)
        q_vec = self._extract(img)

        matrix = self.payload["hist_matrix"]
        row_to_id = self.payload["row_to_id"]

        dists = _chi_squared(q_vec, matrix)
        scores = 1.0 / (1.0 + dists)

        top_rows = np.argpartition(dists, min(top_k, len(dists) - 1))[:top_k]
        top_rows = top_rows[np.argsort(dists[top_rows])]

        results = []
        for rank, row in enumerate(top_rows):
            img_id = row_to_id[row]
            results.append(RetrievalResult(
                img_id=img_id,
                score=float(scores[row]),
                path=self.metadata[str(img_id)]["path"],
                cluster_id=self.cluster_payload["assignments"].get(img_id, -1),
                rank=rank,
            ))
        return results
