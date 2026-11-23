"""
Color histogram retrievers backed by Jason's extract_features.py functions.
Supports both global and block-based variants.
"""
import json
import os
import pickle
import sys
from typing import List, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.extract_features import extract_color_histogram, extract_block_histogram

import config
from retrieval.base import BaseRetriever, RetrievalResult


class ColorHistogramRetriever(BaseRetriever):
    def __init__(self, mode: str = "global"):
        assert mode in ("global", "block")
        self.mode = mode
        self.name = f"color_{mode}"
        self.payload = None
        self.metadata = None
        self.cluster_payload = None

    def load(self) -> None:
        with open(config.METADATA_PATH) as f:
            self.metadata = json.load(f)
        fname = "color_global.pkl" if self.mode == "global" else "color_block.pkl"
        with open(os.path.join(config.INDEX_DIR, fname), "rb") as f:
            self.payload = pickle.load(f)
        with open(os.path.join(config.INDEX_DIR, "clusters_kmeans.pkl"), "rb") as f:
            self.cluster_payload = pickle.load(f)

    def _extract(self, img_path: str) -> np.ndarray:
        if self.mode == "global":
            return extract_color_histogram(img_path)
        return extract_block_histogram(img_path)

    def _extract_region(self, img_path: str, region: Tuple[int, int, int, int]) -> np.ndarray:
        import tempfile
        from PIL import Image
        img = Image.open(img_path).convert("RGB")
        x1, y1, x2, y2 = region
        crop = img.crop((x1, y1, x2, y2))
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            crop.save(tmp.name)
            return self._extract(tmp.name)

    def query(
        self,
        query_img_path: str,
        top_k: int = config.TOP_K,
        region: Optional[Tuple[int, int, int, int]] = None,
    ) -> List[RetrievalResult]:
        if region:
            q_vec = self._extract_region(query_img_path, region)
        else:
            q_vec = self._extract(query_img_path)

        matrix   = self.payload["hist_matrix"]
        row_to_id = self.payload["row_to_id"]

        # Use same similarity metric as Jason's src/search.py (HISTCMP_CORREL)
        scores = np.array([
            cv2.compareHist(q_vec, matrix[i], cv2.HISTCMP_CORREL)
            for i in range(len(row_to_id))
        ], dtype=np.float32)

        top_rows = np.argpartition(-scores, min(top_k, len(scores) - 1))[:top_k]
        top_rows = top_rows[np.argsort(-scores[top_rows])]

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
