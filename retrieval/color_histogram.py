import json
import os
import pickle
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.extract_features import extract_color_histogram, extract_block_histogram

import config
from retrieval.base import BaseRetriever, RetrievalResult


class ColorHistogramRetriever(BaseRetriever):
    def __init__(self, mode="global"):
        assert mode in ("global", "block")
        self.mode = mode
        self.payload = None
        self.metadata = None

    def load(self):
        with open(config.METADATA_PATH) as f:
            self.metadata = json.load(f)
        fname = "color_global.pkl" if self.mode == "global" else "color_block.pkl"
        with open(os.path.join(config.INDEX_DIR, fname), "rb") as f:
            self.payload = pickle.load(f)

    def _extract(self, img_path):
        if self.mode == "global":
            return extract_color_histogram(img_path)
        return extract_block_histogram(img_path)

    def _extract_region(self, img_path, region):
        img = Image.open(img_path).convert("RGB")
        crop = img.crop(region)
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            crop.save(tmp.name)
            return self._extract(tmp.name)

    def query(self, query_img_path, top_k=config.TOP_K, region=None):
        q_vec = self._extract_region(query_img_path, region) if region else self._extract(query_img_path)

        matrix = self.payload["hist_matrix"]
        row_to_id = self.payload["row_to_id"]

        scores = np.array([
            cv2.compareHist(q_vec, matrix[i], cv2.HISTCMP_CORREL)
            for i in range(len(row_to_id))
        ], dtype=np.float32)

        top_rows = np.argpartition(-scores, min(top_k, len(scores) - 1))[:top_k]
        top_rows = top_rows[np.argsort(-scores[top_rows])]

        return [
            RetrievalResult(
                img_id=row_to_id[row],
                score=float(scores[row]),
                path=self.metadata[str(row_to_id[row])]["path"],
                rank=rank,
            )
            for rank, row in enumerate(top_rows)
        ]
