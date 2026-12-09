import json
import os
import pickle

import cv2
import numpy as np

import config
from indexing.vlad_indexer import encode_vlad
from retrieval.base import BaseRetriever, RetrievalResult


class VLADRetriever(BaseRetriever):
    def __init__(self):
        self.payload = None
        self.metadata = None

    def load(self):
        with open(config.METADATA_PATH) as f:
            self.metadata = json.load(f)
        with open(os.path.join(config.INDEX_DIR, "vlad.pkl"), "rb") as f:
            self.payload = pickle.load(f)

    def _extract_sift(self, img):
        arr = np.array(img.convert("RGB"))[:, :, ::-1]
        gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        sift = cv2.SIFT_create(nfeatures=500)
        _, desc = sift.detectAndCompute(gray, None)
        return desc

    def query(self, query_img_path, top_k=config.TOP_K, region=None):
        img = self._crop(query_img_path, region)
        desc = self._extract_sift(img)

        raw = encode_vlad(desc, self.payload["centers"])
        reduced = self.payload["pca"].transform(raw.reshape(1, -1))[0].astype(np.float32)
        n = np.linalg.norm(reduced)
        if n > 0:
            reduced /= n

        matrix = self.payload["vlad_matrix"]
        row_to_id = self.payload["row_to_id"]
        scores = matrix @ reduced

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
