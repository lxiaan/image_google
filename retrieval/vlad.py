"""
VLAD retriever. Encodes a query image into the same VLAD + PCA space built
offline by VLADIndexer, then ranks DB vectors by cosine similarity.
"""
import json
import os
import pickle
from typing import List, Optional, Tuple

import cv2
import numpy as np

import config
from indexing.vlad_indexer import encode_vlad
from retrieval.base import BaseRetriever, RetrievalResult


class VLADRetriever(BaseRetriever):
    name = "vlad"

    def __init__(self):
        self.payload = None
        self.metadata = None
        self.cluster_payload = None

    def load(self) -> None:
        with open(config.METADATA_PATH) as f:
            self.metadata = json.load(f)
        with open(os.path.join(config.INDEX_DIR, "vlad.pkl"), "rb") as f:
            self.payload = pickle.load(f)
        with open(os.path.join(config.INDEX_DIR, "clusters_kmeans.pkl"), "rb") as f:
            self.cluster_payload = pickle.load(f)

    def _extract_sift(self, img):
        arr = np.array(img.convert("RGB"))[:, :, ::-1]
        gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        sift = cv2.SIFT_create(nfeatures=500)
        _, desc = sift.detectAndCompute(gray, None)
        return desc

    def query(
        self,
        query_img_path: str,
        top_k: int = config.TOP_K,
        region: Optional[Tuple[int, int, int, int]] = None,
    ) -> List[RetrievalResult]:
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
