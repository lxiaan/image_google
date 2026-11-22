import json
import os
import pickle
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Tuple

import cv2
import numpy as np

import config
from retrieval.base import BaseRetriever, RetrievalResult


def _serialize_kps(kps):
    return [(kp.pt[0], kp.pt[1], kp.size, kp.angle, kp.response) for kp in kps]


class ORBSIFTRetriever(BaseRetriever):
    def __init__(self, feature_type: str = "orb"):
        assert feature_type in ("orb", "sift")
        self.feature_type = feature_type
        self.name = feature_type
        self.payload = None
        self.metadata = None
        self.cluster_payload = None
        self._color_retriever = None

    def load(self) -> None:
        with open(config.METADATA_PATH) as f:
            self.metadata = json.load(f)
        with open(os.path.join(config.INDEX_DIR, "orb_descriptors.pkl"), "rb") as f:
            self.payload = pickle.load(f)
        with open(os.path.join(config.INDEX_DIR, "clusters_kmeans.pkl"), "rb") as f:
            self.cluster_payload = pickle.load(f)

        # lazy import to avoid circular dep
        from retrieval.color_global import ColorGlobalRetriever
        self._color_retriever = ColorGlobalRetriever()
        self._color_retriever.load()

    def _extract(self, img) -> np.ndarray:
        arr = np.array(img.convert("RGB"))[:, :, ::-1]
        gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        if self.feature_type == "orb":
            det = cv2.ORB_create(nfeatures=500)
        else:
            det = cv2.SIFT_create(nfeatures=500)
        _, desc = det.detectAndCompute(gray, None)
        return desc

    def _match_score(self, desc1: np.ndarray, desc2: np.ndarray) -> float:
        if desc1 is None or desc2 is None or len(desc1) == 0 or len(desc2) == 0:
            return 0.0
        if self.feature_type == "orb":
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = matcher.match(desc1, desc2)
            good = [m for m in matches if m.distance < 50]
        else:
            matcher = cv2.FlannBasedMatcher(
                {"algorithm": 1, "trees": 5}, {"checks": 50}
            )
            if len(desc1) < 2 or len(desc2) < 2:
                return 0.0
            matches = matcher.knnMatch(desc1.astype(np.float32),
                                        desc2.astype(np.float32), k=2)
            good = [m for m, n in matches if m.distance < 0.75 * n.distance]
        max_possible = min(len(desc1), len(desc2))
        return len(good) / (max_possible + 1e-8)

    def query(
        self,
        query_img_path: str,
        top_k: int = config.TOP_K,
        region: Optional[Tuple[int, int, int, int]] = None,
    ) -> List[RetrievalResult]:
        img = self._crop(query_img_path, region)
        q_desc = self._extract(img)

        # pre-filter: top-200 candidates by color similarity
        candidates = self._color_retriever.query(query_img_path, top_k=200, region=region)
        candidate_ids = [r.img_id for r in candidates]

        db = self.payload[self.feature_type]

        def score_candidate(img_id):
            entry = db.get(img_id, {})
            return self._match_score(q_desc, entry.get("desc"))

        with ThreadPoolExecutor(max_workers=8) as ex:
            scores_list = list(ex.map(score_candidate, candidate_ids))

        paired = sorted(zip(scores_list, candidate_ids), reverse=True)[:top_k]

        results = []
        for rank, (score, img_id) in enumerate(paired):
            results.append(RetrievalResult(
                img_id=img_id,
                score=float(score),
                path=self.metadata[str(img_id)]["path"],
                cluster_id=self.cluster_payload["assignments"].get(img_id, -1),
                rank=rank,
            ))
        return results
