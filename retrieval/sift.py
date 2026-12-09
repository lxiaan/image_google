import json
import os
import pickle
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

import config
from retrieval.base import BaseRetriever, RetrievalResult


class SIFTRetriever(BaseRetriever):
    def __init__(self):
        self.payload = None
        self.metadata = None

    def load(self):
        with open(config.METADATA_PATH) as f:
            self.metadata = json.load(f)
        with open(os.path.join(config.INDEX_DIR, "sift_descriptors.pkl"), "rb") as f:
            self.payload = pickle.load(f)

    def _extract(self, img):
        arr = np.array(img.convert("RGB"))[:, :, ::-1]
        gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        sift = cv2.SIFT_create(nfeatures=500)
        kps, desc = sift.detectAndCompute(gray, None)
        if not kps:
            return np.zeros((0, 2), dtype=np.float32), None
        kp_pts = np.array([(kp.pt[0], kp.pt[1]) for kp in kps], dtype=np.float32)
        return kp_pts, desc

    def _ransac_inliers(self, q_desc, q_pts, c_desc, c_pts):
        """Lowe ratio + RANSAC homography. Score = geometrically consistent match count."""
        if q_desc is None or c_desc is None or len(q_desc) < 4 or len(c_desc) < 4:
            return 0
        matcher = cv2.FlannBasedMatcher(
            {"algorithm": 1, "trees": 5}, {"checks": 50}
        )
        matches = matcher.knnMatch(
            q_desc.astype(np.float32),
            c_desc.astype(np.float32),
            k=2,
        )
        good = [m for pair in matches if len(pair) == 2
                for m, n in [pair] if m.distance < 0.75 * n.distance]
        if len(good) < 4:
            return 0
        src = np.float32([q_pts[m.queryIdx] for m in good]).reshape(-1, 1, 2)
        dst = np.float32([c_pts[m.trainIdx] for m in good]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if H is None:
            return 0
        return int(mask.sum())

    def query(self, query_img_path, top_k=config.TOP_K, region=None):
        img = self._crop(query_img_path, region)
        q_pts, q_desc = self._extract(img)

        # pure SIFT: match against every DB image
        candidate_ids = list(self.payload.keys())

        def score_candidate(img_id):
            entry = self.payload.get(img_id, {})
            kp_list = entry.get("kp", [])
            c_desc = entry.get("desc")
            if not kp_list or c_desc is None:
                return 0
            c_pts = np.array([(k[0], k[1]) for k in kp_list], dtype=np.float32)
            return self._ransac_inliers(q_desc, q_pts, c_desc, c_pts)

        with ThreadPoolExecutor(max_workers=8) as ex:
            scores_list = list(ex.map(score_candidate, candidate_ids))

        paired = sorted(zip(scores_list, candidate_ids), reverse=True)[:top_k]

        return [
            RetrievalResult(
                img_id=img_id,
                score=float(score),
                path=self.metadata[str(img_id)]["path"],
                rank=rank,
            )
            for rank, (score, img_id) in enumerate(paired)
        ]
