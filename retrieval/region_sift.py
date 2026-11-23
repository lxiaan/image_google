"""
Region-based image search using SIFT + RANSAC geometric verification.

Given a cropped region of a query image, this finds database images containing
that same visual content — even if it's small, off-center, or partially occluded.

Core idea:
  1. Extract SIFT descriptors from just the cropped query region
  2. For each candidate DB image, match descriptors (Lowe ratio test)
  3. Apply RANSAC homography — real object matches form a consistent transform,
     noise matches are scattered and get rejected as outliers
  4. Score = number of RANSAC inliers (geometrically consistent matches)
  5. Return the homography so the frontend can localize *where* the object was found
"""
import json
import os
import pickle
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Tuple

import cv2
import numpy as np

import config
from retrieval.base import BaseRetriever, RetrievalResult


class RegionSIFTRetriever(BaseRetriever):
    name = "region_sift"

    def __init__(self):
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

        from retrieval.color_histogram import ColorHistogramRetriever
        self._color_retriever = ColorHistogramRetriever(mode="global")
        self._color_retriever.load()

    def _extract_sift(self, img):
        """img: PIL Image. Returns (kp_pts: (N,2) float32, desc: (N,128) float32)."""
        arr = np.array(img.convert("RGB"))[:, :, ::-1]
        gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        sift = cv2.SIFT_create(nfeatures=500)
        kps, desc = sift.detectAndCompute(gray, None)
        if not kps:
            return np.zeros((0, 2), dtype=np.float32), None
        kp_pts = np.array([(kp.pt[0], kp.pt[1]) for kp in kps], dtype=np.float32)
        return kp_pts, desc

    def _geometric_match(self, q_desc, q_pts, c_desc, c_pts):
        """Returns (inlier_count, H or None)."""
        if q_desc is None or c_desc is None or len(q_desc) < 4 or len(c_desc) < 4:
            return 0, None

        matcher = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 50})
        matches = matcher.knnMatch(
            q_desc.astype(np.float32),
            c_desc.astype(np.float32),
            k=2,
        )
        good = [m for pair in matches if len(pair) == 2
                for m, n in [pair] if m.distance < 0.75 * n.distance]

        if len(good) < 4:
            return 0, None

        src = np.float32([q_pts[m.queryIdx] for m in good]).reshape(-1, 1, 2)
        dst = np.float32([c_pts[m.trainIdx] for m in good]).reshape(-1, 1, 2)

        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if H is None:
            return 0, None

        return int(mask.sum()), H

    def _polygon(self, H, q_size):
        """Project the 4 corners of the query region through H → normalized DB coords."""
        w, h = q_size
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        warped = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
        db_w, db_h = config.IMG_SIZE
        return [[float(x) / db_w, float(y) / db_h] for x, y in warped]

    def query(
        self,
        query_img_path: str,
        top_k: int = config.TOP_K,
        region: Optional[Tuple[int, int, int, int]] = None,
    ) -> List[RetrievalResult]:
        img = self._crop(query_img_path, region)
        q_size = img.size  # (w, h)
        q_pts, q_desc = self._extract_sift(img)

        # Pre-filter candidates by color (full image, since region color might be ambiguous)
        cands = self._color_retriever.query(query_img_path, top_k=200, region=None)
        candidate_ids = [r.img_id for r in cands]

        db = self.payload["sift"]

        def score(img_id):
            entry = db.get(img_id, {})
            kp_list = entry.get("kp", [])
            c_desc  = entry.get("desc")
            if not kp_list or c_desc is None:
                return 0, None
            c_pts = np.array([(k[0], k[1]) for k in kp_list], dtype=np.float32)
            return self._geometric_match(q_desc, q_pts, c_desc, c_pts)

        with ThreadPoolExecutor(max_workers=4) as ex:
            scored = list(ex.map(score, candidate_ids))

        rows = [(inliers, img_id, (self._polygon(H, q_size) if H is not None else None))
                for img_id, (inliers, H) in zip(candidate_ids, scored)]
        rows.sort(key=lambda t: -t[0])
        rows = rows[:top_k]

        results = []
        for rank, (inliers, img_id, poly) in enumerate(rows):
            results.append(RetrievalResult(
                img_id=img_id,
                score=float(inliers),
                path=self.metadata[str(img_id)]["path"],
                cluster_id=self.cluster_payload["assignments"].get(img_id, -1),
                rank=rank,
                localization=poly,
            ))
        return results
