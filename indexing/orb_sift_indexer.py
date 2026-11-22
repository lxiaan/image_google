import os
import pickle

import cv2
import numpy as np
from tqdm import tqdm

import config


def _serialize_kps(kps):
    return [(kp.pt[0], kp.pt[1], kp.size, kp.angle, kp.response) for kp in kps]


class ORBSIFTIndexer:
    def __init__(self):
        self._path = os.path.join(config.INDEX_DIR, "orb_descriptors.pkl")

    def extract_orb(self, img_path: str):
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return [], None
        orb = cv2.ORB_create(nfeatures=500)
        kps, desc = orb.detectAndCompute(img, None)
        return _serialize_kps(kps), desc  # desc: (M, 32) uint8

    def extract_sift(self, img_path: str):
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return [], None
        sift = cv2.SIFT_create(nfeatures=500)
        kps, desc = sift.detectAndCompute(img, None)
        return _serialize_kps(kps), desc  # desc: (M, 128) float32

    def build(self, metadata: dict) -> None:
        os.makedirs(config.INDEX_DIR, exist_ok=True)
        ids = [int(k) for k in sorted(metadata, key=lambda x: int(x))]
        orb_data  = {}
        sift_data = {}

        for img_id in tqdm(ids, desc="ORB+SIFT extraction"):
            p = os.path.join(config.BASE_DIR, metadata[str(img_id)]["path"])
            kps_o, desc_o = self.extract_orb(p)
            kps_s, desc_s = self.extract_sift(p)
            orb_data[img_id]  = {"kp": kps_o, "desc": desc_o}
            sift_data[img_id] = {"kp": kps_s, "desc": desc_s}

        payload = {"orb": orb_data, "sift": sift_data}
        with open(self._path, "wb") as f:
            pickle.dump(payload, f)
        print(f"ORB/SIFT index: {len(ids)} images → {self._path}")

    def already_built(self) -> bool:
        return os.path.exists(self._path)
