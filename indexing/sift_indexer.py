import os
import pickle

import cv2
import numpy as np
from tqdm import tqdm

import config


def _serialize_kps(kps):
    return [(kp.pt[0], kp.pt[1], kp.size, kp.angle, kp.response) for kp in kps]


class SIFTIndexer:
    def __init__(self):
        self._path = os.path.join(config.INDEX_DIR, "sift_descriptors.pkl")

    def extract(self, img_path):
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return [], None
        sift = cv2.SIFT_create(nfeatures=500)
        kps, desc = sift.detectAndCompute(img, None)
        return _serialize_kps(kps), desc

    def build(self, metadata):
        os.makedirs(config.INDEX_DIR, exist_ok=True)
        ids = [int(k) for k in sorted(metadata, key=lambda x: int(x))]
        data = {}

        for img_id in tqdm(ids, desc="SIFT extraction"):
            p = os.path.join(config.BASE_DIR, metadata[str(img_id)]["path"])
            kps, desc = self.extract(p)
            data[img_id] = {"kp": kps, "desc": desc}

        with open(self._path, "wb") as f:
            pickle.dump(data, f)
        print(f"SIFT index: {len(ids)} images → {self._path}")

    def already_built(self):
        return os.path.exists(self._path)
