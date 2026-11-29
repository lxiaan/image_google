"""
VLAD (Vector of Locally Aggregated Descriptors) — Jégou et al. 2010.

For each image:
  1. Assign every SIFT descriptor to its nearest of K cluster centers (visual words)
  2. For each cluster, accumulate the sum of (descriptor - center) residuals
  3. Flatten K blocks of 128-dim residuals into one K*128-dim vector
  4. Intra-normalize each block (L2), then L2-normalize globally
  5. PCA-reduce to VLAD_DIM_FINAL dim for fast retrieval + smaller storage

Reuses the SIFT descriptors already stored in orb_descriptors.pkl.
"""
import os
import pickle

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from tqdm import tqdm

import config


def encode_vlad(descriptors: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """
    descriptors: (M, 128) SIFT descriptors for one image
    centers:     (K, 128) visual-word centroids
    Returns:     (K*128,) float32 VLAD vector, intra+globally L2-normalized
    """
    K, D = centers.shape
    if descriptors is None or len(descriptors) == 0:
        return np.zeros(K * D, dtype=np.float32)

    desc = descriptors.astype(np.float32)
    dists = cdist(desc, centers)
    assignments = dists.argmin(axis=1)

    vlad = np.zeros((K, D), dtype=np.float32)
    for k in range(K):
        mask = assignments == k
        if mask.any():
            vlad[k] = (desc[mask] - centers[k]).sum(axis=0)

    # intra-normalization (per-block L2)
    norms = np.linalg.norm(vlad, axis=1, keepdims=True)
    norms[norms == 0] = 1
    vlad = vlad / norms

    vlad = vlad.flatten()

    # global L2
    g = np.linalg.norm(vlad)
    if g > 0:
        vlad /= g

    return vlad.astype(np.float32)


class VLADIndexer:
    def __init__(self):
        self._path = os.path.join(config.INDEX_DIR, "vlad.pkl")

    def build(self, metadata: dict) -> None:
        os.makedirs(config.INDEX_DIR, exist_ok=True)

        sift_path = os.path.join(config.INDEX_DIR, "orb_descriptors.pkl")
        if not os.path.exists(sift_path):
            raise RuntimeError(
                "VLAD depends on orb_descriptors.pkl — run ORB/SIFT indexer first."
            )
        with open(sift_path, "rb") as f:
            sift_data = pickle.load(f)["sift"]

        ids = [int(k) for k in sorted(metadata, key=lambda x: int(x))]
        rng = np.random.default_rng(42)

        # 1) Sample descriptors for center training
        print("Sampling SIFT descriptors for vocabulary training …")
        sample = []
        for img_id in tqdm(ids, desc="Sampling"):
            desc = sift_data.get(img_id, {}).get("desc")
            if desc is None or len(desc) == 0:
                continue
            take = min(config.VLAD_SAMPLE_PER_IMG, len(desc))
            idx = rng.choice(len(desc), size=take, replace=False)
            sample.append(desc[idx])
        sample = np.vstack(sample).astype(np.float32)
        print(f"Training on {len(sample):,} descriptors")

        # 2) Train K-means centers
        print(f"Clustering → K={config.VLAD_K} visual words …")
        kmeans = MiniBatchKMeans(
            n_clusters=config.VLAD_K,
            batch_size=1024,
            random_state=42,
            n_init=3,
        )
        kmeans.fit(sample)
        centers = kmeans.cluster_centers_.astype(np.float32)

        # 3) Encode all images
        print("Encoding VLAD vectors …")
        raw = np.zeros((len(ids), config.VLAD_K * 128), dtype=np.float32)
        for row, img_id in enumerate(tqdm(ids, desc="VLAD encoding")):
            desc = sift_data.get(img_id, {}).get("desc")
            raw[row] = encode_vlad(desc, centers)

        # 4) PCA to VLAD_DIM_FINAL with whitening
        print(f"PCA {config.VLAD_K * 128} → {config.VLAD_DIM_FINAL} dim …")
        pca = PCA(n_components=config.VLAD_DIM_FINAL, whiten=True)
        reduced = pca.fit_transform(raw).astype(np.float32)

        # L2-normalize again after PCA (cosine = dot product)
        norms = np.linalg.norm(reduced, axis=1, keepdims=True)
        norms[norms == 0] = 1
        reduced = reduced / norms

        payload = {
            "centers": centers,
            "pca": pca,
            "vlad_matrix": reduced,
            "row_to_id": ids,
            "id_to_row": {img_id: row for row, img_id in enumerate(ids)},
        }
        with open(self._path, "wb") as f:
            pickle.dump(payload, f)
        print(f"VLAD index: {len(ids)} vectors → {self._path}")

    def already_built(self) -> bool:
        return os.path.exists(self._path)
