import os
import pickle

import numpy as np
from sklearn.cluster import MiniBatchKMeans

import config


class ClusterIndexer:
    def __init__(self):
        self._path = os.path.join(config.INDEX_DIR, "clusters_kmeans.pkl")

    def build(self, metadata: dict, embeddings: np.ndarray,
              row_to_id: list, k: int = config.CLUSTER_K) -> None:
        os.makedirs(config.INDEX_DIR, exist_ok=True)

        kmeans = MiniBatchKMeans(n_clusters=k, random_state=42, n_init=3)
        kmeans.fit(embeddings)
        labels = kmeans.labels_

        assignments = {}        # img_id → cluster_id
        cluster_members = {c: [] for c in range(k)}

        for row, img_id in enumerate(row_to_id):
            c = int(labels[row])
            assignments[img_id] = c
            cluster_members[c].append(img_id)

        # representative = image closest to centroid
        centroids = kmeans.cluster_centers_.astype(np.float32)
        representatives = {}
        for c in range(k):
            members = cluster_members[c]
            if not members:
                continue
            rows = [row_to_id.index(m) for m in members]
            vecs = embeddings[rows]
            dists = np.linalg.norm(vecs - centroids[c], axis=1)
            representatives[c] = members[int(np.argmin(dists))]

        payload = {
            "model": kmeans,
            "assignments": assignments,
            "cluster_members": cluster_members,
            "cluster_representatives": representatives,
            "centroids": centroids,
        }
        with open(self._path, "wb") as f:
            pickle.dump(payload, f)

        print(f"Clusters: {k} clusters over {len(row_to_id)} images → {self._path}")

    def already_built(self) -> bool:
        return os.path.exists(self._path)

    def load(self) -> dict:
        with open(self._path, "rb") as f:
            return pickle.load(f)

    def predict_cluster(self, embedding: np.ndarray, payload: dict) -> int:
        """embedding: (384,) L2-normalized float32."""
        return int(payload["model"].predict(embedding.reshape(1, -1))[0])
