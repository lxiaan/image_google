import json
import os
import pickle
from typing import List, Optional, Tuple

import faiss
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

import config
from indexing.cluster_indexer import ClusterIndexer
from retrieval.base import BaseRetriever, RetrievalResult


class DINOv2Retriever(BaseRetriever):
    name = "dino"

    def __init__(self):
        self.model = None
        self.processor = None
        self.index = None
        self.meta = None
        self.cluster_payload = None
        self.metadata = None

    def load(self) -> None:
        with open(config.METADATA_PATH) as f:
            self.metadata = json.load(f)

        self.index = faiss.read_index(os.path.join(config.INDEX_DIR, "faiss_dino.index"))
        with open(os.path.join(config.INDEX_DIR, "faiss_dino.meta.pkl"), "rb") as f:
            self.meta = pickle.load(f)

        ci = ClusterIndexer()
        self.cluster_payload = ci.load()

        print("Loading DINOv2-small …")
        self.processor = AutoImageProcessor.from_pretrained(config.DINO_MODEL)
        self.model = AutoModel.from_pretrained(config.DINO_MODEL)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = self.model.to(self.device).eval()

    def _embed(self, img: Image.Image) -> np.ndarray:
        inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            emb = outputs.last_hidden_state[0, 0].cpu().numpy().astype(np.float32)
        norm = np.linalg.norm(emb)
        return emb / (norm + 1e-8)

    def query(
        self,
        query_img_path: str,
        top_k: int = config.TOP_K,
        region: Optional[Tuple[int, int, int, int]] = None,
    ) -> List[RetrievalResult]:
        img = self._crop(query_img_path, region)
        emb = self._embed(img)

        cluster_id = ClusterIndexer().predict_cluster(emb, self.cluster_payload)

        scores, rows = self.index.search(emb.reshape(1, -1), top_k)
        results = []
        for rank, (row, score) in enumerate(zip(rows[0], scores[0])):
            if row < 0:
                continue
            img_id = self.meta["row_to_id"][row]
            results.append(RetrievalResult(
                img_id=img_id,
                score=float(score),
                path=self.metadata[str(img_id)]["path"],
                cluster_id=self.cluster_payload["assignments"].get(img_id, -1),
                rank=rank,
            ))
        return results
