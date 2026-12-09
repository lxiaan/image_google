import json
import os
import pickle

import faiss
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModel

import config
from retrieval.base import BaseRetriever, RetrievalResult


class DINOv2Retriever(BaseRetriever):
    def __init__(self):
        self.model = None
        self.processor = None
        self.index = None
        self.meta = None
        self.metadata = None

    def load(self):
        with open(config.METADATA_PATH) as f:
            self.metadata = json.load(f)

        self.index = faiss.read_index(os.path.join(config.INDEX_DIR, "faiss_dino.index"))
        with open(os.path.join(config.INDEX_DIR, "faiss_dino.meta.pkl"), "rb") as f:
            self.meta = pickle.load(f)

        print("Loading DINOv2-small …")
        self.processor = AutoImageProcessor.from_pretrained(config.DINO_MODEL)
        self.model = AutoModel.from_pretrained(config.DINO_MODEL)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = self.model.to(self.device).eval()

    def _embed(self, img):
        inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            emb = outputs.last_hidden_state[0, 0].cpu().numpy().astype(np.float32)
        norm = np.linalg.norm(emb)
        return emb / (norm + 1e-8)

    def query(self, query_img_path, top_k=config.TOP_K, region=None):
        img = self._crop(query_img_path, region)
        emb = self._embed(img)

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
                rank=rank,
            ))
        return results
