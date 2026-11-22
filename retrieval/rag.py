import json
import os
import pickle
from typing import List, Optional, Tuple

import faiss
import numpy as np
import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor

import config
from retrieval.base import BaseRetriever, RetrievalResult


class RAGRetriever(BaseRetriever):
    name = "rag"

    def __init__(self):
        self.payload = None
        self.index = None
        self.metadata = None
        self.cluster_payload = None
        self.processor = None
        self.caption_model = None
        self.embed_model = None

    def load(self) -> None:
        with open(config.METADATA_PATH) as f:
            self.metadata = json.load(f)
        with open(os.path.join(config.INDEX_DIR, "rag_descriptions.pkl"), "rb") as f:
            self.payload = pickle.load(f)
        with open(os.path.join(config.INDEX_DIR, "clusters_kmeans.pkl"), "rb") as f:
            self.cluster_payload = pickle.load(f)

        self.index = faiss.deserialize_index(self.payload["faiss_index"])

        print("Loading BLIP + sentence encoder for RAG retriever …")
        self.processor = BlipProcessor.from_pretrained(config.RAG_MODEL)
        self.caption_model = BlipForConditionalGeneration.from_pretrained(config.RAG_MODEL)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.caption_model = self.caption_model.to(self.device).eval()

        from sentence_transformers import SentenceTransformer
        self.embed_model = SentenceTransformer(config.RAG_EMBED_MODEL)

    def _caption_and_embed(self, img: Image.Image) -> np.ndarray:
        inputs = self.processor(img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.caption_model.generate(**inputs, max_new_tokens=50)
        caption = self.processor.decode(out[0], skip_special_tokens=True)
        emb = self.embed_model.encode([caption], convert_to_numpy=True).astype(np.float32)
        faiss.normalize_L2(emb)
        return emb

    def query(
        self,
        query_img_path: str,
        top_k: int = config.TOP_K,
        region: Optional[Tuple[int, int, int, int]] = None,
    ) -> List[RetrievalResult]:
        img = self._crop(query_img_path, region)
        q_emb = self._caption_and_embed(img)

        scores, rows = self.index.search(q_emb, top_k)
        results = []
        for rank, (row, score) in enumerate(zip(rows[0], scores[0])):
            if row < 0:
                continue
            img_id = self.payload["row_to_id"][row]
            results.append(RetrievalResult(
                img_id=img_id,
                score=float(score),
                path=self.metadata[str(img_id)]["path"],
                cluster_id=self.cluster_payload["assignments"].get(img_id, -1),
                rank=rank,
            ))
        return results
