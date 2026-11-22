"""
Generates text captions for all images using BLIP, then embeds them with
sentence-transformers and builds a FAISS index over the text embeddings.
"""
import json
import os
import pickle

import faiss
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import BlipForConditionalGeneration, BlipProcessor

import config


class RAGIndexer:
    def __init__(self):
        self._path = os.path.join(config.INDEX_DIR, "rag_descriptions.pkl")
        self.processor = None
        self.caption_model = None
        self.embed_model = None

    def _load_models(self):
        if self.caption_model is not None:
            return
        print("Loading BLIP captioning model …")
        self.processor = BlipProcessor.from_pretrained(config.RAG_MODEL)
        self.caption_model = BlipForConditionalGeneration.from_pretrained(config.RAG_MODEL)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.caption_model = self.caption_model.to(self.device)
        self.caption_model.eval()

        from sentence_transformers import SentenceTransformer
        print(f"Loading sentence encoder ({config.RAG_EMBED_MODEL}) …")
        self.embed_model = SentenceTransformer(config.RAG_EMBED_MODEL)

    def caption(self, img_path: str) -> str:
        self._load_models()
        try:
            img = Image.open(img_path).convert("RGB")
            inputs = self.processor(img, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = self.caption_model.generate(**inputs, max_new_tokens=50)
            return self.processor.decode(out[0], skip_special_tokens=True)
        except Exception:
            return ""

    def build(self, metadata: dict) -> None:
        os.makedirs(config.INDEX_DIR, exist_ok=True)
        self._load_models()

        ids = [int(k) for k in sorted(metadata, key=lambda x: int(x))]
        descriptions = {}

        for img_id in tqdm(ids, desc="Generating captions"):
            p = os.path.join(config.BASE_DIR, metadata[str(img_id)]["path"])
            descriptions[img_id] = self.caption(p)

        texts = [descriptions[i] for i in ids]
        print("Embedding captions …")
        embeddings = self.embed_model.encode(texts, batch_size=64,
                                              show_progress_bar=True,
                                              convert_to_numpy=True).astype(np.float32)
        faiss.normalize_L2(embeddings)

        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)

        payload = {
            "descriptions": descriptions,
            "embeddings": embeddings,
            "faiss_index": faiss.serialize_index(index),
            "row_to_id": ids,
            "id_to_row": {img_id: row for row, img_id in enumerate(ids)},
        }
        with open(self._path, "wb") as f:
            pickle.dump(payload, f)
        print(f"RAG index: {len(ids)} captions → {self._path}")

    def already_built(self) -> bool:
        return os.path.exists(self._path)
