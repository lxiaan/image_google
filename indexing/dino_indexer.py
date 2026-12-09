import os
import pickle

import faiss
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

import config


class DINOv2Indexer:
    def __init__(self):
        self.model = None
        self.processor = None
        self._index_path = os.path.join(config.INDEX_DIR, "faiss_dino.index")
        self._meta_path  = os.path.join(config.INDEX_DIR, "faiss_dino.meta.pkl")

    def _load_model(self):
        if self.model is not None:
            return
        print("Loading DINOv2-small …")
        self.processor = AutoImageProcessor.from_pretrained(config.DINO_MODEL)
        self.model = AutoModel.from_pretrained(config.DINO_MODEL)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = self.model.to(self.device)
        self.model.eval()

    def extract_batch(self, img_paths):
        self._load_model()
        images = [Image.open(p).convert("RGB") for p in img_paths]
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            emb = outputs.last_hidden_state[:, 0, :]  # CLS token
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        return emb.cpu().numpy().astype(np.float32)

    def build(self, metadata):
        os.makedirs(config.INDEX_DIR, exist_ok=True)
        ids   = [int(k) for k in sorted(metadata, key=lambda x: int(x))]
        paths = [os.path.join(config.BASE_DIR, metadata[str(i)]["path"]) for i in ids]

        all_embs = []
        bs = config.DINO_BATCH
        for start in tqdm(range(0, len(paths), bs), desc="DINOv2 embeddings"):
            embs = self.extract_batch(paths[start : start + bs])
            all_embs.append(embs)

        embeddings = np.vstack(all_embs).astype(np.float32)
        faiss.normalize_L2(embeddings)

        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        faiss.write_index(index, self._index_path)

        with open(self._meta_path, "wb") as f:
            pickle.dump({"row_to_id": ids, "embeddings": embeddings}, f)

        print(f"DINOv2 index: {len(ids)} vectors → {self._index_path}")

    def already_built(self):
        return os.path.exists(self._index_path) and os.path.exists(self._meta_path)
