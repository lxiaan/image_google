import json
import os
import pickle

import faiss
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm

import config

_MEAN = [0.485, 0.456, 0.406]
_STD  = [0.229, 0.224, 0.225]


class DINOv2Indexer:
    def __init__(self):
        self.model = None
        self.transform = T.Compose([
            T.Resize(256),
            T.CenterCrop(config.CROP_SIZE),
            T.ToTensor(),
            T.Normalize(_MEAN, _STD),
        ])
        self._index_path = os.path.join(config.INDEX_DIR, "faiss_dino.index")
        self._meta_path  = os.path.join(config.INDEX_DIR, "faiss_dino.meta.pkl")

    def _load_model(self):
        if self.model is not None:
            return
        print("Loading DINOv2-small …")
        self.model = torch.hub.load("facebookresearch/dinov2", config.DINO_MODEL)
        self.model.eval()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = self.model.to(self.device)

    def extract_batch(self, img_paths: list) -> np.ndarray:
        self._load_model()
        tensors = []
        for p in img_paths:
            try:
                img = Image.open(p).convert("RGB")
                tensors.append(self.transform(img))
            except Exception:
                tensors.append(torch.zeros(3, *config.CROP_SIZE))
        batch = torch.stack(tensors).to(self.device)
        with torch.no_grad():
            feats = self.model.forward_features(batch)
            # CLS token is first token
            emb = feats["x_norm_clstoken"]  # (B, 384)
        return emb.cpu().numpy().astype(np.float32)

    def build(self, metadata: dict) -> None:
        os.makedirs(config.INDEX_DIR, exist_ok=True)
        ids   = [int(k) for k in sorted(metadata, key=lambda x: int(x))]
        paths = [os.path.join(config.BASE_DIR, metadata[str(i)]["path"]) for i in ids]

        all_embs = []
        bs = config.DINO_BATCH
        for start in tqdm(range(0, len(paths), bs), desc="DINOv2 embeddings"):
            batch_paths = paths[start : start + bs]
            embs = self.extract_batch(batch_paths)
            all_embs.append(embs)

        embeddings = np.vstack(all_embs).astype(np.float32)
        # L2-normalize for cosine similarity via inner product
        faiss.normalize_L2(embeddings)

        n, d = embeddings.shape
        if n < 10_000:
            index = faiss.IndexFlatIP(d)
        else:
            quantizer = faiss.IndexFlatIP(d)
            index = faiss.IndexIVFFlat(quantizer, d, config.FAISS_NLIST, faiss.METRIC_INNER_PRODUCT)
            index.train(embeddings)
            index.nprobe = config.FAISS_NPROBE

        index.add(embeddings)
        faiss.write_index(index, self._index_path)

        meta = {
            "row_to_id": ids,
            "id_to_row": {img_id: row for row, img_id in enumerate(ids)},
            "embeddings": embeddings,
        }
        with open(self._meta_path, "wb") as f:
            pickle.dump(meta, f)

        print(f"DINOv2 index: {n} vectors → {self._index_path}")

    def already_built(self) -> bool:
        return os.path.exists(self._index_path) and os.path.exists(self._meta_path)
