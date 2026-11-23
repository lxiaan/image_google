"""
Builds color histogram indexes using Jason's feature extraction functions
from src/extract_features.py.
"""
import os
import pickle
import sys

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.extract_features import extract_color_histogram, extract_block_histogram

import config


class ColorIndexer:
    """Builds both global and block color histogram indexes."""

    def __init__(self):
        self._global_path = os.path.join(config.INDEX_DIR, "color_global.pkl")
        self._block_path  = os.path.join(config.INDEX_DIR, "color_block.pkl")

    def build(self, metadata: dict) -> None:
        os.makedirs(config.INDEX_DIR, exist_ok=True)
        ids = [int(k) for k in sorted(metadata, key=lambda x: int(x))]

        global_vecs = []
        block_vecs  = []

        for img_id in tqdm(ids, desc="Color histograms"):
            p = os.path.join(config.BASE_DIR, metadata[str(img_id)]["path"])
            global_vecs.append(extract_color_histogram(p))
            block_vecs.append(extract_block_histogram(p))

        id_to_row = {img_id: row for row, img_id in enumerate(ids)}

        with open(self._global_path, "wb") as f:
            pickle.dump({
                "hist_matrix": np.array(global_vecs, dtype=np.float32),
                "row_to_id": ids,
                "id_to_row": id_to_row,
            }, f)

        with open(self._block_path, "wb") as f:
            pickle.dump({
                "hist_matrix": np.array(block_vecs, dtype=np.float32),
                "row_to_id": ids,
                "id_to_row": id_to_row,
            }, f)

        print(f"Color indexes: {len(ids)} images built")

    def already_built(self) -> bool:
        return os.path.exists(self._global_path) and os.path.exists(self._block_path)
