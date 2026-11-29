"""
Build all (or selected) search indexes.

Usage:
    python scripts/build_index.py                        # build all
    python scripts/build_index.py --methods dino cluster # only these two
    python scripts/build_index.py --force                # rebuild even if exists
"""
import argparse
import json
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config

ALL_METHODS = ["dino", "cluster", "color_global", "color_block", "rag", "orb", "vlad"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=ALL_METHODS, default=ALL_METHODS)
    parser.add_argument("--force", action="store_true", help="Rebuild even if index exists")
    args = parser.parse_args()

    with open(config.METADATA_PATH) as f:
        metadata = json.load(f)
    print(f"Loaded metadata: {len(metadata)} images")

    methods = args.methods

    # --- DINOv2 ---
    if "dino" in methods:
        from indexing.dino_indexer import DINOv2Indexer
        idx = DINOv2Indexer()
        if args.force or not idx.already_built():
            idx.build(metadata)
        else:
            print("DINOv2 index already built, skipping (use --force to rebuild)")

    # --- Clusters (requires DINOv2) ---
    if "cluster" in methods:
        from indexing.cluster_indexer import ClusterIndexer
        idx = ClusterIndexer()
        if args.force or not idx.already_built():
            meta_path = os.path.join(config.INDEX_DIR, "faiss_dino.meta.pkl")
            with open(meta_path, "rb") as f:
                dino_meta = pickle.load(f)
            idx.build(metadata, dino_meta["embeddings"], dino_meta["row_to_id"])
        else:
            print("Cluster index already built, skipping")

    # --- Color histograms (global + block, via Jason's extract_features.py) ---
    if "color_global" in methods or "color_block" in methods:
        from indexing.color_indexer import ColorIndexer
        idx = ColorIndexer()
        if args.force or not idx.already_built():
            idx.build(metadata)
        else:
            print("Color histogram indexes already built, skipping")

    # --- RAG descriptions ---
    if "rag" in methods:
        from indexing.rag_indexer import RAGIndexer
        idx = RAGIndexer()
        if args.force or not idx.already_built():
            idx.build(metadata)
        else:
            print("RAG index already built, skipping")

    # --- ORB + SIFT ---
    if "orb" in methods:
        from indexing.orb_sift_indexer import ORBSIFTIndexer
        idx = ORBSIFTIndexer()
        if args.force or not idx.already_built():
            idx.build(metadata)
        else:
            print("ORB/SIFT index already built, skipping")

    # --- VLAD (depends on SIFT descriptors from orb index) ---
    if "vlad" in methods:
        from indexing.vlad_indexer import VLADIndexer
        idx = VLADIndexer()
        if args.force or not idx.already_built():
            idx.build(metadata)
        else:
            print("VLAD index already built, skipping")

    print("\nAll done.")


if __name__ == "__main__":
    main()
