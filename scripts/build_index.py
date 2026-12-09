"""
Build all (or selected) search indexes.

Usage:
    python scripts/build_index.py                            # build all
    python scripts/build_index.py --methods dino sift        # subset
    python scripts/build_index.py --force                    # rebuild even if exists
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config

ALL_METHODS = ["dino", "color_global", "color_block", "sift", "vlad"]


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

    # --- Color histograms (global + block) ---
    if "color_global" in methods or "color_block" in methods:
        from indexing.color_indexer import ColorIndexer
        idx = ColorIndexer()
        if args.force or not idx.already_built():
            idx.build(metadata)
        else:
            print("Color histogram indexes already built, skipping")

    # --- SIFT ---
    if "sift" in methods:
        from indexing.sift_indexer import SIFTIndexer
        idx = SIFTIndexer()
        if args.force or not idx.already_built():
            idx.build(metadata)
        else:
            print("SIFT index already built, skipping")

    # --- VLAD (depends on SIFT descriptors) ---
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
