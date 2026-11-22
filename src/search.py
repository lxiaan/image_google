from pathlib import Path
import argparse
import time
import math

import cv2
import matplotlib.pyplot as plt

from extract_features import (
    extract_color_histogram,
    extract_block_histogram
)


DATASET_DIR = Path("data/images")
RESULT_DIR = Path("results")


def search(query_path, top_k=10, method="global"):
    extractors = {
        "global": extract_color_histogram,
        "block": extract_block_histogram
    }

    if method not in extractors:
        raise ValueError(f"Unknown method: {method}")

    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    extractor = extractors[method]
    query_path = Path(query_path)

    if not query_path.is_file():
        raise FileNotFoundError(f"Query image not found: {query_path}")

    # Extract query features
    query_feature = extractor(query_path)

    results = []

    # Compare query against all database images
    for image_path in DATASET_DIR.glob("*.jpg"):

        # Exclude the query image itself
        if image_path.resolve() == query_path.resolve():
            continue

        feature = extractor(image_path)

        similarity = cv2.compareHist(
            query_feature,
            feature,
            cv2.HISTCMP_CORREL
        )

        results.append((image_path, similarity))

    # Sort by similarity (highest first)
    results.sort(key=lambda x: x[1], reverse=True)

    return results[:top_k]


def display_results(query_path, results, method="global"):
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # Query + retrieved images
    total_images = len(results) + 1

    cols = min(6, total_images)
    rows = math.ceil(total_images / cols)

    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(3 * cols, 3.5 * rows),
        squeeze=False
    )

    axes = axes.flatten()

    # Display query image
    query_image = plt.imread(query_path)

    axes[0].imshow(query_image)
    axes[0].set_title("Query Image")
    axes[0].axis("off")

    # Display retrieved images
    for i, (path, score) in enumerate(results):

        image = plt.imread(path)

        axes[i + 1].imshow(image)
        axes[i + 1].set_title(
            f"Rank {i + 1}\nScore: {score:.3f}"
        )
        axes[i + 1].axis("off")

    # Hide unused axes
    for ax in axes[total_images:]:
        ax.axis("off")

    fig.suptitle(
        f"Image Retrieval - {method.upper()} Histogram",
        fontsize=16
    )

    plt.tight_layout()

    output_path = RESULT_DIR / f"top10_{method}.png"

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    print(f"\nResults saved to: {output_path}")

    plt.show()
    plt.close(fig)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Content-Based Image Retrieval"
    )

    parser.add_argument(
        "--query",
        required=True,
        help="Path to query image"
    )

    parser.add_argument(
        "--top_k",
        type=int,
        default=10,
        help="Number of retrieved images"
    )

    parser.add_argument(
        "--method",
        choices=["global", "block"],
        default="global",
        help="Feature extraction method"
    )

    args = parser.parse_args()

    print("=" * 50)
    print("ImageGoogle - Image Retrieval")
    print("=" * 50)

    print(f"Query:  {args.query}")
    print(f"Method: {args.method}")
    print(f"Top-K:  {args.top_k}")

    # Start timing
    start_time = time.perf_counter()

    results = search(
        query_path=args.query,
        top_k=args.top_k,
        method=args.method
    )

    elapsed_time = time.perf_counter() - start_time

    print("\nTop Retrieval Results:")
    print("-" * 50)

    for rank, (path, score) in enumerate(results, 1):
        print(
            f"{rank:2d}. {path.name:35s} "
            f"Similarity: {score:.4f}"
        )

    print("-" * 50)
    print(f"Retrieval Time: {elapsed_time:.4f} seconds")
    print(f"Images Retrieved: {len(results)}")

    display_results(
        query_path=args.query,
        results=results,
        method=args.method
    )
