from pathlib import Path
import argparse
import time

import numpy as np
import torch
import matplotlib.pyplot as plt

from PIL import Image
from transformers import AutoImageProcessor, AutoModel


DATASET_DIR = Path("data/images")
FEATURE_DIR = Path("features")
RESULT_DIR = Path("results")

MODEL_NAME = "facebook/dinov2-small"


def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Device: {device}")
    print(f"Loading model: {MODEL_NAME}")

    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)

    model = model.to(device)
    model.eval()

    return processor, model, device


@torch.inference_mode()
def extract_features(image_paths, processor, model, device,
                     batch_size=16):
    all_features = []

    for start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[start:start + batch_size]

        images = []
        for path in batch_paths:
            with Image.open(path) as img:
                images.append(img.convert("RGB"))

        inputs = processor(
            images=images,
            return_tensors="pt"
        ).to(device)

        outputs = model(**inputs)

        # CLS token embedding
        embeddings = outputs.last_hidden_state[:, 0, :]

        # L2 normalization for cosine similarity
        embeddings = torch.nn.functional.normalize(
            embeddings, p=2, dim=1
        )

        all_features.append(embeddings.cpu().numpy())

        print(
            f"\rProcessed {min(start + batch_size, len(image_paths))}"
            f"/{len(image_paths)}",
            end="",
            flush=True
        )

    print()

    return np.concatenate(all_features, axis=0)


def build_index(image_paths, processor, model, device):
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)

    cache_path = FEATURE_DIR / "dinov2_small.npz"

    current_paths = [str(p.resolve()) for p in image_paths]

    if cache_path.exists():
        cache = np.load(cache_path)
        cached_paths = cache["paths"].tolist()

        if cached_paths == current_paths:
            print("Loading cached DINOv2 features...")
            return cache["features"]

    print("Extracting DINOv2 features...")

    features = extract_features(
        image_paths, processor, model, device
    )

    np.savez_compressed(
        cache_path,
        paths=np.array(current_paths),
        features=features
    )

    print(f"Features saved to: {cache_path}")

    return features


def search(query_path, image_paths, features,
           processor, model, device, top_k=10):

    query_features = extract_features(
        [query_path], processor, model, device,
        batch_size=1
    )[0]

    # Cosine similarity of normalized embeddings
    similarities = features @ query_features

    # Exclude query itself if it is in the database
    for i, path in enumerate(image_paths):
        if path.resolve() == query_path.resolve():
            similarities[i] = -np.inf

    top_indices = np.argsort(similarities)[::-1][:top_k]

    return [
        (image_paths[i], float(similarities[i]))
        for i in top_indices
    ]


def display_results(query_path, results):
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 6, figsize=(18, 7))
    axes = axes.flatten()

    with Image.open(query_path) as img:
        axes[0].imshow(img.convert("RGB"))

    axes[0].set_title("Query Image")
    axes[0].axis("off")

    for i, (path, score) in enumerate(results):
        with Image.open(path) as img:
            axes[i + 1].imshow(img.convert("RGB"))

        axes[i + 1].set_title(
            f"Rank {i + 1}\nScore: {score:.3f}"
        )
        axes[i + 1].axis("off")

    for ax in axes[len(results) + 1:]:
        ax.axis("off")

    fig.suptitle("Image Retrieval - DINOv2-Small")
    plt.tight_layout()

    output_path = RESULT_DIR / "top10_dinov2.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")

    print(f"Results saved to: {output_path}")

    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--query", required=True)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)

    args = parser.parse_args()

    query_path = Path(args.query)

    if not query_path.is_file():
        raise FileNotFoundError(query_path)

    if args.top_k < 1:
        raise ValueError("top_k must be at least 1")

    image_paths = sorted(DATASET_DIR.glob("*.jpg"))

    if not image_paths:
        raise RuntimeError("No images found in data/images")

    processor, model, device = load_model()

    start = time.perf_counter()

    # Extract and cache database embeddings
    features = build_index(
        image_paths, processor, model, device
    )

    index_time = time.perf_counter() - start

    start = time.perf_counter()

    results = search(
        query_path,
        image_paths,
        features,
        processor,
        model,
        device,
        args.top_k
    )

    search_time = time.perf_counter() - start

    print("\nTop Retrieval Results:")
    print("-" * 55)

    for rank, (path, score) in enumerate(results, 1):
        print(
            f"{rank:2d}. {path.name:35s}"
            f" Similarity: {score:.4f}"
        )

    print("-" * 55)
    print(f"Index Preparation Time: {index_time:.3f}s")
    print(f"Query + Search Time: {search_time:.3f}s")
    print(f"Feature Dimension: {features.shape[1]}")

    display_results(query_path, results)
