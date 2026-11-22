from pathlib import Path
from torchvision.datasets import Caltech101
import random

OUTPUT_DIR = Path("data/images")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Remove old CIFAR-10 images
for path in OUTPUT_DIR.glob("*.jpg"):
    path.unlink()

# Download Caltech-101
dataset = Caltech101(
    root="data",
    download=True
)

print(f"Total images: {len(dataset)}")

# Select 300 images for initial testing
random.seed(42)
indices = random.sample(range(len(dataset)), 300)

for i, idx in enumerate(indices):
    image, label = dataset[idx]
    class_name = dataset.categories[label]

    filename = f"{i:04d}_{class_name}.jpg"
    image.convert("RGB").save(OUTPUT_DIR / filename)

print(f"Saved {len(indices)} images to {OUTPUT_DIR}")
