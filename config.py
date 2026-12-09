import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_DIR        = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DIR  = os.path.join(BASE_DIR, "data", "processed")
METADATA_PATH  = os.path.join(BASE_DIR, "data", "metadata.json")
INDEX_DIR      = os.path.join(BASE_DIR, "indexes")

IMG_SIZE       = (256, 256)
CROP_SIZE      = (224, 224)

DINO_MODEL     = "facebook/dinov2-small"
DINO_BATCH     = 16

VLAD_K         = 64
VLAD_DIM_FINAL = 256
VLAD_SAMPLE_PER_IMG = 100  # SIFT descriptors sampled per image for center training

UPLOAD_FOLDER  = os.path.join("/tmp", "image_google_uploads")
TOP_K          = 10
