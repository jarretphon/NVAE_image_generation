"""Dataset paths and settings shared by the project notebooks."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ORIGINAL_IMAGE_DIR = PROJECT_ROOT / "sysu-shape-dataset"
PROCESSED_IMAGE_DIR = PROJECT_ROOT / "sysu-shape-dataset-processed"

CATEGORIES = sorted(
    folder.name
    for folder in ORIGINAL_IMAGE_DIR.iterdir()
    if folder.is_dir() and (folder / "images").is_dir()
)
IMAGE_SIZES = [(32, 32), (64, 64), (128, 128)]
PADDING_MODES = ["constant", "edge", "reflect"]
