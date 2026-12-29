"""Step 1: list every image once, check it, and give it a label.

Reads data/raw/<source>/... and writes to data/interim/:
  manifest.csv   one row per usable image
  rejected.csv   unreadable, too small or extreme-aspect images, with the reason
  unmapped.csv   class names not yet in LABEL_MAP (add them, then rerun)
  dropped.csv    images whose class maps to DROP on purpose

The class is the nearest parent folder that is not a split name
(train/valid/test...). Images with no class folder go to unmapped.csv with
reason 'no_class_folder' and need a CSV/JSON adapter.

Usage:  python build_manifest.py
"""
import csv
import hashlib
import re
import sys
from collections import Counter

from PIL import Image, UnidentifiedImageError

from config import (IMAGE_EXTS, LABEL_MAP, MAX_ASPECT, MIN_SIDE, OUT_DIR,
                    RAW_DIR, SPLIT_NAMES, fine_label, normalize)

Image.MAX_IMAGE_PIXELS = 200_000_000
RF_HASH = re.compile(r"\.rf\.([0-9a-f]{32})\.", re.I)

MANIFEST_COLS = ["image_id", "source", "path", "raw_class", "label", "label_fine",
                 "orig_split", "width", "height", "mode", "format", "n_frames",
                 "bytes", "sha256", "rf_hash", "flags"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


