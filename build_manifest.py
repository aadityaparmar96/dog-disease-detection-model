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


def class_and_split(rel_parts):
    """rel_parts excludes the file name. Returns (raw_class or None, split or '')."""
    split = ""
    for part in rel_parts:
        if part.lower() in SPLIT_NAMES and part.lower() != "images":
            split = part.lower()
    for part in reversed(rel_parts):
        if part.lower() not in SPLIT_NAMES:
            return part, split
    return None, split


def read_image(path):
    """Returns (info dict, None) or (None, reason)."""
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
            info = {"width": im.width, "height": im.height, "mode": im.mode,
                    "format": im.format or "", "n_frames": getattr(im, "n_frames", 1)}
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as e:
        return None, f"unreadable: {type(e).__name__}"
    short, long_ = sorted((info["width"], info["height"]))
    if short < MIN_SIDE:
        return None, f"too_small: {info['width']}x{info['height']}"
    if long_ / short > MAX_ASPECT:
        return None, f"extreme_aspect: {info['width']}x{info['height']}"
    return info, None


def flags_for(info):
    """Things worth a look but not a reason to reject. Reviewed later."""
    flags = []
    if info["mode"] not in ("RGB", "RGBA", "P"):
        flags.append(f"mode_{info['mode']}")        # grayscale or multispectral band
    if info["n_frames"] > 1:
        flags.append("multiframe")                  # multi-page TIFF, GIF
    if info["format"] == "TIFF":
        flags.append("tiff")
    if info["mode"] == "RGBA":
        flags.append("alpha")
    return ";".join(flags)


def main():
    sources = sorted(d for d in RAW_DIR.iterdir() if d.is_dir()) if RAW_DIR.exists() else []
    if not sources:
        sys.exit(f"No source folders in {RAW_DIR}.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest, rejected, dropped = [], [], []
    unmapped = Counter()
    for src in sources:
        files = sorted(p for p in src.rglob("*")
                       if p.is_file() and p.suffix.lower() in IMAGE_EXTS
                       and not p.name.startswith("."))
        print(f"{src.name}: {len(files)} image files")
        for p in files:
            rel = p.relative_to(RAW_DIR)
            raw_class, split = class_and_split(p.relative_to(src).parts[:-1])
            base = {"source": src.name, "path": rel.as_posix()}

            if raw_class is None:
                unmapped[(src.name, "", "no_class_folder")] += 1
                continue
            norm = normalize(raw_class)
            label = LABEL_MAP.get(norm)
            if label is None:
                unmapped[(src.name, raw_class, norm)] += 1
                continue
            if label == "DROP":
                dropped.append({**base, "raw_class": raw_class})
                continue

            info, reason = read_image(p)
            if reason:
                rejected.append({**base, "raw_class": raw_class, "reason": reason})
                continue

            m = RF_HASH.search(p.name)
            manifest.append({
                **base, **info,
                "image_id": f"{src.name}:{len(manifest):06d}",
                "raw_class": raw_class, "label": label,
                "label_fine": fine_label(norm, label),
                "orig_split": split, "bytes": p.stat().st_size,
                "sha256": sha256(p), "rf_hash": m.group(1) if m else "",
                "flags": flags_for(info),
            })

    write(OUT_DIR / "manifest.csv", manifest, MANIFEST_COLS)
    write(OUT_DIR / "rejected.csv", rejected, ["source", "path", "raw_class", "reason"])
    write(OUT_DIR / "dropped.csv", dropped, ["source", "path", "raw_class"])
    write(OUT_DIR / "unmapped.csv",
          [{"source": s, "raw_class": r, "normalized": n, "count": c}
           for (s, r, n), c in sorted(unmapped.items())],
          ["source", "raw_class", "normalized", "count"])
    report(manifest, rejected, dropped, unmapped)


def write(path, rows, cols):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def report(manifest, rejected, dropped, unmapped):
    print(f"\nkept {len(manifest)}  rejected {len(rejected)}  "
          f"dropped {len(dropped)}  unmapped {sum(unmapped.values())}")

    table = Counter((r["source"], r["label"]) for r in manifest)
    labels = sorted({l for _, l in table})
    srcs = sorted({s for s, _ in table})
    if labels:
        print("\nimages per source x class:")
        print(f"{'source':24s}" + "".join(f"{l:>11s}" for l in labels))
        for s in srcs:
            print(f"{s:24s}" + "".join(f"{table[(s, l)]:11d}" for l in labels))

    exact = Counter(r["sha256"] for r in manifest)
    n_dup = sum(c - 1 for c in exact.values() if c > 1)
    print(f"\nbyte-identical copies (same sha256): {n_dup}")
    flagged = Counter(f for r in manifest for f in r["flags"].split(";") if f)
    if flagged:
        print("flags to review:", dict(flagged))
    if unmapped:
        print("\nUNMAPPED - add these to LABEL_MAP in config.py and rerun:")
        for (s, r, n), c in sorted(unmapped.items()):
            print(f"  {s}: '{r}' -> normalized '{n}' ({c} images)")


if __name__ == "__main__":
    main()
