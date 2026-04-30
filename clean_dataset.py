"""
Dataset Cleaner — Remove bad, tiny, duplicate, and non-car images
------------------------------------------------------------------
Run this AFTER download_images.py and BEFORE train_model.py.

What it removes/fixes:
  1. Corrupt or unreadable images
  2. Non-standard formats (converts WEBP → JPEG)
  3. Tiny images (below 100x100 — logos, icons, thumbnails)
  4. Near-duplicate images (based on perceptual hash)
  5. Pure grayscale images (line drawings, sketches only)

Usage:
    python3 clean_dataset.py
"""

import os
import warnings
from PIL import Image

# Suppress the getdata deprecation warning
warnings.filterwarnings("ignore", message=".*getdata.*")

DATASET_DIR = "dataset"
VALID_FORMATS = {"JPEG", "PNG", "GIF", "BMP"}
MIN_WIDTH = 100
MIN_HEIGHT = 100
MIN_FILE_SIZE = 5_000


def get_image_hash(img, size=16):
    """Simple perceptual hash — resize to small square, compare values."""
    small = img.convert("L").resize((size, size), Image.LANCZOS)
    pixels = list(small.getdata())
    avg = sum(pixels) / len(pixels)
    return "".join("1" if p > avg else "0" for p in pixels)


def is_mostly_grayscale(img, threshold=0.97):
    """Check if image is truly grayscale (sketches, line drawings only).
    Threshold 0.97 = only catches real B&W images, not gray/silver cars."""
    if img.mode == "L":
        return True
    if img.mode != "RGB":
        return False
    small = img.resize((50, 50), Image.LANCZOS)
    pixels = list(small.getdata())
    gray_count = 0
    for r, g, b in pixels:
        if max(r, g, b) - min(r, g, b) < 15:
            gray_count += 1
    return (gray_count / len(pixels)) > threshold


def clean_dataset():
    stats = {
        "checked": 0,
        "corrupt": 0,
        "converted": 0,
        "too_small": 0,
        "too_tiny_file": 0,
        "duplicate": 0,
        "grayscale": 0,
    }

    print("=" * 60)
    print("  Dataset Cleaner (Enhanced)")
    print("=" * 60)

    for cls in sorted(os.listdir(DATASET_DIR)):
        cls_path = os.path.join(DATASET_DIR, cls)
        if not os.path.isdir(cls_path):
            continue

        cls_removed = 0
        seen_hashes = set()

        # Get list of files FIRST, so we're not iterating while modifying
        files = sorted(os.listdir(cls_path))

        for fname in files:
            fpath = os.path.join(cls_path, fname)
            
            # Skip if file no longer exists
            if not os.path.exists(fpath) or not os.path.isfile(fpath):
                continue
            stats["checked"] += 1

            try:
                file_size = os.path.getsize(fpath)
            except OSError:
                continue

            if file_size < MIN_FILE_SIZE:
                try:
                    os.remove(fpath)
                    stats["too_tiny_file"] += 1
                    cls_removed += 1
                except OSError:
                    pass
                continue

            try:
                with Image.open(fpath) as img:
                    img.verify()
                img = Image.open(fpath)
            except Exception:
                try:
                    os.remove(fpath)
                    stats["corrupt"] += 1
                    cls_removed += 1
                except OSError:
                    pass
                continue

            try:
                if img.format not in VALID_FORMATS:
                    new_path = os.path.splitext(fpath)[0] + ".jpg"
                    img.convert("RGB").save(new_path, "JPEG", quality=90)
                    img.close()
                    os.remove(fpath)
                    stats["converted"] += 1
                    fpath = new_path
                    img = Image.open(fpath)

                w, h = img.size
                if w < MIN_WIDTH or h < MIN_HEIGHT:
                    img.close()
                    os.remove(fpath)
                    stats["too_small"] += 1
                    cls_removed += 1
                    continue

                img_rgb = img.convert("RGB")
                phash = get_image_hash(img_rgb)
                if phash in seen_hashes:
                    img.close()
                    os.remove(fpath)
                    stats["duplicate"] += 1
                    cls_removed += 1
                    continue
                seen_hashes.add(phash)

                if is_mostly_grayscale(img_rgb):
                    img.close()
                    os.remove(fpath)
                    stats["grayscale"] += 1
                    cls_removed += 1
                    continue

                img.load()
                img.close()

            except Exception:
                try:
                    img.close()
                except:
                    pass
                if os.path.exists(fpath):
                    try:
                        os.remove(fpath)
                        stats["corrupt"] += 1
                        cls_removed += 1
                    except OSError:
                        pass

        remaining = len([
            f for f in os.listdir(cls_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
        ])

        if cls_removed > 0:
            print(f"  {cls:<35} removed {cls_removed:>3}  →  {remaining} remaining")
        else:
            print(f"  {cls:<35}   clean  →  {remaining} remaining")

    total_removed = sum(v for k, v in stats.items() if k != "checked")
    print("\n" + "-" * 60)
    print(f"  Checked:       {stats['checked']} images")
    print(f"  Corrupt:       {stats['corrupt']} removed")
    print(f"  Tiny files:    {stats['too_tiny_file']} removed (< {MIN_FILE_SIZE//1000}KB)")
    print(f"  Too small:     {stats['too_small']} removed (< {MIN_WIDTH}x{MIN_HEIGHT}px)")
    print(f"  Converted:     {stats['converted']} (WEBP → JPEG)")
    print(f"  Duplicates:    {stats['duplicate']} removed")
    print(f"  Grayscale:     {stats['grayscale']} removed (sketches/drawings)")
    print(f"  Total removed: {total_removed}")
    print(f"  Remaining:     {stats['checked'] - total_removed}")
    print(f"\n  Next step: python3 train_model.py")
    print("=" * 60)


if __name__ == "__main__":
    clean_dataset()
