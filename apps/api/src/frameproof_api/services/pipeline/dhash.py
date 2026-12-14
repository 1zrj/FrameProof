from __future__ import annotations

from pathlib import Path

from PIL import Image


def compute_dhash(image: Path | Image.Image) -> int:
    """Compute a 64-bit horizontal gradient difference hash (9x8 grayscale).

    Compares each pixel to its right neighbor across 8 rows x 8 comparisons = 64 bits.
    Nearly identical frames (e.g., static lecture slides) produce a tiny Hamming distance.
    """
    if isinstance(image, Path):
        with Image.open(image) as img:
            return _dhash_from_image(img)
    return _dhash_from_image(image)


def _dhash_from_image(img: Image.Image) -> int:
    gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    pixels = gray.tobytes()
    bits = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if pixels[offset + col] < pixels[offset + col + 1] else 0)
    return bits


def hamming_distance(hash_a: int, hash_b: int) -> int:
    return (hash_a ^ hash_b).bit_count()


def is_near_duplicate(hash_a: int, hash_b: int, *, threshold: int = 5) -> bool:
    return hamming_distance(hash_a, hash_b) <= threshold
