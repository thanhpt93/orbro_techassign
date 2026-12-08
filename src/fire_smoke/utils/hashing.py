"""Cryptographic (SHA-256) and perceptual (dHash/aHash) hashing utilities."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file without loading it fully into RAM."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Compute the SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_json(payload: Any) -> str:
    """Compute a deterministic SHA-256 digest of a JSON-serializable object."""
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=True, default=str)
    return sha256_bytes(serialized.encode("utf-8"))


def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit (when hash_size=8) difference perceptual hash (dHash).

    Resizes the image to (hash_size + 1, hash_size) in grayscale and compares
    adjacent horizontal pixels to produce a compact perceptual fingerprint.
    """
    if hash_size <= 0:
        raise ValueError(f"hash_size must be positive, got {hash_size}")
    gray = image.convert("L").resize(
        (hash_size + 1, hash_size),
        resample=Image.Resampling.LANCZOS,
    )
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def compute_ahash(image: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit (when hash_size=8) average perceptual hash (aHash)."""
    if hash_size <= 0:
        raise ValueError(f"hash_size must be positive, got {hash_size}")
    gray = image.convert("L").resize(
        (hash_size, hash_size),
        resample=Image.Resampling.LANCZOS,
    )
    pixels = np.asarray(gray, dtype=np.float32)
    mean_val = float(pixels.mean())
    bits = (pixels >= mean_val).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Return bitwise Hamming distance between two integer perceptual hashes."""
    return (hash_a ^ hash_b).bit_count()


def format_hex_hash(hash_val: int, hash_size: int = 8) -> str:
    """Format an integer perceptual hash as a fixed-width lowercase hex string."""
    hex_chars = max(1, (hash_size * hash_size + 3) // 4)
    return f"{hash_val:0{hex_chars}x}"
