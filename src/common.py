"""Общие функции загрузки изображений, сохранения результатов и расчёта метрик."""

import csv
import json
from pathlib import Path
from typing import Any
import cv2
import numpy as np
from PIL import Image
from skimage import data as sk_data
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

BUILTIN_IMAGES = {
    "camera": sk_data.camera,
    "coins": sk_data.coins,
    "astronaut": sk_data.astronaut,
    "page": sk_data.page,
}


def load_image(source: str, data_dir: str | Path = "data", grayscale: bool = False) -> tuple[np.ndarray, str]:
    """Загрузить изображение из файла в data/ или встроенного набора skimage.data."""
    src_path = Path(source)
    data_root = Path(data_dir)
    data_root.mkdir(parents=True, exist_ok=True)

    candidate: Path | None = None
    if src_path.exists() and src_path.is_file():
        candidate = src_path
    elif (data_root / source).exists():
        candidate = data_root / source

    if candidate is not None:
        img = np.array(Image.open(candidate))
        name = candidate.stem
    elif source.lower() in BUILTIN_IMAGES:
        img = BUILTIN_IMAGES[source.lower()]()
        name = source.lower()
        cache_path = data_root / f"{name}.png"
        if not cache_path.exists():
            Image.fromarray(img).save(cache_path)
    else:
        raise FileNotFoundError(
            f"Изображение '{source}' не найдено ни как файл, ни в skimage.data ({list(BUILTIN_IMAGES)})."
        )

    if grayscale and img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    elif not grayscale and img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    return img.astype(np.uint8), name


def save_image(img: np.ndarray, path: str | Path) -> Path:
    """Сохранить массив изображения в PNG/JPG."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(img, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(out)
    return out


def save_csv(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Сохранить список словарей в CSV-файл."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        out.write_text("", encoding="utf-8")
        return out
    fieldnames = list(rows[0].keys())
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out


def save_json(payload: dict[str, Any], path: str | Path) -> Path:
    """Сохранить сводку результатов в JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def calc_psnr_ssim(ref: np.ndarray, test: np.ndarray) -> tuple[float, float]:
    """Вычислить PSNR (дБ) и SSIM для двух uint8-изображений."""
    psnr = float(peak_signal_noise_ratio(ref, test, data_range=255))
    ssim = float(structural_similarity(ref, test, data_range=255))
    return psnr, ssim


def image_entropy(gray: np.ndarray) -> float:
    """Вычислить энтропию полутонового изображения (бит)."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    probs = hist / (hist.sum() + 1e-12)
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))
