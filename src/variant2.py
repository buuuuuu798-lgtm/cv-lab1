"""Вариант 2: Выделение границ (Sobel, Scharr, Canny), морфология, контуры и фильтрация по площади."""

from pathlib import Path
from typing import Any
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from src.common import load_image, save_csv, save_image, save_json


def clean_mask(
    edge_mask: np.ndarray,
    morph_kernel: int,
    min_comp_area: int,
) -> np.ndarray:
    """Очистить бинарную маску морфологическим закрытием, заполнением дыр и удалением мелочи."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel))
    closed = cv2.morphologyEx(edge_mask, cv2.MORPH_CLOSE, k, iterations=2)
    filled = ndimage.binary_fill_holes(closed > 0).astype(np.uint8) * 255
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(filled, cv2.MORPH_OPEN, k_open, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    cleaned = np.zeros_like(opened)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_comp_area:
            cleaned[labels == lbl] = 255
    return cleaned


def run_variant2(cfg: dict[str, Any], data_override: str | None = None) -> dict[str, Any]:
    """Выполнить пайплайн варианта 2 и сохранить результаты."""
    vcfg = cfg["variant2"]
    out_root = Path(cfg["out_dir"]) / "variant2"
    before_dir = out_root / "before"
    after_dir = out_root / "after"

    source = data_override or vcfg["image"]
    img, name = load_image(source, data_dir=cfg["data_dir"], grayscale=True)
    save_image(img, before_dir / f"{name}_orig.png")

    blur_k = int(vcfg["blur_kernel"])
    blurred = cv2.GaussianBlur(img, (blur_k, blur_k), 1.0)
    pct = float(vcfg["grad_percentile"])

    # 1. Sobel
    sx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    sy = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = np.hypot(sx, sy)
    sobel_raw = (sobel_mag >= np.percentile(sobel_mag, pct)).astype(np.uint8) * 255

    # 2. Scharr
    cx = cv2.Scharr(blurred, cv2.CV_64F, 1, 0)
    cy = cv2.Scharr(blurred, cv2.CV_64F, 0, 1)
    scharr_mag = np.hypot(cx, cy)
    scharr_raw = (scharr_mag >= np.percentile(scharr_mag, pct)).astype(np.uint8) * 255

    # 3. Canny
    canny_raw = cv2.Canny(blurred, int(vcfg["canny_low"]), int(vcfg["canny_high"]))

    morph_k = int(vcfg["morph_kernel"])
    min_comp = int(vcfg["min_component_area"])
    min_area = float(vcfg["min_area"])
    max_area = float(vcfg["max_area"])

    methods = {
        "sobel": sobel_raw,
        "scharr": scharr_raw,
        "canny": canny_raw,
    }

    contour_rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    cleaned_masks: dict[str, np.ndarray] = {}
    annotated_imgs: dict[str, np.ndarray] = {}

    base_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    for meth_name, raw_mask in methods.items():
        save_image(raw_mask, before_dir / f"{name}_{meth_name}_raw.png")
        cleaned = clean_mask(raw_mask, morph_k, min_comp)
        cleaned_masks[meth_name] = cleaned
        save_image(cleaned, after_dir / f"{name}_{meth_name}_clean.png")

        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_contours = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if min_area <= area <= max_area:
                perim = float(cv2.arcLength(cnt, True))
                compactness = float(4.0 * np.pi * area / (perim ** 2 + 1e-12))
                valid_contours.append(cnt)
                contour_rows.append({
                    "method": meth_name,
                    "object_id": len(valid_contours),
                    "area_px": round(area, 1),
                    "perimeter_px": round(perim, 1),
                    "compactness": round(compactness, 4),
                })

        counts[meth_name] = len(valid_contours)
        vis = base_rgb.copy()
        cv2.drawContours(vis, valid_contours, -1, (0, 220, 80), 2)
        for idx, cnt in enumerate(valid_contours, start=1):
            m = cv2.moments(cnt)
            if m["m00"] > 0:
                cx_p = int(m["m10"] / m["m00"])
                cy_p = int(m["m01"] / m["m00"])
                cv2.putText(vis, str(idx), (cx_p - 8, cy_p + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 60, 40), 1)
        annotated_imgs[meth_name] = vis
        save_image(vis, after_dir / f"{name}_{meth_name}_contours.png")

    save_csv(contour_rows, out_root / "contours.csv")

    # График 1: Сырые и очищенные маски
    fig, ax = plt.subplots(2, 3, figsize=(12, 7.2))
    for col, m_name in enumerate(("sobel", "scharr", "canny")):
        ax[0, col].imshow(methods[m_name], cmap="gray")
        ax[0, col].set_title(f"{m_name.upper()} (сырая маска)")
        ax[0, col].axis("off")
        ax[1, col].imshow(cleaned_masks[m_name], cmap="gray")
        ax[1, col].set_title(f"{m_name.upper()} (после морфологии)")
        ax[1, col].axis("off")
    fig.tight_layout()
    fig.savefig(out_root / "edge_masks.png", dpi=200)
    plt.close(fig)

    # График 2: Контуры на кадре
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
    for col, m_name in enumerate(("sobel", "scharr", "canny")):
        ax[col].imshow(annotated_imgs[m_name])
        ax[col].set_title(f"{m_name.upper()}: объектов = {counts[m_name]}")
        ax[col].axis("off")
    fig.tight_layout()
    fig.savefig(out_root / "contours_comparison.png", dpi=200)
    plt.close(fig)

    # График 3: Количество объектов и распределение площадей
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    names_m = ["Sobel", "Scharr", "Canny"]
    vals_m = [counts["sobel"], counts["scharr"], counts["canny"]]
    ax[0].bar(names_m, vals_m, color=["#444444", "#777777", "#111111"])
    ax[0].set(ylabel="Количество объектов", title="Число найденных объектов после фильтрации")
    ax[0].grid(True, axis="y", alpha=0.3)

    for m_name, lbl in (("sobel", "Sobel"), ("scharr", "Scharr"), ("canny", "Canny")):
        areas = [r["area_px"] for r in contour_rows if r["method"] == m_name]
        if areas:
            ax[1].hist(areas, bins=12, alpha=0.5, label=lbl)
    ax[1].set(xlabel="Площадь, пикс.", ylabel="Число объектов", title="Распределение площадей контуров")
    ax[1].legend()
    ax[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_root / "area_distribution.png", dpi=200)
    plt.close(fig)

    summary = {
        "variant": 2,
        "image": name,
        "shape": list(img.shape),
        "counts": counts,
        "min_area": min_area,
        "max_area": max_area,
    }
    save_json(summary, out_root / "summary.json")
    print(f"[Вариант 2] Готово: '{name}', объектов найдено -> {counts}")
    return summary
