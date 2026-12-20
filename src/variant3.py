"""Вариант 3: Сегментация по цвету в HSV, морфология и расчёт площадей через regionprops."""

from pathlib import Path
from typing import Any
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.measure import label, regionprops
from src.common import load_image, save_csv, save_image, save_json


def run_variant3(cfg: dict[str, Any], data_override: str | None = None) -> dict[str, Any]:
    """Выполнить пайплайн варианта 3 и сохранить все результаты."""
    vcfg = cfg["variant3"]
    out_root = Path(cfg["out_dir"]) / "variant3"
    before_dir = out_root / "before"
    after_dir = out_root / "after"

    source = data_override or vcfg["image"]
    rgb, name = load_image(source, data_dir=cfg["data_dir"], grayscale=False)
    save_image(rgb, before_dir / f"{name}_orig.png")

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    k_size = int(vcfg["morph_kernel"])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    min_area = int(vcfg["min_area"])
    alpha = float(vcfg["overlay_alpha"])

    overlay = rgb.astype(np.float64).copy()
    region_rows: list[dict[str, Any]] = []
    class_summary: list[dict[str, Any]] = []
    raw_masks: list[tuple[str, np.ndarray]] = []
    clean_masks: list[tuple[str, np.ndarray]] = []

    for cls in vcfg["classes"]:
        cname = cls["name"]
        low = np.array(cls["hsv_low"], dtype=np.uint8)
        high = np.array(cls["hsv_high"], dtype=np.uint8)
        color = np.array(cls["color_rgb"], dtype=np.float64)

        raw = cv2.inRange(hsv, low, high)
        raw_masks.append((cls["label_ru"], raw))
        save_image(raw, before_dir / f"{name}_{cname}_raw.png")

        opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

        lbl_img = label(closed > 0)
        cleaned = np.zeros_like(closed)
        props = regionprops(lbl_img)

        total_area = 0
        kept = 0
        for p in props:
            if p.area >= min_area:
                kept += 1
                total_area += int(p.area)
                cleaned[lbl_img == p.label] = 255
                region_rows.append({
                    "class": cname,
                    "region_id": kept,
                    "area_px": int(p.area),
                    "perimeter_px": round(float(p.perimeter), 1),
                    "centroid_y": round(float(p.centroid[0]), 1),
                    "centroid_x": round(float(p.centroid[1]), 1),
                })

        clean_masks.append((cls["label_ru"], cleaned))
        save_image(cleaned, after_dir / f"{name}_{cname}_clean.png")

        mask_bool = cleaned > 0
        overlay[mask_bool] = (1.0 - alpha) * overlay[mask_bool] + alpha * color

        pct_area = 100.0 * total_area / (rgb.shape[0] * rgb.shape[1])
        class_summary.append({
            "class": cname,
            "label_ru": cls["label_ru"],
            "object_count": kept,
            "total_area_px": total_area,
            "share_percent": round(pct_area, 2),
        })

    overlay_u8 = np.clip(np.round(overlay), 0, 255).astype(np.uint8)
    save_image(overlay_u8, after_dir / f"{name}_overlay.png")
    save_csv(region_rows, out_root / "regions.csv")

    # График 1: этапы масок и итоговая разметка
    n_cls = len(vcfg["classes"])
    fig, ax = plt.subplots(2, n_cls + 1, figsize=(13, 6.8))
    ax[0, 0].imshow(rgb)
    ax[0, 0].set_title("Исходное фото")
    ax[0, 0].axis("off")
    ax[1, 0].imshow(overlay_u8)
    ax[1, 0].set_title("Цветовая разметка")
    ax[1, 0].axis("off")

    for idx in range(n_cls):
        lbl_ru, r_mask = raw_masks[idx]
        _, c_mask = clean_masks[idx]
        ax[0, idx + 1].imshow(r_mask, cmap="gray")
        ax[0, idx + 1].set_title(f"{lbl_ru} (сырая)")
        ax[0, idx + 1].axis("off")
        ax[1, idx + 1].imshow(c_mask, cmap="gray")
        ax[1, idx + 1].set_title(f"{lbl_ru} (очищенная)")
        ax[1, idx + 1].axis("off")
    fig.tight_layout()
    fig.savefig(out_root / "segmentation_steps.png", dpi=200)
    plt.close(fig)

    # График 2: статистика по классам
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = [c["label_ru"] for c in class_summary]
    ax[0].bar(labels, [c["total_area_px"] for c in class_summary], color="#336699")
    ax[0].set(ylabel="Суммарная площадь, пикс.", title="Площадь классов")
    ax[0].tick_params(axis="x", rotation=12)
    ax[0].grid(True, axis="y", alpha=0.3)

    ax[1].bar(labels, [c["object_count"] for c in class_summary], color="#448855")
    ax[1].set(ylabel="Число областей", title="Количество объектов по классам")
    ax[1].tick_params(axis="x", rotation=12)
    ax[1].grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_root / "class_stats.png", dpi=200)
    plt.close(fig)

    summary = {
        "variant": 3,
        "image": name,
        "shape": list(rgb.shape),
        "classes": class_summary,
    }
    save_json(summary, out_root / "summary.json")
    print(f"[Вариант 3] Готово: '{name}', классы -> {[(c['class'], c['object_count']) for c in class_summary]}")
    return summary
