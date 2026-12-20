"""Вариант 1: Шумоподавление (гауссов и медианный фильтры) и контраст (HE и CLAHE)."""

from pathlib import Path
from typing import Any
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from src.common import calc_psnr_ssim, image_entropy, load_image, save_csv, save_image, save_json


def add_gaussian_noise(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Добавить гауссов шум со СКО sigma к uint8-изображению."""
    noisy = img.astype(np.float64) + rng.normal(0.0, sigma, size=img.shape)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def run_variant1(cfg: dict[str, Any], data_override: str | None = None) -> dict[str, Any]:
    """Выполнить пайплайн варианта 1 и сохранить все результаты."""
    vcfg = cfg["variant1"]
    out_root = Path(cfg["out_dir"]) / "variant1"
    before_dir = out_root / "before"
    after_dir = out_root / "after"

    source = data_override or vcfg["image"]
    img, name = load_image(source, data_dir=cfg["data_dir"], grayscale=True)
    save_image(img, before_dir / f"{name}_orig.png")

    rng = np.random.default_rng(int(cfg["seed"]))
    sigmas = [float(s) for s in vcfg["sigmas"]]
    k_gauss = int(vcfg["gaussian_kernel"])
    k_med = int(vcfg["median_kernel"])
    ex_sigma = float(vcfg["example_sigma"])

    noise_rows: list[dict[str, Any]] = []
    ex_noisy = img
    ex_gauss = img
    ex_med = img

    for sigma in sigmas:
        noisy = add_gaussian_noise(img, sigma, rng)
        gauss = cv2.GaussianBlur(noisy, (k_gauss, k_gauss), 0)
        med = cv2.medianBlur(noisy, k_med)

        p_n, s_n = calc_psnr_ssim(img, noisy)
        p_g, s_g = calc_psnr_ssim(img, gauss)
        p_m, s_m = calc_psnr_ssim(img, med)

        noise_rows.append({
            "sigma": sigma,
            "psnr_noisy": round(p_n, 3), "ssim_noisy": round(s_n, 4),
            "psnr_gaussian": round(p_g, 3), "ssim_gaussian": round(s_g, 4),
            "psnr_median": round(p_m, 3), "ssim_median": round(s_m, 4),
        })

        if abs(sigma - ex_sigma) < 1e-6:
            ex_noisy, ex_gauss, ex_med = noisy, gauss, med
            save_image(noisy, before_dir / f"{name}_noisy_s{int(sigma)}.png")
            save_image(gauss, after_dir / f"{name}_gauss_s{int(sigma)}.png")
            save_image(med, after_dir / f"{name}_median_s{int(sigma)}.png")

    save_csv(noise_rows, out_root / "metrics_noise_summary.csv")

    # Контраст: глобальное выравнивание гистограммы и CLAHE
    eq_global = cv2.equalizeHist(img)
    tile = tuple(int(x) for x in vcfg["clahe_tile_grid_size"])
    clahe_obj = cv2.createCLAHE(clipLimit=float(vcfg["clahe_clip_limit"]), tileGridSize=tile)
    eq_clahe = clahe_obj.apply(img)

    save_image(eq_global, after_dir / f"{name}_hist_eq.png")
    save_image(eq_clahe, after_dir / f"{name}_clahe.png")

    contrast_rows = []
    for label, arr in (("original", img), ("hist_eq", eq_global), ("clahe", eq_clahe)):
        psnr_v, ssim_v = calc_psnr_ssim(img, arr) if label != "original" else (float("inf"), 1.0)
        contrast_rows.append({
            "method": label,
            "mean": round(float(arr.mean()), 2),
            "std": round(float(arr.std()), 2),
            "entropy": round(image_entropy(arr), 3),
            "psnr_vs_orig": round(psnr_v, 3) if np.isfinite(psnr_v) else "inf",
            "ssim_vs_orig": round(ssim_v, 4),
        })
    save_csv(contrast_rows, out_root / "metrics_contrast.csv")

    # График PSNR/SSIM от sigma
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    s_vals = [r["sigma"] for r in noise_rows]
    for key, style, lbl in (
        ("noisy", "k:o", "Зашумлённое"),
        ("gaussian", "k-s", f"Гауссов ({k_gauss}x{k_gauss})"),
        ("median", "k--^", f"Медианный ({k_med}x{k_med})"),
    ):
        ax[0].plot(s_vals, [r[f"psnr_{key}"] for r in noise_rows], style, label=lbl)
        ax[1].plot(s_vals, [r[f"ssim_{key}"] for r in noise_rows], style, label=lbl)
    ax[0].set(xlabel="Уровень шума sigma", ylabel="PSNR, дБ", title="Зависимость PSNR от уровня шума")
    ax[1].set(xlabel="Уровень шума sigma", ylabel="SSIM", title="Зависимость SSIM от уровня шума")
    for a in ax:
        a.grid(True, alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(out_root / "noise_psnr_ssim.png", dpi=200)
    plt.close(fig)

    # Наглядное сравнение фильтров
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.8))
    for a, arr, ttl in (
        (ax[0], img, "Исходное"),
        (ax[1], ex_noisy, f"Шум sigma={int(ex_sigma)}"),
        (ax[2], ex_gauss, f"Гауссов ({k_gauss}x{k_gauss})"),
        (ax[3], ex_med, f"Медианный ({k_med}x{k_med})"),
    ):
        a.imshow(arr, cmap="gray", vmin=0, vmax=255)
        a.set_title(ttl)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(out_root / "filtering_comparison.png", dpi=200)
    plt.close(fig)

    # Сравнение контраста и гистограмм
    fig, ax = plt.subplots(2, 3, figsize=(12, 7))
    for col, (arr, ttl) in enumerate((
        (img, "Исходное"),
        (eq_global, "EqualizeHist"),
        (eq_clahe, f"CLAHE (clip={vcfg['clahe_clip_limit']})"),
    )):
        ax[0, col].imshow(arr, cmap="gray", vmin=0, vmax=255)
        ax[0, col].set_title(ttl)
        ax[0, col].axis("off")
        ax[1, col].hist(arr.ravel(), bins=64, range=(0, 255), color="black", alpha=0.75)
        ax[1, col].set(xlabel="Яркость", ylabel="Число пикселей")
    fig.tight_layout()
    fig.savefig(out_root / "contrast_comparison.png", dpi=200)
    plt.close(fig)

    summary = {
        "variant": 1,
        "image": name,
        "shape": list(img.shape),
        "noise_metrics": noise_rows,
        "contrast_metrics": contrast_rows,
    }
    save_json(summary, out_root / "summary.json")
    print(f"[Вариант 1] Готово: изображение '{name}', результаты в '{out_root}'.")
    return summary
