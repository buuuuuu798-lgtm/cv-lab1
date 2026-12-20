"""Скрипт автоматической сборки отчёта report.md и report.pdf из результатов в out/."""

import json
from pathlib import Path
import matplotlib
from fpdf import FPDF


def find_cyrillic_fonts() -> tuple[Path, Path]:
    """Найти шрифты с поддержкой кириллицы (DejaVuSans из matplotlib или системный Arial)."""
    mpl_ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    reg = mpl_ttf / "DejaVuSans.ttf"
    bold = mpl_ttf / "DejaVuSans-Bold.ttf"
    if reg.exists() and bold.exists():
        return reg, bold
    win_reg = Path(r"C:\Windows\Fonts\arial.ttf")
    win_bold = Path(r"C:\Windows\Fonts\arialbd.ttf")
    if win_reg.exists() and win_bold.exists():
        return win_reg, win_bold
    raise FileNotFoundError("Не найден TTF-шрифт с поддержкой кириллицы.")


def main() -> None:
    """Сформировать report.md и report.pdf на основе out/*/summary.json и графиков."""
    out_dir = Path("out")
    s1 = json.loads((out_dir / "variant1" / "summary.json").read_text(encoding="utf-8"))
    s2 = json.loads((out_dir / "variant2" / "summary.json").read_text(encoding="utf-8"))
    s3 = json.loads((out_dir / "variant3" / "summary.json").read_text(encoding="utf-8"))

    md_lines = [
        "# Отчёт по лабораторной работе № 1: Обработка изображений",
        "",
        "Цель работы: освоить базовый пайплайн цифровой обработки изображений на Python (NumPy, OpenCV, Pillow, scikit-image, matplotlib) и обосновать выбор методов и параметров.",
        "",
        "## Вариант 1. Шумоподавление и контраст",
        f"Исходное изображение: `{s1['image']}` ({s1['shape'][0]}x{s1['shape'][1]}).",
        "",
        "| sigma | PSNR шум | PSNR Гаусс | PSNR Медиан | SSIM шум | SSIM Гаусс | SSIM Медиан |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in s1["noise_metrics"]:
        md_lines.append(
            f"| {r['sigma']} | {r['psnr_noisy']} | {r['psnr_gaussian']} | {r['psnr_median']} | "
            f"{r['ssim_noisy']} | {r['ssim_gaussian']} | {r['ssim_median']} |"
        )

    md_lines += [
        "",
        "Вывод: медианный и гауссов фильтры существенно повышают PSNR и SSIM при сильном шуме (sigma >= 15); CLAHE усиливает локальный контраст мягче глобального выравнивания гистограммы без пересветов.",
        "",
        "## Вариант 2. Границы и контуры объектов",
        f"Исходное изображение: `{s2['image']}` ({s2['shape'][0]}x{s2['shape'][1]}), диапазон площади: {s2['min_area']}..{s2['max_area']} пикс.",
        f"Найдено объектов: Sobel = {s2['counts']['sobel']}, Scharr = {s2['counts']['scharr']}, Canny = {s2['counts']['canny']}.",
        "",
        "Вывод: морфологическое закрытие и заполнение полостей устраняют разрывы контуров монет, а фильтрация по площади отсекает мелкий фоновый шум.",
        "",
        "## Вариант 3. Цветовая сегментация (HSV)",
        f"Исходное изображение: `{s3['image']}` ({s3['shape'][0]}x{s3['shape'][1]}).",
        "",
    ]
    for c in s3["classes"]:
        md_lines.append(f"- {c['label_ru']} ({c['class']}): объектов {c['object_count']}, площадь {c['total_area_px']} пикс. ({c['share_percent']}%)")

    Path("report.md").write_text("\n".join(md_lines), encoding="utf-8")

    # Генерация report.pdf
    reg_font, bold_font = find_cyrillic_fonts()
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_font("Body", "", str(reg_font))
    pdf.add_font("Body", "B", str(bold_font))

    def heading(text: str) -> None:
        pdf.set_font("Body", "B", 13)
        pdf.ln(3)
        pdf.multi_cell(0, 7, text)
        pdf.ln(1)

    def body(text: str) -> None:
        pdf.set_font("Body", "", 10)
        pdf.multi_cell(0, 5.5, text)
        pdf.ln(1)

    def add_img(img_path: Path, width: int = 175) -> None:
        if img_path.exists():
            pdf.image(str(img_path), w=width)
            pdf.ln(3)

    pdf.add_page()
    pdf.set_font("Body", "B", 16)
    pdf.multi_cell(0, 9, "Лабораторная работа № 1: Обработка изображений")
    pdf.ln(2)
    body(
        "Цель работы: освоить базовый пайплайн обработки изображений на Python (NumPy, OpenCV, "
        "Pillow, scikit-image, matplotlib), реализовать все три варианта с вынесенными в JSON-конфиг "
        "и CLI параметрами и сравнить качество методов."
    )

    heading(f"1. Вариант 1 — Шумоподавление и контраст (изображение: {s1['image']})")
    body(
        "Сравнены гауссов и медианный фильтры на синтетическом гауссовом шуме (sigma = 5..40), "
        "а также глобальное выравнивание гистограммы и адаптивный метод CLAHE."
    )
    for r in s1["noise_metrics"]:
        body(
            f"sigma={int(r['sigma']):2d}: шум PSNR={r['psnr_noisy']} дБ (SSIM={r['ssim_noisy']}), "
            f"Гаусс PSNR={r['psnr_gaussian']} дБ (SSIM={r['ssim_gaussian']}), "
            f"Медиан PSNR={r['psnr_median']} дБ (SSIM={r['ssim_median']})"
        )
    add_img(out_dir / "variant1" / "noise_psnr_ssim.png", 170)
    add_img(out_dir / "variant1" / "filtering_comparison.png", 180)
    add_img(out_dir / "variant1" / "contrast_comparison.png", 175)

    pdf.add_page()
    heading(f"2. Вариант 2 — Границы и контуры объектов (изображение: {s2['image']})")
    body(
        f"Выделены границы методами Sobel, Scharr (порог по 85-му перцентилю) и Canny, "
        f"применено морфологическое закрытие, заполнение полостей и фильтрация по площади ({s2['min_area']}..{s2['max_area']} пикс.). "
        f"Количество объектов: Sobel = {s2['counts']['sobel']}, Scharr = {s2['counts']['scharr']}, Canny = {s2['counts']['canny']}."
    )
    add_img(out_dir / "variant2" / "edge_masks.png", 175)
    add_img(out_dir / "variant2" / "contours_comparison.png", 180)
    add_img(out_dir / "variant2" / "area_distribution.png", 170)

    pdf.add_page()
    heading(f"3. Вариант 3 — Сегментация по цвету в HSV (изображение: {s3['image']})")
    body("Выполнена пороговая сегментация в пространстве HSV для 3 классов, очистка морфологией и расчёт признаков через regionprops:")
    for c in s3["classes"]:
        body(f"- {c['label_ru']} ({c['class']}): объектов {c['object_count']}, площадь {c['total_area_px']} пикс. ({c['share_percent']}%)")
    add_img(out_dir / "variant3" / "segmentation_steps.png", 180)
    add_img(out_dir / "variant3" / "class_stats.png", 170)

    heading("4. Общие выводы")
    body(
        "Все параметры обработки вынесены в configs/default.json и переопределяются через аргументы CLI (--set). "
        "Оценка качества на синтетическом шуме, морфологическая постобработка масок границ и переход в пространство HSV "
        "позволяют воспроизводимо подбирать оптимальные параметры под конкретную задачу."
    )

    pdf.output("report.pdf")
    print("Отчёт успешно собран: report.md и report.pdf")


if __name__ == "__main__":
    main()
