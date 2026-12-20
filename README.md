# Лабораторная работа № 1 — Обработка изображений

Реализованы все три варианта задания единым CLI на Python (NumPy, OpenCV, Pillow, scikit-image, matplotlib).
По умолчанию используются встроенные изображения `skimage.data` (`camera`, `coins`, `astronaut`), которые автоматически сохраняются в `data/`, а также поддерживаются любые собственные изображения через `--data`.

## Варианты

- **Вариант 1 — шумоподавление и контраст (`camera`):** гауссов и медианный фильтры на шуме `sigma = 5..40`, оценка PSNR/SSIM, глобальное выравнивание гистограммы и CLAHE.
- **Вариант 2 — границы и контуры (`coins`):** Sobel, Scharr и Canny, морфологическая очистка масок, поиск внешних контуров, фильтрация по площади и подсчёт объектов.
- **Вариант 3 — сегментация по цвету (`astronaut`):** перевод RGB -> HSV, пороги для 3 классов, очистка морфологией, `regionprops`, цветовая разметка.

## Быстрый старт (Windows)

    py -3.12 -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt

    # Запуск всех трёх вариантов
    python -m src all

    # Запуск отдельного варианта (1, 2 или 3)
    python -m src 2

    # Переопределение параметров из командной строки
    python -m src 2 --set variant2.min_area=300 --set variant2.canny_low=60

    # Сборка отчёта report.pdf и report.md
    python scripts/build_report.py

## Структура проекта

    cv-lab1/
    ├── configs/default.json    # Параметры всех вариантов
    ├── data/                   # Входные изображения
    ├── out/                    # Результаты «до/после», графики и CSV
    ├── scripts/build_report.py # Генератор отчёта PDF
    ├── src/                    # Исходный код CLI
    ├── report.md               # Текстовый отчёт
    ├── report.pdf              # Готовый PDF-отчёт
    ├── requirements.txt        # Зависимости
    └── README.md               # Документация
