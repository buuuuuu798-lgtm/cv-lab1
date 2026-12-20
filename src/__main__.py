"""Единая точка входа CLI для всех вариантов лабораторной работы № 1."""

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any
from src.variant1 import run_variant1
from src.variant2 import run_variant2
from src.variant3 import run_variant3


def set_nested(cfg: dict[str, Any], dotted_key: str, raw_val: str) -> None:
    """Переопределить параметр конфига по ключу вида section.param=value."""
    if "=" not in raw_val and "=" not in dotted_key:
        raise ValueError(f"Некорректный формат --set: '{dotted_key}'")
    parts = dotted_key.split(".")
    cur: Any = cfg
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            raise KeyError(f"Ключ '{dotted_key}' не найден в конфиге.")
        cur = cur[part]
    try:
        parsed = json.loads(raw_val)
    except json.JSONDecodeError:
        parsed = raw_val
    cur[parts[-1]] = parsed


def main() -> int:
    """Разобрать аргументы CLI и запустить выбранный вариант (1, 2, 3 или all)."""
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="Лабораторная работа № 1: обработка изображений (варианты 1, 2, 3).",
    )
    parser.add_argument(
        "variant",
        nargs="?",
        default="all",
        choices=["1", "2", "3", "all"],
        help="Номер варианта (1, 2, 3) или all для запуска всех вариантов (по умолчанию: all).",
    )
    parser.add_argument("--config", default="configs/default.json", help="Путь к JSON-конфигу.")
    parser.add_argument("--out", default=None, help="Каталог результатов (переопределяет конфиг).")
    parser.add_argument("--data-dir", default=None, help="Каталог данных (переопределяет конфиг).")
    parser.add_argument("--data", default=None, help="Своё изображение (имя файла или путь).")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Переопределение параметра конфига, например --set variant2.min_area=300.",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        print(f"Ошибка: файл конфига '{cfg_path}' не найден.", file=sys.stderr)
        return 1

    cfg = copy.deepcopy(json.loads(cfg_path.read_text(encoding="utf-8")))
    if args.out:
        cfg["out_dir"] = args.out
    if args.data_dir:
        cfg["data_dir"] = args.data_dir

    for item in args.set:
        if "=" not in item:
            print(f"Ошибка: ожидалось KEY=VALUE, получено '{item}'.", file=sys.stderr)
            return 1
        k, v = item.split("=", 1)
        try:
            set_nested(cfg, k.strip(), v.strip())
        except KeyError as exc:
            print(f"Ошибка: {exc}", file=sys.stderr)
            return 1

    try:
        if args.variant in ("1", "all"):
            run_variant1(cfg, data_override=args.data)
        if args.variant in ("2", "all"):
            run_variant2(cfg, data_override=args.data)
        if args.variant in ("3", "all"):
            run_variant3(cfg, data_override=args.data)
    except Exception as exc:
        print(f"Ошибка выполнения: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
