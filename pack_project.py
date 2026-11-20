"""Создать ZIP с файлами проекта в папке zip/ рядом с этим скриптом.

Запуск:
    python3 pack_project.py
"""

from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile


# В архив попадут только эти пять элементов из корня проекта.
INCLUDE = (
    "uv.lock",
    "configs",
    "pyproject.toml",
    "run.py",
    "src",
)

PROJECT_DIR = Path(__file__).resolve().parent
ZIP_DIR = PROJECT_DIR / "zip"
ARCHIVE_PATH = ZIP_DIR / "fl-attacks-lab.zip"


def main() -> None:
    # Сначала проверяем исходники: при ошибке существующий архив не трогаем.
    missing = [name for name in INCLUDE if not (PROJECT_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Не найдены обязательные файлы/папки: " + ", ".join(missing)
        )

    files = []
    directories = []
    for name in INCLUDE:
        item = PROJECT_DIR / name
        entries = [item] if item.is_file() else [item, *sorted(item.rglob("*"))]
        for path in entries:
            if path.is_symlink():
                raise ValueError(f"Символические ссылки не поддерживаются: {path}")
            if path.is_file():
                files.append(path)
            elif path.is_dir():
                directories.append(path)

    # ВНИМАНИЕ: всё содержимое папки zip/ удаляется при каждом запуске.
    if ZIP_DIR.is_symlink():
        raise ValueError(f"Папка архива не должна быть символической ссылкой: {ZIP_DIR}")
    if ZIP_DIR.exists():
        if not ZIP_DIR.is_dir():
            raise ValueError(f"Вместо папки zip найден файл: {ZIP_DIR}")
        shutil.rmtree(ZIP_DIR)
    ZIP_DIR.mkdir()

    # Упаковываем только выбранные исходники; сам скрипт и папка zip/ исключены.
    with ZipFile(ARCHIVE_PATH, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in directories:
            relative = path.relative_to(PROJECT_DIR).as_posix()
            archive.write(path, arcname=f"fl-attacks-lab/{relative}/")
        for path in files:
            relative = path.relative_to(PROJECT_DIR).as_posix()
            archive.write(path, arcname=f"fl-attacks-lab/{relative}")

    print(f"[OK] Архив готов: {ARCHIVE_PATH}")
    print(f"[OK] Упаковано файлов: {len(files)}")


if __name__ == "__main__":
    main()
