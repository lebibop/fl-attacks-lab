"""Совместимость с RUN_SELF_TESTS в Kaggle-ноутбуке.

Ноутбук запускает pytest только для этого файла. pytest затем вызывает
полный набор unittest. При пропущенных тестах реальной федерации считаем
проверку НЕПОЛНОЙ, а не успешной: нельзя переходить к долгим запускам.
"""
import unittest
from pathlib import Path


def test_all_project_checks():
    suite = unittest.defaultTestLoader.discover(
        start_dir=str(Path(__file__).resolve().parent), pattern="test_*.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise AssertionError(f"Тесты провалились: {len(result.failures)} failures; "
                             f"{len(result.errors)} errors")
    if result.skipped:
        raise AssertionError(
            f"Пропущены {len(result.skipped)} важные интеграционные проверки Flower. "
            "Установи зависимости проекта командой uv sync и запусти тесты повторно."
        )
