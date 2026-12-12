import sys
import unittest
from pathlib import Path

from src import run_pipeline as P

STAGE_OUTPUT = """
C:\\Python\\Lib\\site-packages\\requests\\__init__.py:113: RequestsDependencyWarning: urllib3 (2.6.3) doesn't match a supported version!
  warnings.warn(
C:\\Python\\Lib\\site-packages\\torch\\jit\\_script.py:1491: FutureWarning: `torch.jit.script` is deprecated.
  warnings.warn(
C:\\Python\\Lib\\site-packages\\torch\\jit\\_trace.py:1006: FutureWarning: `torch.jit.trace` is deprecated.
  warnings.warn(
C:\\Python\\Lib\\site-packages\\foo\\bar.py:7: UserWarning: something new
  warnings.warn(
Виявлено профілів клітин: 1889


Розрахункова площа клітини: 154.2628 мкм²
Результат збережено: {root}

"""


class CleanOutputTests(unittest.TestCase):
    def test_paths_become_relative_to_the_project(self):
        path = P.PROJECT_DIR / "data" / "results" / "cell_size_zst_001.txt"
        self.assertEqual(P.short_paths(f"Saved to: {path}"), f"Saved to: {Path('data', 'results', 'cell_size_zst_001.txt')}")
        self.assertEqual(P.short_paths(P.PROJECT_DIR.as_posix() + "/data"), "data")
        self.assertEqual(P.short_paths(str(P.PROJECT_DIR)), ".")

    def test_warnings_take_one_ukrainian_line_with_repeats_and_blank_runs_collapse(self):
        path = P.PROJECT_DIR / "data" / "results" / "cell_size_zst_001.txt"
        lines = P.clean_output(STAGE_OUTPUT.format(root=path)).splitlines()
        self.assertEqual(lines, [
            "попередження (requests, RequestsDependencyWarning): версії urllib3 / chardet / charset_normalizer "
            "не збігаються з підтримуваними requests",
            "попередження (torch, FutureWarning): функція torch.jit застаріла (×2)",
            "попередження (foo, UserWarning): «something new»",
            "Виявлено профілів клітин: 1889",
            "",
            "Розрахункова площа клітини: 154.2628 мкм²",
            f"Результат збережено: {Path('data', 'results', 'cell_size_zst_001.txt')}",
        ])

    def test_traceback_lines_are_ukrainian(self):
        output = P.clean_output(
            "Traceback (most recent call last):\n"
            '  File "C:\\x\\count_cells.py", line 51, in read_voxel_size\n'
            "    raise FileNotFoundError(...)\n"
            "FileNotFoundError: Не знайдено файл розмірів вокселя: x.txt\n"
        )
        self.assertEqual(output.splitlines(), [
            "Трасування помилки (останній виклик — унизу):",
            '  Файл "C:\\x\\count_cells.py", рядок 51, у read_voxel_size',
            "    raise FileNotFoundError(...)",
            "FileNotFoundError: Не знайдено файл розмірів вокселя: x.txt",
        ])

    def test_console_shows_only_key_lines(self):
        output = P.clean_output(STAGE_OUTPUT.format(root="x"))
        self.assertEqual(P.key_lines(output), [
            "Виявлено профілів клітин: 1889",
            "Розрахункова площа клітини: 154.2628 мкм²",
        ])


class CommandAndSummaryTests(unittest.TestCase):
    def test_command_names_python_and_quotes_paths_with_spaces(self):
        text = P.command_text([sys.executable, "-m", "src.x", "--dir", str(P.PROJECT_DIR / "data"), "--out", "a b"])
        self.assertEqual(text, 'python -m src.x --dir data --out "a b"')

    def test_stack_summary_collects_the_main_numbers(self):
        outputs = [
            "Мертвих зон: 37 на 14 із 29 зрізів; тривимірних зон: 3 (перекриття ≥ 1 пікс.)",
            "Очікувана кількість клітин у видимій частині E[N]: 3848.12\nТочкова оцінка (ціле число): 3848\n"
            "Точкова оцінка для всього сфероїда (ціле число): 6950",
            "Ядер із червоним маркером: 245 на 22 із 29 зрізів",
            "Монте-Карло N (видима частина): середнє=3847.72, sd=57.38, медіана=3847.60, 95%=[3737.14; 3961.88]\n"
            "Монте-Карло N (весь сфероїд): середнє=6949.50, sd=103.62, медіана=6949.10, 95%=[6750.32; 7155.40]",
        ]
        self.assertEqual(
            P.stack_summary(outputs),
            "клітин, видима частина: ≈ 3848, Монте-Карло 3848 (95%: 3737–3962); "
            "клітин, весь сфероїд (еліпсоїд): ≈ 6950, Монте-Карло 6950 (95%: 6750–7155); "
            "мертві зони: 37 на 14 зрізах, 3 тривимірних; червоних ядер 245",
        )
        self.assertEqual(
            P.stack_summary(["Точкова оцінка (ціле число): 3848"]), "клітин, видима частина: ≈ 3848"
        )
        instanseg = ("[zst_001] Тривимірних зон: 8 | Об'єм мертвих зон: 78866.7 мкм³ (0.82% об'єму сфероїда) | "
                     "Зв'язків між зрізами: 48")
        self.assertEqual(P.stack_summary([instanseg]), "мертві зони (InstanSeg): 8 тривимірних, 78866.7 мкм³")
        self.assertEqual(P.stack_summary(["nothing to report"]), "")

    def test_format_seconds(self):
        self.assertEqual(P.format_seconds(4.25), "4.2 с")
        self.assertEqual(P.format_seconds(65), "1 хв 05 с")


if __name__ == "__main__":
    unittest.main()
