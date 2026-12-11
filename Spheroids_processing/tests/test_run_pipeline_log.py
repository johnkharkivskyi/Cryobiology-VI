import sys
import unittest
from pathlib import Path

from src import run_pipeline as P

STAGE_OUTPUT = """
C:\\Python\\Lib\\site-packages\\requests\\__init__.py:113: RequestsDependencyWarning: urllib3 doesn't match!
  warnings.warn(
C:\\Python\\Lib\\site-packages\\torch\\jit\\_script.py:1491: FutureWarning: `torch.jit.script` is deprecated.
  warnings.warn(
C:\\Python\\Lib\\site-packages\\torch\\jit\\_script.py:1491: FutureWarning: `torch.jit.script` is deprecated.
  warnings.warn(
Processing complete. Total objects detected: 1889


Calculated Unit Cell Area: 154.2628 um^2
Saved result to: {root}

"""


class CleanOutputTests(unittest.TestCase):
    def test_paths_become_relative_to_the_project(self):
        path = P.PROJECT_DIR / "data" / "results" / "cell_size_zst_001.txt"
        self.assertEqual(P.short_paths(f"Saved to: {path}"), f"Saved to: {Path('data', 'results', 'cell_size_zst_001.txt')}")
        self.assertEqual(P.short_paths(P.PROJECT_DIR.as_posix() + "/data"), "data")
        self.assertEqual(P.short_paths(str(P.PROJECT_DIR)), ".")

    def test_warnings_take_one_line_with_repeats_and_blank_runs_collapse(self):
        path = P.PROJECT_DIR / "data" / "results" / "cell_size_zst_001.txt"
        lines = P.clean_output(STAGE_OUTPUT.format(root=path)).splitlines()
        self.assertEqual(lines, [
            "warning (requests): RequestsDependencyWarning: urllib3 doesn't match!",
            "warning (torch): FutureWarning: `torch.jit.script` is deprecated. (x2)",
            "Processing complete. Total objects detected: 1889",
            "",
            "Calculated Unit Cell Area: 154.2628 um^2",
            f"Saved result to: {Path('data', 'results', 'cell_size_zst_001.txt')}",
        ])

    def test_console_shows_only_key_lines(self):
        output = P.clean_output(STAGE_OUTPUT.format(root="x"))
        self.assertEqual(P.key_lines(output), [
            "Processing complete. Total objects detected: 1889",
            "Calculated Unit Cell Area: 154.2628 um^2",
        ])


class CommandAndSummaryTests(unittest.TestCase):
    def test_command_names_python_and_quotes_paths_with_spaces(self):
        text = P.command_text([sys.executable, "-m", "src.x", "--dir", str(P.PROJECT_DIR / "data"), "--out", "a b"])
        self.assertEqual(text, 'python -m src.x --dir data --out "a b"')

    def test_stack_summary_collects_the_main_numbers(self):
        outputs = [
            "Dead zones: 37 on 14 of 29 slices; 3 across slices (overlap >= 1 px)",
            "Expected cell count E[N]: 3848.12\nInteger point estimate: 3848",
            "Red-labelled nuclei: 245 on 22 of 29 slices",
            "Monte Carlo N: mean=3847.72, sd=57.38, median=3847.60, 95%=[3737.14; 3961.88]",
        ]
        self.assertEqual(
            P.stack_summary(outputs),
            "клітин ≈ 3848; Монте-Карло 3848 (95%: 3737–3962); мертві зони: 37 на 14 зрізах, 3 тривимірних; "
            "червоних ядер 245",
        )
        instanseg = "[zst_001] Zones: 8 | Total dead-zone volume: 78,866.7 um^3 (0.82% of cell) | Edges: 48"
        self.assertEqual(P.stack_summary([instanseg]), "мертві зони (InstanSeg): 8 тривимірних, 78,866.7 мкм³")
        self.assertEqual(P.stack_summary(["nothing to report"]), "")

    def test_format_seconds(self):
        self.assertEqual(P.format_seconds(4.25), "4.2 с")
        self.assertEqual(P.format_seconds(65), "1 хв 05 с")


if __name__ == "__main__":
    unittest.main()
