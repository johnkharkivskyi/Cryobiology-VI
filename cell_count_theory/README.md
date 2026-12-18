# cell_count_theory: theory of the cell-count estimate and its verification

These are the documents behind section 4 of the explanatory note. The code that implements the estimate is in `../Spheroids_processing/src/cell_count/`.

| File | Content |
| --- | --- |
| `Теорія_оцінки_кількості_клітин_у_сфероїді_розподіл,_шари,_похибки.md` | Original theory (Ukrainian). Cells are spheres with a lognormal diameter filling P x V of the spheroid. It derives E[N] and Var[N], the split into layers of thickness D, the Wicksell and Abercrombie corrections, and an example on zst_001. |
| `Отчёт_проверка_теории.md` | Verification of that document (Russian, 7.11.2026). The core formulas are correct, and so is the finding that the old code overestimates the count. Errors were found in how the formulas are applied: P = 1 is only an upper bound; only the upper part of the spheroid is visible; sigma_N is natural spread, not an error; and others. The note's section 4 was corrected by it. |
| `Анализ_методов_оценки_площади.md` | Ways to estimate the two areas of "section area / cell area" (Russian, 8.11.2026). Each is checked on all 30 stacks against the manual annotation and on synthetic images. |
| `verification/A_math.md` | Line-by-line check of the derivations. |
| `verification/B_stereology.md`, `verification/B_tables.md` | Monte Carlo check of the 2D-to-3D corrections and estimators on simulated sections. |
| `verification/C_literature.md` | Literature check of the assumptions. |
| `verification/D_data.md`, `verification/D_volume_log.txt` | Input numbers of the theory checked on the real stacks: spheroid volume, cell area, CV_D. |

The `verification/` reports and the two Russian documents were written in the authors' working folder. They cite scripts and paths from it (`task1_cell_count/...`, `scratchpad/...`) that are not part of this repository; read those references as provenance, not as files to look for.
