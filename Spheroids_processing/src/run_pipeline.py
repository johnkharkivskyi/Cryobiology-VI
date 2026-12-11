import argparse
import math
import os
import re
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.project_paths import (
    DEADZONE_WEIGHTS_PATH,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    RESULTS_DIR,
    UNET_WEIGHTS_PATH,
)

# Dead-zone models: "unet" (default, dead_zones_unet) or "instanseg" (the earlier InstanSeg model of link_zones_lsm.py).
DEADZONE_MODELS = {"unet": UNET_WEIGHTS_PATH, "instanseg": DEADZONE_WEIGHTS_PATH}


PROJECT_DIR = PROJECT_ROOT
SRC_DIR = Path(__file__).resolve().parent
STACK_FILE_PATTERN = re.compile(r"zst_(\d{3})\.lsm$", re.IGNORECASE)


def get_raw_dirs(raw_dir=None):
    """Return raw-data folders in priority order."""
    if raw_dir is not None:
        path = Path(raw_dir)
        if not path.is_absolute():
            path = PROJECT_DIR / path
        return [path.resolve()]

    return [
        RAW_DATA_DIR.resolve(),
        (PROJECT_DIR / "data" / "Spheroids" / "raw_data").resolve(),
    ]


def discover_stacks(raw_dirs, start_stack, end_stack):
    """Find stack files, preferring the first raw-data folder on duplicates."""
    stacks = {}
    for raw_dir in raw_dirs:
        if not raw_dir.is_dir():
            continue
        for path in sorted(raw_dir.glob("*.lsm")):
            match = STACK_FILE_PATTERN.fullmatch(path.name)
            if match:
                stack_num = int(match.group(1))
                if start_stack <= stack_num <= end_stack:
                    stacks.setdefault(stack_num, path.resolve())
    return stacks


def run_step(label, command, log_path):
    """Run one pipeline command and retain its output in the stack log."""
    child_env = os.environ.copy()
    child_env["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(
        command,
        cwd=PROJECT_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=child_env,
        check=False,
    )
    output = result.stdout or ""
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(f"\n=== {label} ===\n")
        log_file.write(f"$ {' '.join(command)}\n")
        log_file.write(output)
        if output and not output.endswith("\n"):
            log_file.write("\n")

    if result.returncode == 0:
        print(f"[OK] {label}")
        if output.strip():
            excerpt = "\n".join(output.strip().splitlines()[-3:])
            console_encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
            print(excerpt.encode(console_encoding, errors="backslashreplace").decode(console_encoding))
        return True, output

    print(f"[ПОМИЛКА] Етап «{label}» завершився з кодом {result.returncode}.")
    if output.strip():
        excerpt = "\n".join(output.strip().splitlines()[-20:])
        console_encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(excerpt.encode(console_encoding, errors="backslashreplace").decode(console_encoding))
    print(f"Повний журнал: {log_path}")
    return False, output


def run_pipeline(
    start_stack=1,
    end_stack=30,
    raw_dir=None,
    output_dir=RESULTS_DIR,
    stop_on_error=False,
    with_3d=False,
    dry_run=False,
    cell_device=None,
    cell_cv_3d=None,
    packing_fraction=1.0,
    deadzone_weights=None,
    deadzone_model="unet",
    deadzone_device=None,
):
    if not 1 <= start_stack <= end_stack <= 30:
        raise ValueError("Номери стеків мають бути в діапазоні 1..30, а --start не може перевищувати --end.")
    if cell_cv_3d is not None and (
        not math.isfinite(cell_cv_3d) or cell_cv_3d < 0
    ):
        raise ValueError("--cell-cv-3d має бути скінченним невід'ємним числом.")
    if not math.isfinite(packing_fraction) or not 0 < packing_fraction <= 1:
        raise ValueError("--packing має бути в інтервалі (0, 1].")
    if deadzone_model not in DEADZONE_MODELS:
        raise ValueError(f"--deadzone-model має бути одним із: {', '.join(DEADZONE_MODELS)}.")
    deadzone_weights_path = Path(deadzone_weights or DEADZONE_MODELS[deadzone_model])
    if not deadzone_weights_path.is_absolute():
        deadzone_weights_path = PROJECT_DIR / deadzone_weights_path

    raw_dirs = get_raw_dirs(raw_dir)
    stacks = discover_stacks(raw_dirs, start_stack, end_stack)
    missing = [number for number in range(start_stack, end_stack + 1) if number not in stacks]

    print(f"=== Обробка стеків {start_stack}..{end_stack} ===")
    for raw_path in raw_dirs:
        print(f"Джерело: {raw_path}")
    print(f"Знайдено стеків: {len(stacks)} із {end_stack - start_stack + 1}")
    for number, path in sorted(stacks.items()):
        print(f"  {number:03d}: {path}")

    if missing:
        print("[ПОМИЛКА] Не знайдено вихідні файли для стеків: " + ", ".join(f"{n:03d}" for n in missing))
        if stop_on_error:
            return 1

    if dry_run:
        print("Перевірку завершено без запуску обробки (--dry-run).")
        return 1 if missing else 0
    if not deadzone_weights_path.is_file():
        raise FileNotFoundError(
            f"Не знайдено ваги моделі мертвих зон: {deadzone_weights_path}"
        )

    output_path = Path(output_dir)
    if not output_path.is_absolute():
        output_path = PROJECT_DIR / output_path
    output_path.mkdir(parents=True, exist_ok=True)

    processed_dir = PROCESSED_DATA_DIR
    masks_dir = processed_dir / "masks"
    green_dir = processed_dir / "green"
    red_dir = processed_dir / "red"
    python = sys.executable

    required_scripts = [
        "preprocessing/file_prep.py",
        "preprocessing/get_masks.py",
        "cell_count/get_cell_size.py",
        "dead_zones/link_zones_lsm.py",
        *(["dead_zones/unet_dead_zones.py"] if deadzone_model == "unet" else []),
        "cell_count/count_cells.py",
        "cell_count/count_red.py",
        "cell_count/summarize_cells.py",
        "cell_count/mc_cells.py",
    ]
    if with_3d:
        required_scripts.append("3d_reconstruction/3D_reconstruct.py")
    missing_scripts = [name for name in required_scripts if not (SRC_DIR / name).is_file()]
    if missing_scripts:
        print("[ПОМИЛКА] Не знайдено скрипти: " + ", ".join(missing_scripts))
        return 1

    failed_stacks = set(missing)
    source_dirs = {}
    stack_sources = {}
    for number, path in stacks.items():
        source_dirs.setdefault(path.parent, []).append(number)
        stack_sources[number] = path.parent

    # file_prep.py processes every .lsm in a folder, so run it once per source folder.
    for source_path, numbers in source_dirs.items():
        command = [
            python,
            "-m",
            "src.preprocessing.file_prep",
            "--raw_dir",
            str(source_path),
            "--processed_dir",
            str(processed_dir),
        ]
        prep_log = output_path / f"preparation_{source_path.parent.name}_{source_path.name}.log"
        prep_ok, _ = run_step(f"Підготовка вихідних файлів із {source_path}", command, prep_log)
        if not prep_ok:
            failed_stacks.update(numbers)
            if stop_on_error:
                return 1

    for stack_num in sorted(stacks):
        stack_id = f"{stack_num:03d}"
        if stack_num in failed_stacks:
            print(f"[ПРОПУСК] Стек {stack_id}: немає вихідних даних або підготовку не виконано.")
            continue

        print(f"\n=== Стек {stack_id} ===")
        log_path = output_path / f"{stack_id}_pipeline.log"
        slice_count = len(list(green_dir.glob(f"zst_{stack_id}_*.tif")))
        if slice_count == 0:
            print(f"[ПОМИЛКА] Для стека {stack_id} не створено TIFF-зрізи в {green_dir}.")
            failed_stacks.add(stack_num)
            if stop_on_error:
                return 1
            continue
        cell_size_command = [
            python, "-m", "src.cell_count.get_cell_size",
            "--id", stack_id,
            "--dir", str(green_dir),
            "--meta_dir", str(processed_dir),
            "--out_dir", str(output_path),
        ]
        if cell_device is not None:
            cell_size_command.extend(["--device", cell_device])
        if deadzone_model == "unet":
            deadzone_step = (
                "Пошук мертвих зон (U-Net) і з'єднання між зрізами",
                [
                    python, "-m", "src.dead_zones.unet_dead_zones",
                    "--id", stack_id,
                    "--green_dir", str(green_dir),
                    "--combined_dir", str(processed_dir / "combined"),
                    "--meta_dir", str(processed_dir),
                    "--masks_dir", str(masks_dir),
                    "--model", str(deadzone_weights_path),
                    "--out", str(output_path / "deadzones"),
                    *(["--device", deadzone_device] if deadzone_device is not None else []),
                ],
            )
        else:
            deadzone_step = (
                "Сегментація та з'єднання мертвих зон (InstanSeg)",
                [
                    python, "-m", "src.dead_zones.link_zones_lsm",
                    "--lsm", str(stack_sources[stack_num]),
                    "--files", f"zst_{stack_id}",
                    "--weights", str(deadzone_weights_path),
                    "--out", str(output_path / "deadzones"),
                ],
            )
        commands = [
            (
                "Створення масок",
                [
                    python, "-m", "src.preprocessing.get_masks",
                    "--img_dir", str(green_dir),
                    "--output_dir", str(masks_dir),
                    "--id", stack_id,
                ],
            ),
            (
                "Сегментація та обчислення розміру клітини",
                cell_size_command,
            ),
            deadzone_step,
            (
                "Підрахунок клітин",
                [
                    python, "-m", "src.cell_count.count_cells",
                    "--id", stack_id,
                    "--dir", str(masks_dir),
                    "--meta_dir", str(processed_dir),
                    "--output", str(output_path),
                    *(
                        ["--cell-cv-3d", str(cell_cv_3d)]
                        if cell_cv_3d is not None
                        else []
                    ),
                    "--packing", str(packing_fraction),
                    "--deadzone-masks",
                    str(output_path / "deadzones" / f"zst_{stack_id}" / "masks"),
                ],
            ),
            (
                "Підрахунок ядер із червоним маркером",
                [
                    python, "-m", "src.cell_count.count_red",
                    "--id", stack_id,
                    "--red_dir", str(red_dir),
                    "--masks_dir", str(masks_dir),
                    "--out_dir", str(output_path),
                ],
            ),
            (
                "Зведення за профілями",
                [
                    python, "-m", "src.cell_count.summarize_cells",
                    "--id", stack_id,
                    "--areas", str(output_path / f"cell_areas_zst_{stack_id}.csv"),
                    "--output", str(output_path),
                ],
            ),
            (
                "Оцінювання методом Монте-Карло",
                [
                    python, "-m", "src.cell_count.mc_cells",
                    "--analysis", str(output_path / f"{stack_id}_analysis.csv"),
                    "--areas", str(output_path / f"cell_areas_zst_{stack_id}.csv"),
                    *(
                        ["--cell-cv-3d", str(cell_cv_3d)]
                        if cell_cv_3d is not None
                        else []
                    ),
                    "--packing", str(packing_fraction),
                ],
            ),
        ]
        if with_3d:
            commands.append(
                (
                    "3D-реконструкція (інтерактивне вікно)",
                    [
                        python,
                        str(SRC_DIR / "3d_reconstruction" / "3D_reconstruct.py"),
                        "--dir", str(processed_dir),
                        "--masks_dir", str(masks_dir),
                        "--nuclei_masks_dir", str(output_path / "nuclei_masks_2d"),
                        "--id", stack_id,
                    ],
                )
            )

        stack_ok = True
        mc_output = ""
        for label, command in commands:
            step_ok, output = run_step(label, command, log_path)
            if label == "Оцінювання методом Монте-Карло":
                mc_output = output
            if not step_ok:
                stack_ok = False
                break
        if not stack_ok:
            failed_stacks.add(stack_num)
            if stop_on_error:
                return 1
            continue

        mc_report = output_path / f"{stack_id}_mc_summary.txt"
        mc_report.write_text(mc_output, encoding="utf-8")

    successful = len(stacks) - len(failed_stacks.intersection(stacks))
    print(f"\n=== Завершено: успішно {successful}, із помилками/пропусками {len(failed_stacks)} ===")
    print(f"Результати: {output_path}")
    return 1 if failed_stacks else 0


def main():
    parser = argparse.ArgumentParser(
        description="Обробка стеків мікроскопії 001..030 зі збереженням результатів у data/results."
    )
    parser.add_argument("--start", type=int, default=2, help="Перший номер стека (за замовчуванням 1)")
    parser.add_argument("--end", type=int, default=2, help="Останній номер стека (за замовчуванням 30)")
    parser.add_argument(
        "--raw-dir",
        type=str,
        default=None,
        help="Папка з .lsm; за замовчуванням використовуються data/raw_data і data/Spheroids/raw_data",
    )
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help="Папка з результатами")
    parser.add_argument("--stop-on-error", action="store_true", help="Зупинитися після першої помилки")
    parser.add_argument(
        "--with-3d",
        action="store_true",
        help="Додатково відкрити інтерактивну 3D-реконструкцію для кожного стека",
    )
    parser.add_argument(
        "--cell-device",
        default=None,
        help="Пристрій для InstanSeg (наприклад cpu або cuda:0); за замовчуванням вибирається автоматично",
    )
    parser.add_argument(
        "--cell-cv-3d",
        type=float,
        default=None,
        help=(
            "Необов'язкове перевизначення автоматично оціненого CV діаметрів 3D-клітин."
        ),
    )
    parser.add_argument(
        "--packing",
        type=float,
        default=1.0,
        help="Коефіцієнт заповнення P з теорії (0 < P <= 1; типове значення 1.0).",
    )
    parser.add_argument(
        "--deadzone-model",
        choices=sorted(DEADZONE_MODELS),
        default="unet",
        help="Модель мертвих зон: unet (типово, models/dead_zones_unet.pt) або instanseg (link_zones_lsm.py).",
    )
    parser.add_argument(
        "--deadzone-weights",
        type=Path,
        default=None,
        help="Шлях до ваг моделі мертвих зон; за замовчуванням типові ваги обраної моделі.",
    )
    parser.add_argument(
        "--deadzone-device",
        default=None,
        help="Пристрій для U-Net мертвих зон (cpu або cuda); за замовчуванням cuda, якщо доступна.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Показати знайдені стеки без запуску обробки")
    args = parser.parse_args()

    try:
        return run_pipeline(
            start_stack=args.start,
            end_stack=args.end,
            raw_dir=args.raw_dir,
            output_dir=args.results_dir,
            stop_on_error=args.stop_on_error,
            with_3d=args.with_3d,
            dry_run=args.dry_run,
            cell_device=args.cell_device,
            cell_cv_3d=args.cell_cv_3d,
            packing_fraction=args.packing,
            deadzone_weights=args.deadzone_weights,
            deadzone_model=args.deadzone_model,
            deadzone_device=args.deadzone_device,
        )
    except (OSError, ValueError) as error:
        print(f"[ПОМИЛКА] {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
