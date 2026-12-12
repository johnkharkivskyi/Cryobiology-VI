import argparse
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime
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

# A Python warning as printed to stderr: "<file>:<line>: <Category>Warning: <message>", then the source line.
WARNING_PATTERN = re.compile(r"^(?P<file>.+?):\d+: (?P<category>\w*Warning): (?P<message>.*)$")

# Ukrainian text of the library warnings seen in this pipeline; any other warning is quoted as the library wrote it.
KNOWN_WARNINGS_UK = (
    (re.compile(r"`torch\.jit\.\w+` is deprecated"), "функція torch.jit застаріла"),
    (re.compile(r"CUDA is not available"), "CUDA недоступна, autocast вимкнено: обчислення на CPU"),
    (re.compile(r"Sparse CSR tensor support is in beta"), "підтримка розріджених CSR-тензорів у бета-версії"),
    (re.compile(r"urllib3 .* doesn't match a supported version"),
     "версії urllib3 / chardet / charset_normalizer не збігаються з підтримуваними requests"),
)

# The lines Python writes around a traceback, in Ukrainian; the exception type stays as the name of a class.
TRACEBACK_LINES_UK = (
    (re.compile(r"^Traceback \(most recent call last\):$"), "Трасування помилки (останній виклик — унизу):"),
    (re.compile(r'^(\s*)File "(.+)", line (\d+), in (.+)$'), r'\1Файл "\2", рядок \3, у \4'),
    (re.compile(r"^During handling of the above exception, another exception occurred:$"),
     "Під час обробки цієї помилки сталася інша:"),
    (re.compile(r"^The above exception was the direct cause of the following exception:$"),
     "Ця помилка безпосередньо спричинила таку:"),
)

# Lines of the stage outputs shown in the console after "[ГОТОВО]"; the log keeps the whole output.
KEY_LINE_PATTERNS = tuple(re.compile(pattern) for pattern in (
    r"^zst_\d{3}\.lsm: зрізів",                         # file_prep
    r"^Глобальний поріг",                               # get_masks
    r"^Виявлено профілів клітин",                        # get_cell_size
    r"^Розрахункова площа клітини",                      # get_cell_size
    r"^Мертвих зон: ",                                   # unet_dead_zones
    r"^Об'єм мертвих зон: ",                             # unet_dead_zones
    r"^\[zst_\d{3}\] Тривимірних зон: ",                 # link_zones_lsm (InstanSeg)
    r"^Об'єм видимої частини сфероїда: ",                # count_cells
    r"^Вирахуваний об'єм мертвих зон",                   # count_cells
    r"^Очікувана кількість клітин у видимій частині E\[N\]",  # count_cells
    r"^Еліпсоїд: ",                                      # count_cells
    r"^Об'єм усього сфероїда( за еліпсоїдом|:| не оцінено)",  # count_cells
    r"^Очікувана кількість клітин у всьому сфероїді E\[N\]",  # count_cells
    r"^Ядер із червоним маркером: ",                     # count_red
    r"^Середній діаметр еквівалентного кола",            # summarize_cells
    r"^Монте-Карло N ",                                  # mc_cells
    r"^УВАГА",                                           # a stage's own warning, e.g. a low-dye stack
    r"^попередження .*CUDA недоступна",                  # the stage runs on the CPU
))


def short_paths(text):
    """Write paths inside the project folder relative to it."""
    for root in (str(PROJECT_DIR), PROJECT_DIR.as_posix()):
        text = text.replace(root + "\\", "").replace(root + "/", "").replace(root, ".")
    return text


def warning_source(file_name):
    """Package that raised a warning (the folder after site-packages), else the file."""
    parts = re.split(r"[\\/]", file_name)
    if "site-packages" in parts[:-1]:
        return parts[parts.index("site-packages") + 1]
    return file_name


def warning_text(message):
    """A library warning in Ukrainian if it is a known one, else quoted as the library wrote it."""
    for pattern, text in KNOWN_WARNINGS_UK:
        if pattern.search(message):
            return text
    return f"«{message}»"


def traceback_line(line):
    for pattern, text in TRACEBACK_LINES_UK:
        if pattern.match(line):
            return pattern.sub(text, line)
    return line


def clean_output(text):
    """Stage output for the log: project paths relative, every Python warning on one line in Ukrainian with the
    number of repeats, traceback lines in Ukrainian, no leading, trailing or repeated blank lines."""
    lines = short_paths(text).splitlines()
    items, repeats = [], {}
    i = 0
    while i < len(lines):
        match = WARNING_PATTERN.match(lines[i])
        if match:
            if i + 1 < len(lines) and lines[i + 1].startswith((" ", "\t")):
                i += 1  # the source line Python prints under a warning
            key = (f"попередження ({warning_source(match['file'])}, {match['category']}): "
                   f"{warning_text(match['message'].strip())}")
            if key not in repeats:
                items.append(key)
                repeats[key] = 0
            repeats[key] += 1
        elif lines[i].strip() or (items and items[-1] != ""):
            items.append(traceback_line(lines[i].rstrip()))
        i += 1
    while items and items[-1] == "":
        items.pop()
    return "\n".join(f"{item} (×{repeats[item]})" if repeats.get(item, 0) > 1 else item for item in items)


def key_lines(output):
    """The lines of a cleaned stage output that the console shows."""
    return [line for line in output.splitlines() if any(p.match(line) for p in KEY_LINE_PATTERNS)]


def command_text(command):
    """A command for the log: 'python' for this interpreter, project paths relative."""
    parts = []
    for arg in command:
        arg = "python" if arg == sys.executable else short_paths(str(arg))
        parts.append(f'"{arg}"' if " " in arg else arg)
    return " ".join(parts)


def format_seconds(seconds):
    if seconds < 60:
        return f"{seconds:.1f} с"
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} хв {rest:02d} с"


def code_version():
    """Branch and commit of the code ('+ незакомічені зміни' if tracked files differ), or '' without git."""
    def git(*args):
        return subprocess.run(
            ["git", "-C", str(PROJECT_DIR), *args],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()

    try:
        branch = git("rev-parse", "--abbrev-ref", "HEAD")
        commit = git("rev-parse", "--short", "HEAD")
        changed = git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.SubprocessError):
        return ""
    return f"{branch} @ {commit}" + (" + незакомічені зміни" if changed else "")


def start_log(log_path, title, details):
    """Start a log anew: one run per file, so the log always describes the current results."""
    version = code_version()
    header = [f"{title} | {datetime.now():%Y-%m-%d %H:%M:%S}" + (f" | код: {version}" if version else "")]
    header += [*details, f"Інтерпретатор: {sys.executable}"]
    log_path.write_text("\n".join(header) + "\n", encoding="utf-8")


def stack_summary(outputs):
    """One line with the main results of a stack, from the outputs of its stages."""
    text = "\n".join(outputs)
    parts = []
    for label, point, monte_carlo in (
        ("видима частина", r"Точкова оцінка \(ціле число\)", "видима частина"),
        ("весь сфероїд (еліпсоїд)", r"Точкова оцінка для всього сфероїда \(ціле число\)", "весь сфероїд"),
    ):
        cells = re.search(rf"^{point}: (\d+)", text, re.M)
        mc = re.search(
            rf"^Монте-Карло N \({monte_carlo}\): середнє=([\d.]+).*95%=\[([\d.]+); ([\d.]+)\]", text, re.M
        )
        if cells and mc:
            parts.append(f"клітин, {label}: ≈ {cells[1]}, Монте-Карло {float(mc[1]):.0f} "
                         f"(95%: {float(mc[2]):.0f}–{float(mc[3]):.0f})")
        elif cells:
            parts.append(f"клітин, {label}: ≈ {cells[1]}")
    zones = re.search(r"^Мертвих зон: (\d+) на (\d+) із \d+ зрізів; тривимірних зон: (\d+)", text, re.M)
    zones_instanseg = re.search(r"^\[zst_\d{3}\] Тривимірних зон: (\d+) \| Об'єм мертвих зон: ([\d.]+) мкм³", text, re.M)
    if zones:
        parts.append(f"мертві зони: {zones[1]} на {zones[2]} зрізах, {zones[3]} тривимірних")
    elif zones_instanseg:
        parts.append(f"мертві зони (InstanSeg): {zones_instanseg[1]} тривимірних, {zones_instanseg[2]} мкм³")
    red = re.search(r"^Ядер із червоним маркером: (\d+)", text, re.M)
    if red:
        parts.append(f"червоних ядер {red[1]}")
    return "; ".join(parts)


def console(text):
    """Print text that may hold characters the console encoding lacks."""
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    print(text.encode(encoding, errors="backslashreplace").decode(encoding))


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
    """Run one pipeline command: its cleaned output goes to the log, its key lines to the console."""
    child_env = os.environ.copy()
    child_env["PYTHONIOENCODING"] = "utf-8"
    started = time.perf_counter()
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
    elapsed = format_seconds(time.perf_counter() - started)
    output = clean_output(result.stdout or "")
    status = "готово" if result.returncode == 0 else f"ПОМИЛКА, код {result.returncode}"
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(f"\n=== {label}: {status}, {elapsed} ===\n")
        log_file.write(f"$ {command_text(command)}\n")
        if output:
            log_file.write(output + "\n")

    if result.returncode == 0:
        print(f"[ГОТОВО] {label} ({elapsed})")
        for line in key_lines(output):
            console(f"     {line}")
        return True, output

    print(f"[ПОМИЛКА] Етап «{label}» завершився з кодом {result.returncode} ({elapsed}).")
    if output:
        console("\n".join(output.splitlines()[-20:]))
    print(f"Повний журнал: {short_paths(str(log_path))}")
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

    run_started = time.perf_counter()
    print(f"=== Стеки {start_stack:03d}..{end_stack:03d}: знайдено {len(stacks)} із {end_stack - start_stack + 1} "
          f"({', '.join(short_paths(str(path)) for path in raw_dirs)}) ===")
    print(f"Мертві зони: {'U-Net' if deadzone_model == 'unet' else 'InstanSeg'} "
          f"({short_paths(str(deadzone_weights_path))})")
    if dry_run:
        for number, path in sorted(stacks.items()):
            print(f"  {number:03d}: {short_paths(str(path))}")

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

    # Dead-zone results: one folder per model (deadzones/unet/, deadzones/instanseg/), zst_<id>/ per stack.
    deadzone_dir = output_path / "deadzones" / deadzone_model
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
        start_log(prep_log, "Підготовка вихідних файлів", [
            f"Джерело: {short_paths(str(source_path))} (усі .lsm у папці; у цьому запуску потрібні стеки "
            f"{', '.join(f'{n:03d}' for n in sorted(numbers))})",
        ])
        prep_ok, _ = run_step(f"Підготовка вихідних файлів із {short_paths(str(source_path))}", command, prep_log)
        if not prep_ok:
            failed_stacks.update(numbers)
            if stop_on_error:
                return 1

    summaries = {}
    for stack_num in sorted(stacks):
        stack_id = f"{stack_num:03d}"
        if stack_num in failed_stacks:
            print(f"[ПРОПУСК] Стек {stack_id}: немає вихідних даних або підготовку не виконано.")
            continue

        print(f"\n=== Стек {stack_id} ===")
        stack_started = time.perf_counter()
        log_path = output_path / f"{stack_id}_pipeline.log"
        slice_count = len(list(green_dir.glob(f"zst_{stack_id}_*.tif")))
        start_log(log_path, f"Стек {stack_id}", [
            f"Джерело: {short_paths(str(stacks[stack_num]))}, зрізів: {slice_count}",
            f"Мертві зони: {'U-Net' if deadzone_model == 'unet' else 'InstanSeg'}, "
            f"{short_paths(str(deadzone_weights_path))}"
            + (f", пристрій {deadzone_device}" if deadzone_device else "")
            + f"; клітини: пристрій {cell_device or 'auto'}; P = {packing_fraction}; "
            f"CV 3D: {cell_cv_3d if cell_cv_3d is not None else 'оцінюється за профілями'}",
        ])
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
                    "--out", str(deadzone_dir),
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
                    "--out", str(deadzone_dir),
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
                    str(deadzone_dir / f"zst_{stack_id}" / "masks"),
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
                    "--volumes", str(output_path / f"{stack_id}_volume.csv"),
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
        outputs = []
        for label, command in commands:
            step_ok, output = run_step(label, command, log_path)
            outputs.append(output)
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
        mc_report.write_text(mc_output + "\n", encoding="utf-8")
        summaries[stack_id] = stack_summary(outputs)
        done = f"Стек {stack_id} готовий за {format_seconds(time.perf_counter() - stack_started)}"
        console(f"{done}: {summaries[stack_id]}")
        with log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(f"\n=== {done} ===\n{summaries[stack_id]}\n")

    successful = len(stacks) - len(failed_stacks.intersection(stacks))
    print(f"\n=== Завершено за {format_seconds(time.perf_counter() - run_started)}: успішно {successful}, "
          f"із помилками/пропусками {len(failed_stacks)} ===")
    for stack_id, summary in summaries.items():
        console(f"  {stack_id}: {summary}")
    if failed_stacks:
        print("  Не оброблено: " + ", ".join(f"{n:03d}" for n in sorted(failed_stacks)))
    print(f"Результати: {short_paths(str(output_path))}; журнали: <стек>_pipeline.log")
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
