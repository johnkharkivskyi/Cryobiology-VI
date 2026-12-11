"""Count red-labelled nuclei per Z-slice inside the matching spheroid mask."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.project_paths import PROCESSED_DATA_DIR, RESULTS_DIR


class NucleiCounter:
    """Threshold and label red-channel nuclei with connected components."""

    def __init__(self, threshold: int = 100, min_samples: int = 10, max_samples: int = 1000):
        self.threshold = threshold
        self.min_samples = min_samples
        self.max_samples = max_samples

    def preprocess(self, channel: np.ndarray, kernel_size: int = 7) -> np.ndarray:
        """Threshold signal and close small gaps before connected-component labeling."""
        signal = channel[channel > 40]
        final_threshold = float(np.median(signal)) if signal.size else self.threshold
        if final_threshold >= float(channel.max()):
            final_threshold = max(0.0, final_threshold - 1.0)
        _, binary = cv2.threshold(channel, final_threshold, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        return cv2.morphologyEx(closed, cv2.MORPH_CLOSE, kernel)

    def count_nuclei(
        self, image: np.ndarray, aoi_mask: np.ndarray
    ) -> tuple[int, np.ndarray]:
        if image.ndim != 2 or aoi_mask.ndim != 2 or image.shape != aoi_mask.shape:
            raise ValueError("Червоне зображення й відповідна маска AOI мають бути вирівняними 2D-масивами.")

        binary = self.preprocess(image)
        binary = cv2.bitwise_and(binary, binary, mask=aoi_mask)
        component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
        component_areas = stats[1:component_count, cv2.CC_STAT_AREA]
        accepted = np.flatnonzero(
            (component_areas >= self.min_samples)
            & (component_areas <= self.max_samples)
        ) + 1
        nuclei_mask = np.isin(labels, accepted).astype(np.uint8) * 255
        return int(len(accepted)), nuclei_mask


def load_aoi_mask(mask_path: Path, image_shape: tuple[int, int]) -> np.ndarray:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Маску сфероїда не знайдено або не вдалося прочитати: {mask_path}")
    if mask.shape != image_shape:
        raise ValueError(
            f"Розміри маски й зображення не збігаються для {mask_path.name}: "
            f"{mask.shape} != {image_shape}"
        )
    return cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)[1]


def process_slice(
    red_image_path: Path,
    masks_dir: Path,
    counter: NucleiCounter,
    output_dir: Path,
    nuclei_masks_dir: Path,
) -> tuple[int, np.ndarray]:
    red_image = cv2.imread(str(red_image_path), cv2.IMREAD_GRAYSCALE)
    if red_image is None:
        raise OSError(f"Не вдалося прочитати зображення червоного каналу: {red_image_path}")

    mask_path = masks_dir / f"{red_image_path.stem}.tif"
    aoi_mask = load_aoi_mask(mask_path, red_image.shape)
    count, nuclei_mask = counter.count_nuclei(red_image, aoi_mask)

    overlay = cv2.cvtColor(red_image, cv2.COLOR_GRAY2BGR)
    contours, _ = cv2.findContours(
        aoi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(overlay, contours, -1, (255, 0, 0), 2)
    red_overlay = np.zeros_like(overlay)
    red_overlay[nuclei_mask > 0] = (0, 0, 255)
    overlay = cv2.addWeighted(overlay, 1.0, red_overlay, 0.5, 0)
    cv2.putText(
        overlay,
        f"Connected components: {count}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    nuclei_masks_dir.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_dir / f"red_nuclei_{red_image_path.name}"), overlay):
        raise OSError(f"Не вдалося записати накладання червоного каналу для {red_image_path.name}")
    if not cv2.imwrite(
        str(nuclei_masks_dir / f"{red_image_path.stem}_nuclei_mask.tif"),
        nuclei_mask,
    ):
        raise OSError(f"Не вдалося записати маску ядер для {red_image_path.name}")
    return count, overlay


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Count red-labelled nuclei using each slice's matching spheroid mask."
    )
    parser.add_argument("--id", type=str, required=True, help="Z-stack ID (e.g. 001).")
    parser.add_argument("--red_dir", type=Path, default=PROCESSED_DATA_DIR / "red")
    parser.add_argument("--masks_dir", type=Path, default=PROCESSED_DATA_DIR / "masks")
    parser.add_argument("--out_dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    image_paths = sorted(args.red_dir.glob(f"zst_{args.id}_*.tif"))
    if not image_paths:
        raise FileNotFoundError(
            f"Не знайдено зрізів червоного каналу стека {args.id} у {args.red_dir}."
        )

    overlay_dir = args.out_dir / "red_nuclei_overlay"
    nuclei_masks_dir = args.out_dir / "nuclei_masks_2d"
    counter = NucleiCounter(threshold=100, min_samples=10, max_samples=1000)
    results = []
    for image_path in image_paths:
        count, _ = process_slice(
            image_path, args.masks_dir, counter, overlay_dir, nuclei_masks_dir
        )
        results.append((image_path.name, count))

    summary = pd.DataFrame(results, columns=("Filename", "Detected_Red_Cells"))
    summary_path = overlay_dir / f"nuclei_count_summary_{args.id}.csv"
    summary.to_csv(summary_path, index=False)
    counts = [count for _, count in results]
    print(f"Ядер із червоним маркером: {sum(counts)} на {sum(c > 0 for c in counts)} із {len(counts)} зрізів")
    print(f"За зрізами {image_paths[0].stem[-3:]}..{image_paths[-1].stem[-3:]}: {' '.join(map(str, counts))}")
    print(f"Результати: {summary_path}; накладання — {overlay_dir}; 2D-маски ядер — {nuclei_masks_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
