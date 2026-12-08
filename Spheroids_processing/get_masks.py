import cv2
import numpy as np
from pathlib import Path
import os
from skimage.filters import threshold_otsu
import argparse


def global_nonzero_median(image_paths: list[Path]) -> float:
    """Calculate the exact nonzero-pixel median with a fixed-size histogram."""
    histogram = np.zeros(256, dtype=np.uint64)
    for path in image_paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"Could not read image: {path}")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        histogram += np.bincount(gray.ravel(), minlength=256).astype(np.uint64)

    signal_count = int(histogram[1:].sum())
    if signal_count == 0:
        raise ValueError("No nonzero pixels found in the stack!")

    cumulative = np.cumsum(histogram[1:])
    lower = int(np.searchsorted(cumulative, (signal_count - 1) // 2 + 1)) + 1
    upper = int(np.searchsorted(cumulative, signal_count // 2 + 1)) + 1
    return (lower + upper) / 2


def main():
    parser = argparse.ArgumentParser(description="Get binary masks of green areas.")
    parser.add_argument('--img_dir', type=str, help="The source directory containing the green channel images.")
    parser.add_argument('--output_dir', type=str, help="The destination directory for masks.")
    parser.add_argument('--id', type=str, help="Number of the z-stack (e.g., 001, 008).")
    args = parser.parse_args()

    img_dir = Path(args.img_dir)
    img_files = sorted(img_dir.glob(f"zst_{args.id}_*.tif"))
    print(len(img_files), "images found in", img_dir)
    if not img_files:
        raise FileNotFoundError(f"No TIFF slices found for stack {args.id} in {img_dir}.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    GLOBAL_T = global_nonzero_median(img_files)
    print(len(img_files), "images found for threshold calculation.")
    print("Global median threshold (nonzero only):", GLOBAL_T)

    # process each slice
    for file_path in img_files:
        img_name = os.path.basename(file_path)
        img = cv2.imread(str(file_path), cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f"Could not read image: {file_path}")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # intensity thresholding
        p = 50  # percentile filter
        t_intensity = np.percentile(gray, p)

        intensity_mask = (gray >= t_intensity).astype(np.uint8) * 255
        gray_filtered = cv2.bitwise_and(gray, gray, mask=intensity_mask)

        # morphological preprocessing
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (6, 6))
        eroded = cv2.erode(gray_filtered, kernel, iterations=2)
        pre_processed = cv2.dilate(eroded, kernel, iterations=2)

        # thresholding (otsu + global median)
        otsu_t = threshold_otsu(pre_processed)
        alpha = 0.75
        hybrid_t = alpha * otsu_t + (1 - alpha) * GLOBAL_T
        binary = (pre_processed > hybrid_t).astype(np.uint8) * 255

        # morphological cleanup
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

        # save mask
        cv2.imwrite(str(output_dir / img_name), binary)

    print("Done!")

if __name__ == "__main__":
    main()