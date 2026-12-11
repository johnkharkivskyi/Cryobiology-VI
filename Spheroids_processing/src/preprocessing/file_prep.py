import tifffile
import numpy as np
from pathlib import Path
import argparse


def main():
    parser = argparse.ArgumentParser(description="Process .lsm microscopy files: extract Z-slices, separate color channels (Green/Red), create a combined channel (Max Projection), and record voxel size metadata.")
    parser.add_argument('--raw_dir', type=str, help="The source directory containing the raw .lsm files.")
    parser.add_argument('--processed_dir', type=str, help="The destination directory for processed TIF files and metadata.")
    args = parser.parse_args()

    raw_data_dir = Path(args.raw_dir) 
    processed_data_dir = Path(args.processed_dir)
    green_dir = processed_data_dir / "green"
    red_dir = processed_data_dir / "red"
    combined_dir = processed_data_dir / "combined"
    for d in (green_dir, red_dir, combined_dir, processed_data_dir):
        d.mkdir(parents=True, exist_ok=True)

    lsm_files = list(raw_data_dir.glob('*.lsm'))
    print(f"Знайдено файлів .lsm для обробки: {len(lsm_files)}")

    for lsm_file_path in lsm_files:
        with tifffile.TiffFile(str(lsm_file_path)) as tif:
            series = tif.series[0]
            axes = series.axes
            arr = series.asarray()

            # Get metadata and write voxel sizes to a file
            lsm_meta = tif.lsm_metadata or {}
            voxel_size_x = lsm_meta.get('VoxelSizeX', 0)
            voxel_size_y = lsm_meta.get('VoxelSizeY', 0)
            voxel_size_z = lsm_meta.get('VoxelSizeZ', 0)

            # Define the output text file path for this specific lsm file
            voxel_info_file = processed_data_dir / f"voxel_size_{lsm_file_path.stem}.txt"
            with open(voxel_info_file, 'w') as f:
                f.write(f"# {lsm_file_path.name}\n")
                f.write("# x, y, z in micrometers\n")
                f.write(f"{voxel_size_x*1e6:.5f}\n")
                f.write(f"{voxel_size_y*1e6:.5f}\n")
                f.write(f"{voxel_size_z*1e6:.5f}\n")

            ax_map = {ax: i for i, ax in enumerate(axes)}
            has_Z = 'Z' in ax_map
            has_C = 'C' in ax_map
            Z = arr.shape[ax_map['Z']] if has_Z else 1

            def get_slice_z(z_index):
                if has_Z:
                    idx = [slice(None)] * arr.ndim
                    idx[ax_map['Z']] = z_index
                    return arr[tuple(idx)]
                else:
                    return arr

            for z in range(Z):
                sl = get_slice_z(z)

                # move channel axis to last if present
                if has_C:
                    if has_Z and ax_map['Z'] < ax_map['C']:
                        c_axis_in_sl = ax_map['C'] - 1
                    else:
                        c_axis_in_sl = ax_map['C']
                    if c_axis_in_sl != (sl.ndim - 1):
                        sl = np.moveaxis(sl, c_axis_in_sl, -1)

                H, W, C = sl.shape
                # channels order: green, grey, red -> 0,1,2
                green_idx = 0 if C > 0 else None
                grey_idx = 1 if C > 1 else None
                red_idx = 2 if C > 2 else (C - 1)

                def get_channel(idx):
                    if idx is None:
                        return np.zeros((H, W), dtype=sl.dtype)
                    return sl[:, :, idx]

                green = get_channel(green_idx)
                grey = get_channel(grey_idx) if grey_idx is not None else np.mean(sl, axis=2).astype(sl.dtype)
                red = get_channel(red_idx)

                # colorized single-channel views
                green_rgb = np.zeros((H, W, 3), dtype=green.dtype); green_rgb[:, :, 1] = green
                red_rgb   = np.zeros((H, W, 3), dtype=red.dtype);   red_rgb[:, :, 0]   = red
                grey_rgb  = np.stack([grey, grey, grey], axis=2)

                # Create a unique filename for each slice
                slice_filename = f"{lsm_file_path.stem}_{(z+1):03d}.tif"

                tifffile.imwrite(str(green_dir / slice_filename), green_rgb)
                tifffile.imwrite(str(red_dir   / slice_filename), red_rgb)

                # Combined = pixelwise max(green_rgb, red_rgb, grey_rgb)
                dtype = sl.dtype
                a = green_rgb.astype(np.float32)
                b = red_rgb.astype(np.float32)
                c = grey_rgb.astype(np.float32)
                combined_f = np.maximum.reduce([a, b, c])

                if np.issubdtype(dtype, np.integer):
                    info = np.iinfo(dtype)
                    combined = np.clip(np.rint(combined_f), info.min, info.max).astype(dtype)
                else:
                    combined = combined_f.astype(dtype)

                tifffile.imwrite(str(combined_dir / slice_filename), combined)

            print(f"{lsm_file_path.name}: зрізів: {Z}, {H}x{W} пікс., воксель "
                  f"{voxel_size_x*1e6:.3f} x {voxel_size_y*1e6:.3f} x {voxel_size_z*1e6:.3f} мкм -> "
                  f"{lsm_file_path.stem}_001..{Z:03d}.tif")

    print(f"Результати: {processed_data_dir} (green/, red/, combined/, voxel_size_<стек>.txt)")

if __name__ == '__main__':
    main()