import numpy as np
import pyvista as pv
import cv2
from pathlib import Path
from scipy.ndimage import distance_transform_edt, gaussian_filter
import argparse


def mesh_from_sdf(sdf, spacing, origin):
    """Create a physical-coordinate surface mesh from a voxel-space SDF."""
    nx, ny, nz = sdf.shape
    grid = pv.ImageData()
    grid.dimensions = (nx + 1, ny + 1, nz + 1)
    grid.spacing = spacing
    grid.origin = origin
    grid.cell_data["sdf"] = sdf.flatten(order="F")
    grid = grid.cell_data_to_point_data()
    return grid.contour([0], scalars="sdf", method="flying_edges")


def create_nuclei_mesh(nuclei_masks_dir, ID, dx, dy, dz):
    """
    Loads 2D nuclei masks, crops them to their own bounding box, 
    and creates a pyvista mesh at the correct physical location.
    """
    
    nuclei_mask_dir = Path(nuclei_masks_dir)
    nuclei_files = sorted(nuclei_mask_dir.glob(f"zst_{ID}_*_nuclei_mask.tif"))
    
    if not nuclei_files:
        print("Warning: No nuclei mask files found for 3D reconstruction.")
        return None

    print(f"Loading {len(nuclei_files)} nuclei slices...")
    nuclei_slices = []
    for f in nuclei_files:
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise OSError(f"Could not read nuclei mask image: {f}")
        # Threshold
        binary = (img > 127).astype(np.uint8)
        nuclei_slices.append(binary)

    if not nuclei_slices:
        return None
        
    # stack into 3D volume (Z, Y, X)
    nuclei_volume_zyx = np.stack(nuclei_slices, axis=0)  
    nuclei_volume_xyz = np.transpose(nuclei_volume_zyx, (2, 1, 0)) # Convert to (X, Y, Z)
    
    # find bounding box for nuclei
    non_zeros = np.argwhere(nuclei_volume_xyz > 0)
    if non_zeros.size == 0:
        print("Nuclei volume is empty (no masks found).")
        return None

    (nx_min, ny_min, nz_min) = non_zeros.min(axis=0)
    (nx_max, ny_max, nz_max) = non_zeros.max(axis=0) + 1
    

    nuclei_cropped = nuclei_volume_xyz[nx_min:nx_max, ny_min:ny_max, nz_min:nz_max]
    pad_size = 5 
    nuclei_padded = np.pad(nuclei_cropped, pad_size, mode='constant', constant_values=0)
    
    print(f"Processing Nuclei Volume Shape: {nuclei_padded.shape}")
    
    print("Calculating Nuclei SDF...")
    dist_inside = distance_transform_edt(nuclei_padded, sampling=(dx, dy, dz))
    dist_outside = distance_transform_edt(1 - nuclei_padded, sampling=(dx, dy, dz))
    nuclei_sdf = dist_inside - dist_outside
    nuclei_sdf = gaussian_filter(nuclei_sdf, sigma=[1.0, 1.0, 0.5]) 

    # extract mesh
    return mesh_from_sdf(
        nuclei_sdf,
        (dx, dy, dz),
        (
            (nx_min - pad_size) * dx,
            (ny_min - pad_size) * dy,
            (nz_min - pad_size) * dz,
        ),
    )


def get_diameter(binary_slice):
    """Calculates the diameter of the largest contour in a binary slice."""
    contours, _ = cv2.findContours(binary_slice, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return 0
    largest = max(contours, key=cv2.contourArea)
    (_, _), radius = cv2.minEnclosingCircle(largest)
    return radius * 2


def main():
    parser = argparse.ArgumentParser(description="Build 3D mesh from 2D mask slices.")
    parser.add_argument('--dir', type=str, required=True, help="Root directory, contains voxel size file.")
    parser.add_argument('--masks_dir', type=str, required=True, help="Directory containing 2D mask slices (Spheroid AOI).")
    parser.add_argument('--nuclei_masks_dir', type=str, required=True, help="Directory containing 2D nuclei mask slices.")
    parser.add_argument('--id', type=str, required=True, help="Identifier for the dataset.")
    parser.add_argument(
        '--reconstruct',
        action="store_true",
        help="Mirror the measured lower half for visualization only.",
    )
    parser.add_argument(
        '--nuclei',
        action="store_true",
        help="Display the red-channel nuclei mesh.",
    )
    args = parser.parse_args()

    try:
        with open(f"{args.dir}/voxel_size_zst_{args.id}.txt") as f:
            lines = f.readlines()
        voxel_size = [float(x.strip()) for x in lines if not x.startswith("#")]
        if len(voxel_size) != 3 or any(not np.isfinite(v) or v <= 0 for v in voxel_size):
            raise ValueError(f"Expected three positive voxel sizes in {args.dir}")
        dx, dy, dz = voxel_size
        print(f"Voxel size: X={dx}, Y={dy}, Z={dz}")
    except FileNotFoundError:
        print("Warning: Voxel size file not found. Defaulting to 1.0")
        dx, dy, dz = 1.0, 1.0, 1.0

    mask_dir = Path(args.masks_dir)
    mask_files = sorted(mask_dir.glob(f"zst_{args.id}_*.tif"))

    if not mask_files:
        raise FileNotFoundError(f"No mask images found in {mask_dir}")

    print(f"Loading {len(mask_files)} Spheroid slices...")

    all_slices = []
    for f in mask_files:
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise OSError(f"Could not read mask image: {f}")
        
        binary = (img > 127).astype(np.uint8)
        all_slices.append(binary)

    if not any(np.any(slice_mask) for slice_mask in all_slices):
        raise ValueError(f"No non-empty spheroid mask slices found for stack {args.id}.")

    # symmetrical reconstruction
    diameters = [get_diameter(s) for s in all_slices]
    equator_idx = np.argmax(diameters)

    bottom = all_slices[:equator_idx + 1]
    top = bottom[:-1][::-1]
    if args.reconstruct:
        full_stack = bottom + top
    else:
        full_stack = all_slices

    volume_zyx = np.stack(full_stack, axis=0) 
    volume_xyz = np.transpose(volume_zyx, (2, 1, 0)) 

    non_zeros = np.argwhere(volume_xyz > 0)
    if non_zeros.size == 0:
        raise ValueError("Volume is empty!")

    (x_min, y_min, z_min) = non_zeros.min(axis=0)
    (x_max, y_max, z_max) = non_zeros.max(axis=0) + 1

    cropped_volume = volume_xyz[x_min:x_max, y_min:y_max, z_min:z_max]

    pad_size = 5
    cropped_volume = np.pad(cropped_volume, pad_size, mode='constant', constant_values=0)

    for i in range(cropped_volume.shape[2]):
        cropped_volume[:, :, i] = cv2.medianBlur(cropped_volume[:, :, i], 3)

    sampling_anisotropy = (dx, dy, dz) 
    dist_inside = distance_transform_edt(cropped_volume, sampling=sampling_anisotropy)
    dist_outside = distance_transform_edt(1 - cropped_volume, sampling=sampling_anisotropy)
    sdf_grid = dist_inside - dist_outside

    sdf_grid = gaussian_filter(sdf_grid, sigma=[0.0, 0.0, 0.4])

    # mesh extraction
    mesh = mesh_from_sdf(
        sdf_grid,
        (dx, dy, dz),
        (
            (x_min - pad_size) * dx,
            (y_min - pad_size) * dy,
            (z_min - pad_size) * dz,
        ),
    )

    # build nuclei mesh
    if args.nuclei:
        nuclei_mesh = create_nuclei_mesh(
            args.nuclei_masks_dir, 
            args.id, 
            dx, dy, dz,
        )
    else:
        nuclei_mesh = None

    # 3D visualization
    plotter = pv.Plotter(window_size=[1000, 1000])
    
    # spheroid (green)
    opacity = 0.7 if nuclei_mesh is not None else 1.0
    plotter.add_mesh(mesh, color="lightgreen", smooth_shading=True, specular=0.1, opacity=opacity, label="Spheroid")
    
    # nuclei (red)
    if nuclei_mesh is not None:
        plotter.add_mesh(nuclei_mesh, color="red", smooth_shading=True, specular=0.3, label="Nuclei")

    plotter.add_axes()
    plotter.show_grid()
    plotter.camera_position = "iso"
    print("Rendering...")
    plotter.show()

if __name__ == '__main__':
    main()