import numpy as np
import pyvista as pv
from pathlib import Path
from bitstring import BitArray
from skimage import measure
from scipy.ndimage import (
    zoom,
    gaussian_filter,
    distance_transform_edt,
    binary_opening
)

# ----------------------------
# LOAD VOXEL
# ----------------------------
def load_voxel(filename, dim=(64, 64, 64)):
    with open(filename, 'rb') as f:
        bits = BitArray(f.read())

    # Fix bit ordering
    bits_fixed = BitArray()
    for i in range(0, len(bits), 8):
        bits_fixed.append(bits[i:i+8][::-1])

    arr = np.array([1 if b else 0 for b in bits_fixed])
    voxel = arr.reshape(dim, order='F')

    # Fix block orientation
    for i in range(8):
        voxel[i*8:(i+1)*8] = voxel[i*8:(i+1)*8][::-1]

    return voxel


# ----------------------------
# VOXEL → SDF → MESH
# ----------------------------
def voxel_to_mesh(voxel,
                  upsample=2,
                  sigma=0.3,
                  smooth_iter=5,
                  decimate_fraction=0.05):

    # Step 1: Clean binary (remove noise, preserve thin features)
    voxel_bin = (voxel > 0.5)

    voxel_bin = binary_opening(
        voxel_bin,
        structure=np.ones((2,2,2))
    )

    # Step 2: Signed Distance Field (SDF)
    dist_out = distance_transform_edt(~voxel_bin)
    dist_in  = distance_transform_edt(voxel_bin)
    sdf = dist_out - dist_in   # positive outside, negative inside

    # Step 3: Upsample SDF (continuous field!)
    sdf_highres = zoom(sdf, (upsample,)*3, order=1)

    # Step 4: Light smoothing (critical but controlled)
    sdf_highres = gaussian_filter(sdf_highres, sigma=sigma)

    # Step 5: Marching cubes at zero level set
    verts, faces, normals, _ = measure.marching_cubes(
        sdf_highres,
        level=0.0
    )

    faces = np.hstack([
        np.full((faces.shape[0], 1), 3),
        faces
    ]).astype(np.int64)

    mesh = pv.PolyData(verts, faces)

    # Step 6: Keep only largest connected component
    mesh = mesh.connectivity('largest')

    # Step 7: Feature-preserving smoothing
    mesh = mesh.smooth_taubin(
        n_iter=smooth_iter,
        pass_band=0.15
    )

    # Step 8: Very light decimation
    if decimate_fraction > 0:
        mesh = mesh.decimate_pro(decimate_fraction)

    return mesh


# ----------------------------
# MAIN LOOP
# ----------------------------
folders = [
    r"FOLDER_CONTAINING_GENERATED_VOXELS",
    r"FOLDER_CONTAINING_PERTURBED_VOXELS",
    r"FOLDER_CONTAINING_ORIGINAL_VOXELS"
]

output_png_folder = Path(
    r"REPLACE_PATH\voxel_images"
)
output_png_folder.mkdir(parents=True, exist_ok=True)

blue_color = (0.2, 0.4, 0.8)

for folder in folders:
    folder_path = Path(folder)
    voxel_files = sorted(folder_path.glob("*.voxel"))

    for vf in voxel_files:
        print(f"Processing {vf.name}...")

        voxel = load_voxel(vf)

        mesh = voxel_to_mesh(
            voxel,
            upsample=2,        # critical for 64³
            sigma=0.5,         # tune 0.3–0.6
            smooth_iter=10,
            decimate_fraction=0.05
        )

        # Rendering
        plotter = pv.Plotter(off_screen=True)
        plotter.add_mesh(mesh, color=blue_color)

        plotter.view_isometric()
        plotter.enable_eye_dome_lighting()
        plotter.set_background("white")

        plotter.remove_bounds_axes()
        plotter.hide_axes()

        png_filename = output_png_folder / f"{vf.parent.name}_{vf.stem}.png"
        print(f"Saving {png_filename}")

        plotter.screenshot(str(png_filename))
        plotter.close()
