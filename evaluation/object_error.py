import numpy as np
from pathlib import Path

# ==================================================
# Object Position Evaluation (UTM World Frame)
# ==================================================

def run_object_position_eval(sfm_dir, GT_OBJECT):

    sfm_dir = Path(sfm_dir)

    print("\n==============================")
    print("Object Position Evaluation")
    print("SFM directory:", sfm_dir)
    print("==============================")

    pts_file = sfm_dir / "points3d_world.npy"

    if not pts_file.exists():
        raise FileNotFoundError(f"points3d_world.npy not found in {sfm_dir}")

    pts_world = np.load(pts_file)

    # ===============================
    # Simple centroid (mean)
    # ===============================

    centroid = np.mean(pts_world, axis=0)

    # ===============================
    # Position Error
    # ===============================

    error = np.linalg.norm(centroid - GT_OBJECT)

    print("\nEstimated object centroid (UTM):")
    print("E:", centroid[0])
    print("N:", centroid[1])
    print("H:", centroid[2])

    print("\nGT object (UTM):")
    print("E:", GT_OBJECT[0])
    print("N:", GT_OBJECT[1])
    print("H:", GT_OBJECT[2])

    print("\nPosition error (meters):", error)

    return centroid, error
