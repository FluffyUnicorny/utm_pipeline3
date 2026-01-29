import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import shutil
import sys
import utm

# ==================================================
# ARGUMENT PARSER
# ==================================================

def parse_args():
    parser = argparse.ArgumentParser(description="SfM → UTM Object Localization Pipeline")

    parser.add_argument("--img_dir", required=True, help="Path to image folder")
    parser.add_argument("--csv_path", required=True, help="Path to camera_world.csv")
    parser.add_argument("--output_dir", default="./output", help="Output folder")

    return parser.parse_args()


args = parse_args()

IMG_DIR = Path(args.img_dir)
CSV_PATH = Path(args.csv_path)
OUTPUT_DIR = Path(args.output_dir)


# ==================================================
# CONFIG
# ==================================================

# ---- GT OBJECT (Lat/Lon) ----
GT_LAT = 13.84682465
GT_LON = 100.5653152
GT_ALT = -5.409000397

E_gt, N_gt, zone, letter = utm.from_latlon(GT_LAT, GT_LON)
GT_OBJECT = np.array([E_gt, N_gt, GT_ALT])

print("GT OBJECT (UTM):", GT_OBJECT)
print("UTM Zone:", zone, letter)

ROOT = Path(__file__).resolve().parent


# ==================================================
# PREPARE OUTPUT FOLDER
# ==================================================

if OUTPUT_DIR.exists():
    shutil.rmtree(OUTPUT_DIR)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sfm_dir = OUTPUT_DIR / "sfm"
sfm_dir.mkdir(parents=True, exist_ok=True)


# ==================================================
# STEP 1 — Load Calibration
# ==================================================

print("\n===== STEP 1: Load Calibration =====")

calib_dir = ROOT / "calibration" / "params"

K = np.load(calib_dir / "K.npy")
dist = np.load(calib_dir / "dist.npy")

print("Loaded calibration from:", calib_dir)


# ==================================================
# STEP 2 — SfM
# ==================================================

from sfm.sfm import run_sfm

print("\n===== STEP 2: SfM =====")

ok = run_sfm(IMG_DIR, sfm_dir)

if not ok:
    print("SfM FAILED")
    sys.exit(1)


# ==================================================
# STEP 3 — Alignment (SfM → UTM)
# ==================================================

from alignment.align_world import run_umeyama_alignment

print("\n===== STEP 3: Alignment (UTM) =====")

s, R, t, cam_rmse = run_umeyama_alignment(sfm_dir, args.csv_path)

print("Alignment RMSE:", cam_rmse)


# ==================================================
# STEP 4 — Refinement (UTM SPACE)
# ==================================================

from refinement.refine_camera import robust_refine_camera

print("\n===== STEP 4: Refinement (UTM) =====")

sfm_cam = np.load(sfm_dir / "camera_centers.npy")

gps = pd.read_csv(CSV_PATH)


# ---- Convert CSV Lon/Lat → UTM ----

utm_list = []

for _, row in gps.iterrows():

    lon = row["E"]    # longitude
    lat = row["N"]    # latitude
    h = row["H"]

    E_utm, N_utm, zone, letter = utm.from_latlon(lat, lon)

    utm_list.append([E_utm, N_utm, h])

gps_xyz = np.array(utm_list)[:len(sfm_cam)]

print("Refinement UTM Zone:", zone, letter)


# ---- Refine transform in METRIC space ----

R_ref, t_ref = robust_refine_camera(
    s, R, t,
    sfm_cam,
    gps_xyz,
    fix_scale=True,
    anchor_translation=False
)

R = R_ref
t = t_ref


# ==================================================
# STEP 4.2 — SfM Point Cloud Cleaning
# ==================================================

print("\n===== STEP 4.2: Clean SfM Points =====")

sfm_pts = np.load(sfm_dir / "points3d.npy")

center = np.mean(sfm_pts, axis=0)

dist = np.linalg.norm(sfm_pts - center, axis=1)

r_th = np.percentile(dist, 90)
mask_r = dist < r_th

z = np.abs(sfm_pts[:, 2])
z_th = np.percentile(z, 90)
mask_z = z < z_th

mask = mask_r & mask_z

sfm_pts_clean = sfm_pts[mask]

print("SfM points before:", len(sfm_pts))
print("SfM points after :", len(sfm_pts_clean))

np.save(sfm_dir / "points3d_clean.npy", sfm_pts_clean)


# ==================================================
# STEP 4.5 — Transform SfM Points → UTM
# ==================================================

print("\n===== STEP 4.5: Generate World Points =====")

sfm_pts_map = np.zeros_like(sfm_pts_clean)

sfm_pts_map[:, 0] = sfm_pts_clean[:, 0]
sfm_pts_map[:, 1] = sfm_pts_clean[:, 2]
sfm_pts_map[:, 2] = -sfm_pts_clean[:, 1]

pts_world = (s * (R @ sfm_pts_map.T)).T + t

np.save(sfm_dir / "points3d_world.npy", pts_world)

print("Saved points3d_world.npy")


# ==================================================
# STEP 5 — Object Evaluation
# ==================================================

from evaluation.object_error import run_object_position_eval

print("\n===== STEP 5: Evaluation =====")

centroid, error = run_object_position_eval(sfm_dir, GT_OBJECT)


# ==================================================
# SUMMARY
# ==================================================

print("\n===================================")
print("PIPELINE FINISHED (PATH MODE)")
print("Image dir :", IMG_DIR)
print("CSV path  :", CSV_PATH)
print("Output dir:", OUTPUT_DIR)
print("Scale factor:", s)
print("Alignment RMSE (m):", cam_rmse)
print("Object position error (m):", error)
print("===================================")
