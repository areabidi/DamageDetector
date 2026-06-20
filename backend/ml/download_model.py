# download_model.py
# -----------------
# This script downloads the YOLOv8 nano weights file.
#
# "nano" = the smallest/fastest version of YOLOv8
# Good for MVP — fast to download, fast to run.
# Later in Phase 2 we swap this for our custom trained weights.
#
# The file it downloads: yolov8n.pt (~6MB)
# Saved to: models/yolov8n.pt

import os
from ultralytics import YOLO  # Ultralytics handles the download for us

def download_weights():

    # ── 1. Build the path to the models/ folder ───────────
    # os.path.dirname(__file__) = folder where this script lives
    # ../../models = go up two folders, into the models/ folder
    models_dir = os.path.join(
        os.path.dirname(__file__), "../../models"
    )

    # Make sure the models/ folder exists
    # exist_ok=True means "don't crash if it already exists"
    os.makedirs(models_dir, exist_ok=True)

    # Full path where we want to save the weights file
    weight_path = os.path.join(models_dir, "yolov8n.pt")


    # ── 2. Skip download if already exists ────────────────
    # No point downloading again if we already have it
    if os.path.exists(weight_path):
        print(f"Weights already exist at: {weight_path}")
        print("Skipping download.")
        return weight_path


    # ── 3. Download the weights ────────────────────────────
    # When you call YOLO("yolov8n.pt"), Ultralytics automatically
    # downloads it from their servers if it's not found locally.
    # It saves it in the current working directory first.
    print("Downloading YOLOv8n weights (~6MB)...")
    print("This only happens once.")

    model = YOLO("yolov8n.pt")  # downloads here automatically


    # ── 4. Move it to our models/ folder ──────────────────
    # Ultralytics saves it in the current folder by default.
    # We move it to our models/ folder to keep things tidy.
    default_save_path = "yolov8n.pt"

    if os.path.exists(default_save_path):
        os.rename(default_save_path, weight_path)
        print(f"Moved weights to: {weight_path}")
    else:
        # Sometimes Ultralytics saves it in a different location
        # If so, just note where it ended up
        print(f"Weights downloaded by Ultralytics.")
        print(f"Expected location: {weight_path}")

    print("Done!")
    return weight_path


# ── Run when called directly ───────────────────────────────
# This block only runs if you call this file directly:
#   python backend/ml/download_model.py
# It does NOT run if another file imports this one.
if __name__ == "__main__":
    download_weights()