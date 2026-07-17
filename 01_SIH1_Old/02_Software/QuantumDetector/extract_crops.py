# FILE NAME: extract_crops.py
# This script builds our "ultimate" positive dataset.
# It finds all the plastic particles in the GitHub (detector) dataset,
# crops them out, resizes them, and adds them to our 'plastics' training folder.

import os
import cv2
import numpy as np
import shutil  # For file operations

print("--- Starting Advanced Dataset Build (Positive Class) ---")

# --- Configuration ---
IMG_SOURCE_DIRS = ["./dataset/images/train/", "./dataset/images/valid/"]
LABEL_SOURCE_DIRS = ["./dataset/labels/train/", "./dataset/labels/valid/"]

# Destination: Our classifier training folder
DEST_PLASTICS_DIR = "./training_data/plastics/"

CROP_SIZE = (64, 64) # This MUST match the IMG_SHAPE in eye.py
total_crops_saved = 0

# Make sure our destination folder exists
os.makedirs(DEST_PLASTICS_DIR, exist_ok=True)


# --- Main Extraction Loop ---
# We will loop through both the 'train' and 'valid' folders from the GitHub data
for img_dir, label_dir in zip(IMG_SOURCE_DIRS, LABEL_SOURCE_DIRS):
    
    print(f"\nScanning source folder: {img_dir}")
    
    if not os.path.exists(img_dir) or not os.path.exists(label_dir):
        print(f"Warning: Could not find data at {img_dir} or {label_dir}. Skipping.")
        continue

    label_files = [f for f in os.listdir(label_dir) if f.endswith(".txt")]
    print(f"Found {len(label_files)} label files to process...")

    for label_filename in label_files:
        base_name = os.path.splitext(label_filename)[0]
        img_filename = base_name + ".jpg"
        img_path = os.path.join(img_dir, img_filename)
        label_path = os.path.join(label_dir, label_filename)

        if not os.path.exists(img_path):
            continue
            
        image = cv2.imread(img_path)
        if image is None:
            continue
            
        (img_h, img_w, _) = image.shape
        with open(label_path, 'r') as f:
            lines = f.readlines()

        # Loop through all bounding boxes defined in the file
        for line in lines:
            parts = line.strip().split(' ')
            if len(parts) == 5:
                try:
                    x_c_norm, y_c_norm, w_norm, h_norm = map(float, parts[1:])
                    
                    box_w = int(w_norm * img_w)
                    box_h = int(h_norm * img_h)
                    x_min = int((x_c_norm * img_w) - (box_w / 2))
                    y_min = int((y_c_norm * img_h) - (box_h / 2))
                    x_max = x_min + box_w
                    y_max = y_min + box_h
                    
                    particle_crop = image[y_min:y_max, x_min:x_max]
                    
                    if particle_crop.size == 0:
                        continue
                        
                    particle_resized = cv2.resize(particle_crop, CROP_SIZE)
                    
                    new_filename = f"crop_github_{base_name}_{total_crops_saved}.jpg"
                    save_path = os.path.join(DEST_PLASTICS_DIR, new_filename)
                    cv2.imwrite(save_path, particle_resized)
                    
                    total_crops_saved += 1

                except Exception as e:
                    print(f"  Warning: Skipping bad label line '{line}'. Error: {e}")

print("\n---------------------------------------------------------")
print(f"✅✅✅ Advanced Dataset 'Plastics' Folder Created! ✅✅✅")
print(f"Found and saved {total_crops_saved} new 'plastic' crops.")
print(f"These have been added to your '{DEST_PLASTICS_DIR}' folder.")