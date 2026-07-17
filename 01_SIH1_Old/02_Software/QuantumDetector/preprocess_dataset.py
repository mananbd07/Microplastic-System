# FILE NAME: preprocess_dataset.py
# This script creates our final, enhanced dataset for training.

import os
import cv2
import numpy as np
from tqdm import tqdm # A nice progress bar library

# --- Configuration ---
SOURCE_DIR = "./training_data/"
DEST_DIR = "./training_data_enhanced/"

print(f"--- Starting Dataset Pre-processing ---")
print(f"Source: {SOURCE_DIR}")
print(f"Destination: {DEST_DIR}")

# Loop through our two classes: 'clean' and 'plastics'
for class_name in ["clean", "plastics"]:
    source_class_dir = os.path.join(SOURCE_DIR, class_name)
    dest_class_dir = os.path.join(DEST_DIR, class_name)
    
    # Create the new destination folders
    os.makedirs(dest_class_dir, exist_ok=True)
    
    if not os.path.exists(source_class_dir):
        print(f"\nWarning: Source folder not found, skipping: {source_class_dir}")
        continue

    image_files = [f for f in os.listdir(source_class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    print(f"\nProcessing {len(image_files)} images in '{class_name}' folder...")
    
    # Use tqdm for a progress bar
    for filename in tqdm(image_files, desc=f"Enhancing {class_name}"):
        try:
            # 1. Read the original image
            img_path = os.path.join(source_class_dir, filename)
            original_image = cv2.imread(img_path)
            if original_image is None: continue

            # 2. Convert to Grayscale for enhancement
            img_gray = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
            
            # 3. Denoise the image
            denoised_img = cv2.fastNlMeansDenoising(img_gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
            
            # 4. Apply CLAHE (Contrast Enhancement)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            enhanced_img = clahe.apply(denoised_img)
            
            # 5. Convert the enhanced grayscale image back to 3-channel BGR for our AI model
            final_image = cv2.cvtColor(enhanced_img, cv2.COLOR_GRAY2BGR)
            
            # 6. Save the new, enhanced image to the destination
            save_path = os.path.join(dest_class_dir, filename)
            cv2.imwrite(save_path, final_image)

        except Exception as e:
            print(f"Warning: Could not process file {filename}. Error: {e}")

print("\n---------------------------------------------------------")
print(f"✅✅✅ Dataset Pre-processing Complete! ✅✅✅")
print(f"All enhanced images have been saved to the '{DEST_DIR}' folder.")