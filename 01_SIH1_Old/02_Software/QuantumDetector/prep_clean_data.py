# FILE NAME: prep_clean_data.py
# This script automatically creates our "clean" dataset.
# It finds the Mendeley zip file, creates the "clean" folder,
# and extracts ONLY the algae images into it.

import os
import zipfile
import shutil  # For file copying

# --- Configuration ---
ZIP_FILE_NAME = "Microplastics and algae.zip"
DEST_DIR = "./training_data/clean/"
SOURCE_FOLDER_INSIDE_ZIP = "algae I/" # This is the folder we want from the zip

print(f"--- Preparing 'Clean' (Algae) Dataset ---")

# 1. Check if the zip file exists
if not os.path.exists(ZIP_FILE_NAME):
    print(f"\n❌ FATAL ERROR: File not found: '{ZIP_FILE_NAME}'")
    print(f"Please download this file from Mendeley Data (dataset yyn2g83vsy) and")
    print(f"save the zip file in this project folder: {os.getcwd()}")
    exit()

# 2. Create our destination folder
print(f"Found '{ZIP_FILE_NAME}'.")
print(f"Creating destination folder: {DEST_DIR}")
os.makedirs(DEST_DIR, exist_ok=True)

count = 0
try:
    # 3. Open the zip file to read it
    with zipfile.ZipFile(ZIP_FILE_NAME, 'r') as zip_ref:
        # Get a list of all files in the zip archive
        all_files_in_zip = zip_ref.namelist()
        
        for file_path in all_files_in_zip:
            # 4. Check if the file is inside the "algae I" folder AND is an image
            if file_path.startswith(SOURCE_FOLDER_INSIDE_ZIP) and file_path.lower().endswith(('.png', '.jpg', '.jpeg')):
                
                # Get just the filename (e.g., "image.jpg") from the full path ("algae I/image.jpg")
                filename = os.path.basename(file_path)
                
                if not filename: # If it's just the folder entry itself, skip it
                    continue

                # Define the full, new path for this file
                new_dest_path = os.path.join(DEST_DIR, filename)
                
                # 5. Read the file's data from the zip and write it to the new location
                with zip_ref.open(file_path) as source_file:
                    with open(new_dest_path, 'wb') as dest_file:
                        shutil.copyfileobj(source_file, dest_file)
                count += 1
    
    print("\n---------------------------------------------------------")
    print(f"✅✅✅ SUCCESS! ✅✅✅")
    print(f"Successfully extracted and saved {count} 'clean' algae images to the '{DEST_DIR}' folder.")

except Exception as e:
    print(f"\n❌ ERROR processing zip file. Is it corrupted or the wrong file?")
    print(f"Error: {e}")