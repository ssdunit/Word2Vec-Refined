import os
import zipfile

current_script_dir = os.path.dirname(os.path.abspath(__file__))
folders = ["src", "Saved_Models"]

with zipfile.ZipFile("src.zip", "w", zipfile.ZIP_DEFLATED) as zipf:
    for folder in folders:
        for root, _, files in os.walk(os.path.join(current_script_dir, folder)):
            for file in files:
                zipf.write(os.path.join(root, file), os.path.relpath(os.path.join(root, file), current_script_dir))