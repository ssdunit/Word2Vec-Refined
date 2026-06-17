import shutil
import os

current_script_dir = os.path.dirname(os.path.abspath(__file__))
target_folder = os.path.join(current_script_dir,"src")

parent_dir = os.path.dirname(target_folder)
folder_name = os.path.basename(target_folder)

shutil.make_archive("src", "zip", root_dir=parent_dir, base_dir=folder_name)

