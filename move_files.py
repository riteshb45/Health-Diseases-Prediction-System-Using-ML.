import os
import shutil

# Source and destination directories
src = r'd:\Disease-Prediction-system-using-Machine-Learning-and-Flask-master\Disease-Prediction-system-using-Machine-Learning-and-Flask-master'
dst = r'd:\Disease-Prediction-system-using-Machine-Learning-and-Flask-master'

# Move all files and directories
for item in os.listdir(src):
    s = os.path.join(src, item)
    d = os.path.join(dst, item)
    if os.path.isdir(s):
        # If it's a directory, use shutil.copytree() to copy it
        if os.path.exists(d):
            # If destination exists, merge the directories
            for root, dirs, files in os.walk(s):
                for file in files:
                    src_path = os.path.join(root, file)
                    dst_path = os.path.join(d, os.path.relpath(root, src), file)
                    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
                    shutil.move(src_path, dst_path)
        else:
            shutil.move(s, d)
    else:
        # If it's a file, just move it
        shutil.move(s, d)

# Remove the now empty directory
try:
    os.rmdir(src)
    print("Successfully moved all files and removed the empty directory.")
except OSError as e:
    print(f"Error removing directory: {e}")
    print("You may need to manually remove the empty directory.")
