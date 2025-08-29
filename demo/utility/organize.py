import os
import json
import shutil

def main():
    # 1. Locate directories
    cwd = os.getcwd()
    print(f"Current working directory: {cwd}")

    video_dir   = os.path.join(cwd, 'original')
    normal_dir  = os.path.join(cwd, 'normal')
    sarcasm_dir = os.path.join(cwd, 'sarcasm')
    os.makedirs(normal_dir, exist_ok=True)
    os.makedirs(sarcasm_dir, exist_ok=True)

    # 2. Load your JSON metadata
    json_path = os.path.join(cwd, 'sarcasm_data.json')
    with open(json_path, 'r') as f:
        data = json.load(f)

    # 3. Iterate, trace, and move
    for key, props in data.items():
        # 🔍 Debug/trace output
        print(f"[TRACE] Processing entry: {key}")

        # adjust extension if your videos are .mov, .avi, etc.
        filename = f"{key}.mp4"
        src = os.path.join(video_dir, filename)

        if not os.path.exists(src):
            print(f"[!] Missing file for key {key}: {filename}")
            continue

        # choose destination based on the sarcasm flag
        dest_dir = sarcasm_dir if props.get('sarcasm', True) else normal_dir
        dest = os.path.join(dest_dir, filename)

        shutil.move(src, dest)
        print(f"[→] Moved {filename} → {dest_dir}")

if __name__ == "__main__":
    main()
