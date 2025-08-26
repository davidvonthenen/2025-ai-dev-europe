import os
import json
import shutil

def main():
    # 1. Locate directories
    cwd = os.getcwd()
    print(f"Current working directory: {cwd}")

    normal_dir  = os.path.join(cwd, 'new', 'BBT', 'normal')
    sarcasm_dir = os.path.join(cwd, 'new', 'BBT', 'sarcasm')
    os.makedirs(normal_dir, exist_ok=True)
    os.makedirs(sarcasm_dir, exist_ok=True)
    normal_dir  = os.path.join(cwd, 'new', 'GOLDENGIRLS', 'normal')
    sarcasm_dir = os.path.join(cwd, 'new', 'GOLDENGIRLS', 'sarcasm')
    os.makedirs(normal_dir, exist_ok=True)
    os.makedirs(sarcasm_dir, exist_ok=True)
    normal_dir  = os.path.join(cwd, 'new', 'FRIENDS', 'normal')
    sarcasm_dir = os.path.join(cwd, 'new', 'FRIENDS', 'sarcasm')
    os.makedirs(normal_dir, exist_ok=True)
    os.makedirs(sarcasm_dir, exist_ok=True)
    normal_dir  = os.path.join(cwd, 'new', 'SARCASMOHOLICS', 'normal')
    sarcasm_dir = os.path.join(cwd, 'new', 'SARCASMOHOLICS', 'sarcasm')
    os.makedirs(normal_dir, exist_ok=True)
    os.makedirs(sarcasm_dir, exist_ok=True)
    normal_dir  = os.path.join('normal')
    sarcasm_dir = os.path.join('sarcasm')

    # 2. Load your JSON metadata
    json_path = os.path.join(cwd, 'sarcasm_data.json')
    with open(json_path, 'r') as f:
        data = json.load(f)

    # 3. Iterate, trace, and move
    for key, props in data.items():
        # 🔍 Debug/trace output
        print(f"[TRACE] Processing entry: {key}")

        # choose destination based on the sarcasm flag
        type_dir = sarcasm_dir if props.get('sarcasm', True) else normal_dir
        # print(f"[TRACE] Using directory: {type_dir}")
        show_name = props.get('show', "unknown")
        # print(f"[TRACE] Show name: {show_name}")

        # src
        # adjust extension if your videos are .mov, .avi, etc.
        filename = f"{key}.mp4"
        src = os.path.join(type_dir, filename)

        if not os.path.exists(src):
            print(f"src: {src}")
            print(f"[!] Missing file for key {key}: {filename}")
            continue

        # dst
        dest = os.path.join("new", show_name, type_dir, filename)

        shutil.move(src, dest)
        print(f"[→] Moved {src} → {dest}")

if __name__ == "__main__":
    main()
