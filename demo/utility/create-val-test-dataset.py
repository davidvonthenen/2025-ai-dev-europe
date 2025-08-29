from pathlib import Path
import os
import shutil
import json

def leftover_train_files():
    cwd = os.getcwd()
    print(f"Current working directory: {cwd}")

    os.makedirs("./new/train/normal", exist_ok=True)
    os.makedirs("./new/train/sarcasm", exist_ok=True)

    # Load your JSON metadata
    json_path = os.path.join(cwd, 'sarcasm_data.json')
    with open(json_path, 'r') as f:
        data = json.load(f)

    # Iterate, trace, and move
    for key, props in data.items():
        # 🔍 Debug/trace output
        print(f"[TRACE] Processing entry: {key}")

        # what is the source directory for the CSV file
        src_dir = ""
        dst_dir = ""
        if props.get('sarcasm', True):
            # Move to sarcasm directory
            src_dir = "./data/sarcasm"
            dst_dir = "./new/train/sarcasm"
        else:
            # Move to normal directory
            src_dir = "./data/normal"
            dst_dir = "./new/train/normal"

        # create the  filename
        src_filename = f"{src_dir}/{key}.csv"
        dst_filename = f"{dst_dir}/{key}.csv"

        if not os.path.exists(src_filename):
            print(f"[!] Missing file: {src_filename}")
            continue

        shutil.move(src_filename, dst_filename)
        print(f"[→] Moved {src_filename} → {dst_filename}")

def move_file(src, dest):
    try:
        shutil.move(src, dest)
        print(f"File '{src}' copied successfully to '{dest}'")
    except FileNotFoundError:
        print(f"Error: Source file '{src}' not found.")
    except Exception as e:
        print(f"An error occurred: {e}")

# def copy_file(src, dest):
#     try:
#         shutil.copy(src, dest)
#         print(f"File '{src}' copied successfully to '{dest}'")
#     except FileNotFoundError:
#         print(f"Error: Source file '{src}' not found.")
#     except Exception as e:
#         print(f"An error occurred: {e}")

def read_file():
    # file = Path("people.txt") # test the exception
    file = Path("dataset.txt")
    print(f"file name: {file.name}")

    if not file.exists():
        print("File not found!")
        return

    mkdir_path = Path("./new/validate/sarcasm")
    if not mkdir_path.exists():
        mkdir_path.mkdir(parents=True, exist_ok=True)
    mkdir_path = Path("./new/test/sarcasm")
    if not mkdir_path.exists():
        mkdir_path.mkdir(parents=True, exist_ok=True)
    mkdir_path = Path("./new/validate/normal")
    if not mkdir_path.exists():
        mkdir_path.mkdir(parents=True, exist_ok=True)
    mkdir_path = Path("./new/test/normal")
    if not mkdir_path.exists():
        mkdir_path.mkdir(parents=True, exist_ok=True)

    with open(file, "r") as file:
        validation_phase = False
        test_phase = False

        # Iterate over each line in the file
        for line in file:
            # Each 'line' includes the newline character (\n) at the end.
            # Use .strip() to remove leading/trailing whitespace, including the newline.
            processed_line = line.strip()

            # Perform operations on the processed_line
            # print(f"file contents: {processed_line}\n")
            lower_line = processed_line.lower()
            # print(f"lowercase: {lower_line}\n")

            if len(lower_line) == 0:
                # print("Empty line encountered, skipping.")
                continue

            # if line contains "validation" or "test", set the corresponding phase
            if "validation" in lower_line:
                print("Validation phase started.")
                validation_phase = True
                test_phase = False
                continue
            elif "test" in lower_line:
                print("Test phase started.")
                validation_phase = False
                test_phase = True
                continue

            split_by_space = lower_line.split(" ")
            # print(f"split by space: {split_by_space}\n")
            filename = split_by_space[1]

            tmp_file1 = Path("./data/sarcasm/" + filename)
            tmp_file2 = Path("./data/normal/" + filename)
            if tmp_file1.exists():
                # print(f"File {tmp_file1} exists.")
                if validation_phase:
                    # move file into validate directory
                    new_filename = Path("./new/validate/sarcasm/" + filename)
                    print(f"Moving/Copying {tmp_file1} to {new_filename} directory.")
                    move_file(tmp_file1, new_filename)
                elif test_phase:
                    # move file into test directory
                    new_filename = Path("./new/test/sarcasm/" + filename)
                    print(f"Moving/Copying {tmp_file1} to {new_filename} directory.")
                    move_file(tmp_file1, new_filename)
                else:
                    print("file does not exist in sarcasm or normal directories.")
            elif tmp_file2.exists():
                # print(f"File {tmp_file2} exists.")
                if validation_phase:
                    # move file into validate directory
                    new_filename = Path("./new/validate/normal/" + filename)
                    print(f"Moving/Copying {tmp_file2} to {new_filename} directory.")
                    move_file(tmp_file2, new_filename)
                elif test_phase:
                    # move file into test directory
                    new_filename = Path("./new/test/normal/" + filename)
                    print(f"Moving/Copying {tmp_file2} to {new_filename} directory.")
                    move_file(tmp_file2, new_filename)
                else:
                    print("file does not exist in sarcasm or normal directories.")
            else:
                print("file does not exist in sarcasm or normal directories.")


if __name__ == "__main__":
    read_file()
    leftover_train_files()
