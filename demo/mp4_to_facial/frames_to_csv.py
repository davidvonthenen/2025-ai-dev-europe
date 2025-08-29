#!/usr/bin/env python3
# facial_landmarks_batch_to_csv.py
#
# Recursively (configurable depth) walk a directory tree, detect faces in
# sequential PNG frames, extract the 68-point landmarks, and export a CSV file
# per leaf folder:
#
#   frame_id, face_id, label, x, y
#
# Tested with Python 3.8+, dlib 19.24+, OpenCV 4.x, imutils 0.5.x
# ---------------------------------------------------------------------------

import argparse
import csv
import os
import re
import sys
from pathlib import Path
from typing import Iterable, List, Tuple

import cv2
import dlib
import imutils
from imutils import face_utils

# ---------------------------------------------------------------------------
# Landmark labels (iBUG/300-W 68-point model)
# ---------------------------------------------------------------------------
LANDMARK_LABELS: List[str] = [
    #  0–16  Jaw
    "jaw_left_extreme", "jaw_left_2", "jaw_left_3", "jaw_left_4",
    "jaw_left_5", "jaw_left_6", "jaw_left_7", "jaw_left_8",
    "jaw_tip",
    "jaw_right_8", "jaw_right_7", "jaw_right_6", "jaw_right_5",
    "jaw_right_4", "jaw_right_3", "jaw_right_2", "jaw_right_extreme",
    # 17–21 Right eyebrow
    "brow_right_inner", "brow_right_2", "brow_right_3",
    "brow_right_4", "brow_right_outer",
    # 22–26 Left eyebrow
    "brow_left_inner", "brow_left_2", "brow_left_3",
    "brow_left_4", "brow_left_outer",
    # 27–30 Nose bridge
    "nose_bridge_1", "nose_bridge_2", "nose_bridge_3", "nose_tip",
    # 31–35 Nose base
    "nose_left_base", "nose_left_2", "nose_center_base",
    "nose_right_2", "nose_right_base",
    # 36–41 Right eye
    "eye_right_outer", "eye_right_top_1", "eye_right_top_2",
    "eye_right_inner", "eye_right_bottom_2", "eye_right_bottom_1",
    # 42–47 Left eye
    "eye_left_inner", "eye_left_top_1", "eye_left_top_2",
    "eye_left_outer", "eye_left_bottom_2", "eye_left_bottom_1",
    # 48–59 Outer mouth
    "mouth_left_corner", "mouth_upper_left_2", "mouth_upper_left_1",
    "mouth_upper_center", "mouth_upper_right_1", "mouth_upper_right_2",
    "mouth_right_corner", "mouth_lower_right_2", "mouth_lower_right_1",
    "mouth_lower_center", "mouth_lower_left_1", "mouth_lower_left_2",
    # 60–67 Inner mouth
    "mouth_inner_left_corner", "mouth_inner_upper_left",
    "mouth_inner_upper_center", "mouth_inner_upper_right",
    "mouth_inner_right_corner", "mouth_inner_lower_right",
    "mouth_inner_lower_center", "mouth_inner_lower_left",
]

# Regex to extract the numeric part of filenames like frame_000123.png
FRAME_NUM_RE = re.compile(r"(\d+)")


def natural_sort_key(filepath: Path) -> int:
    """Return an integer sort key based on the first number in the filename."""
    match = FRAME_NUM_RE.search(filepath.name)
    return int(match.group(1)) if match else -1


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Batch facial-landmark extractor that walks a directory tree "
            "and writes one CSV per leaf folder."
        )
    )
    ap.add_argument(
        "-p", "--shape-predictor", default="shape_predictor_68_face_landmarks.dat",
        help="Path to dlib's 68-point facial-landmark predictor (.dat)"
    )
    ap.add_argument(
        "-d", "--input-dir", default="data",
        help="Root directory containing subfolders of PNG frames"
    )
    # ap.add_argument(
    #     "-w", "--resize-width", type=int, default=500,
    #     help="Resize width for faster detection (default: 500 px)"
    # )
    ap.add_argument(
        "--depth", type=int, default=3,
        help="Levels below INPUT_DIR to treat as frame folders (default: 3)"
    )
    return ap.parse_args()


# ---------------------------------------------------------------------------
# Frame-folder discovery
# ---------------------------------------------------------------------------
def discover_frame_folders(root: Path, depth: int) -> Iterable[Path]:
    """
    Yield all sub-directories exactly `depth` levels below `root`.
    """
    if depth < 0:
        return
    if depth == 0:
        yield root
    else:
        for child in root.iterdir():
            if child.is_dir():
                yield from discover_frame_folders(child, depth - 1)


# ---------------------------------------------------------------------------
# Landmark extraction for a single folder
# ---------------------------------------------------------------------------
def process_folder(
    folder: Path,
    csv_path: Path,
    detector: dlib.fhog_object_detector,
    predictor: dlib.shape_predictor,
    # resize_width: int
) -> Tuple[int, int]:
    """
    Process `folder`, write landmarks to `csv_path`, and return:
    (frames_processed, total_faces_detected)
    """
    frame_paths = sorted(folder.glob("*.png"), key=natural_sort_key)
    if not frame_paths:
        print(f"[WARN] {folder} contains no PNG frames; skipping.")
        return 0, 0

    frames_processed = 0
    faces_detected_total = 0

    with open(csv_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["frame_id", "face_id", "label", "x", "y"])

        for frame_idx, frame_path in enumerate(frame_paths, start=1):
            image = cv2.imread(str(frame_path))
            if image is None:
                print(f"[WARN] Could not read {frame_path}; skipping.")
                continue

            # image = imutils.resize(image, width=resize_width)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            rects = detector(gray, 1)
            if not rects:
                # Optional: still record the processed frame
                print(f"[INFO] No faces in {frame_path}.")
                continue

            for face_id, rect in enumerate(rects, start=1):
                shape = predictor(gray, rect)
                coords = face_utils.shape_to_np(shape)  # (68, 2)

                for label, (x, y) in zip(LANDMARK_LABELS, coords):
                    writer.writerow([frame_idx, face_id, label, int(x), int(y)])

            frames_processed += 1
            faces_detected_total += len(rects)

        # END for frame
    # END with csv

    return frames_processed, faces_detected_total


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    root_dir = Path(args.input_dir).resolve()
    if not root_dir.is_dir():
        sys.exit(f"[ERROR] {root_dir} is not a directory.")

    # Initialise dlib models
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(args.shape_predictor)

    # Discover frame folders
    frame_folders = list(discover_frame_folders(root_dir, args.depth))
    if not frame_folders:
        sys.exit(f"[ERROR] No sub-directories found at depth {args.depth}.")

    print(f"[INFO] Found {len(frame_folders)} frame folder(s) at depth {args.depth}.")

    # Process each folder
    for folder in frame_folders:
        # Skip if folder contains sub-dirs (i.e. not a leaf at the given depth)
        if any(child.is_dir() for child in folder.iterdir()):
            continue

        parent = folder.parent
        csv_filename = f"{folder.name}.csv"
        csv_path = parent / csv_filename

        frames, faces = process_folder(
            # folder, csv_path, detector, predictor, args.resize_width
            folder, csv_path, detector, predictor
        )

        print(
            f"[DONE] {folder.relative_to(root_dir)} → {csv_filename} "
            f"({frames} frame(s), {faces} face(s))"
        )


if __name__ == "__main__":
    main()
