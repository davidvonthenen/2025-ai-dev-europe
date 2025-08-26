#!/usr/bin/env python3
# facial_landmarks_batch_to_csv.py
#
# Walk a directory of sequential frame PNGs, detect faces, extract the 68-point
# landmarks, and export them to a CSV file:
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

import cv2
import dlib
import imutils
from imutils import face_utils

# ---------------------------------------------------------------------------
# Landmark labels (iBUG/300-W 68-point model)
# ---------------------------------------------------------------------------
LANDMARK_LABELS = [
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


def natural_sort_key(filepath: Path):
    """Return an integer sort key based on the first number in the filename."""
    match = FRAME_NUM_RE.search(filepath.name)
    return int(match.group(1)) if match else -1


def parse_args():
    ap = argparse.ArgumentParser(
        description="Batch facial-landmark extractor that writes a CSV file."
    )
    ap.add_argument(
        "-p", "--shape-predictor", default="shape_predictor_68_face_landmarks.dat",
        help="Path to dlib's 68-point facial-landmark predictor (.dat)"
    )
    ap.add_argument(
        "-d", "--input-dir", required=True,
        help="Directory containing sequential PNG frames"
    )
    ap.add_argument(
        "-o", "--output", default="landmarks.csv",
        help="Destination CSV file (default: landmarks.csv)"
    )
    ap.add_argument(
        "-w", "--resize-width", type=int, default=500,
        help="Resize width for faster detection (default: 500 px)"
    )
    return ap.parse_args()


def main():
    args = parse_args()

    # ----------------------------------------------------------------------
    # Initialise dlib models
    # ----------------------------------------------------------------------
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(args.shape_predictor)

    # ----------------------------------------------------------------------
    # Collect and sort frame paths
    # ----------------------------------------------------------------------
    frame_paths = sorted(
        Path(args.input_dir).glob("*.png"),
        key=natural_sort_key
    )
    if not frame_paths:
        sys.exit(f"[ERROR] No *.png files found in {args.input_dir}")

    # ----------------------------------------------------------------------
    # CSV output
    # ----------------------------------------------------------------------
    with open(args.output, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["frame_id", "face_id", "label", "x", "y"])

        for frame_idx, frame_path in enumerate(frame_paths, start=1):
            image = cv2.imread(str(frame_path))
            if image is None:
                print(f"[WARN] Could not read {frame_path}; skipping.")
                continue

            image = imutils.resize(image, width=args.resize_width)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            rects = detector(gray, 1)
            if not rects:
                # Still record that the frame was processed (optional).
                print(f"[INFO] No faces detected in {frame_path}.")
                continue

            for face_id, rect in enumerate(rects, start=1):
                shape = predictor(gray, rect)
                coords = face_utils.shape_to_np(shape)  # (68, 2)

                for label, (x, y) in zip(LANDMARK_LABELS, coords):
                    writer.writerow([frame_idx, face_id, label, int(x), int(y)])

            print(f"[INFO] Processed frame {frame_idx:05d} with "
                  f"{len(rects)} face(s).")

    print(f"\n[DONE] Landmark CSV written to {args.output}")


if __name__ == "__main__":
    main()
