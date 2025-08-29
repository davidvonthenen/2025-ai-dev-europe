#!/usr/bin/env python3
"""
Batch dlib 68-point landmark overlay → MP4

- Walks a directory of images
- Draws face rectangles and 68 landmarks on each image
- Letterboxes frames to a constant size to keep VideoWriter happy
- Writes an MP4 at the requested FPS

python batch_landmarks_to_video.py \
  --shape-predictor shape_predictor_68_face_landmarks.dat \
  --input-dir 1_11120 \
  --output-video out.mp4 \
  --fps 30 \
  --width 800
"""

import argparse
import re
from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import dlib
import imutils
import numpy as np


# ------------------------------- Utilities --------------------------------- #

def natural_key(s: str):
    """Sort file names in human order: img2.png before img10.png."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]

# def rect_to_bb(rect: dlib.rectangle) -> Tuple[int, int, int, int]:
#     x = rect.left()
#     y = rect.top()
#     w = rect.right() - x
#     h = rect.bottom() - y
#     return (x, y, w, h)

def shape_to_np(shape: dlib.full_object_detection, dtype="int") -> np.ndarray:
    """Convert dlib shape to a (68,2) NumPy array (0..67 inclusive)."""
    coords = np.zeros((68, 2), dtype=dtype)
    for i in range(68):
        coords[i] = (shape.part(i).x, shape.part(i).y)
    return coords

def list_images(root: Path) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    files = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in exts]
    files.sort(key=natural_key)
    return files

def parse_size(s: Optional[str]) -> Optional[Tuple[int, int]]:
    if not s:
        return None
    m = re.match(r"^\s*(\d+)\s*[xX]\s*(\d+)\s*$", s)
    if not m:
        raise ValueError(f"Invalid --size '{s}'. Use WIDTHxHEIGHT, e.g., 1280x720")
    return int(m.group(1)), int(m.group(2))

def letterbox(img: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Resize with aspect ratio preserved; pad to (out_h, out_w)."""
    h, w = img.shape[:2]
    scale = min(out_w / w, out_h / h)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Pad to target size
    pad_left  = (out_w - new_w) // 2
    pad_right = out_w - new_w - pad_left
    pad_top   = (out_h - new_h) // 2
    pad_bot   = out_h - new_h - pad_top
    bordered = cv2.copyMakeBorder(
        resized, pad_top, pad_bot, pad_left, pad_right,
        borderType=cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )
    return bordered

def annotate(image: np.ndarray, detector, predictor) -> np.ndarray:
    """Draw rectangles + 68 landmarks on all faces found."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    rects = detector(gray, 1)

    out = image.copy()
    for i, rect in enumerate(rects):
        shape = predictor(gray, rect)
        pts = shape_to_np(shape)

        # (x, y, w, h) = rect_to_bb(rect)
        # cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
        # cv2.putText(out, f"Face #{i + 1}", (x - 10, y - 10),
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        for (px, py) in pts:
            cv2.circle(out, (int(px), int(py)), 1, (0, 0, 255), -1)

    return out


# ----------------------------------- Main ---------------------------------- #

def main():
    ap = argparse.ArgumentParser(description="Overlay dlib 68 landmarks on a directory of images and write an MP4.")
    ap.add_argument("-p", "--shape-predictor", required=True,
                    help="Path to shape_predictor_68_face_landmarks.dat")
    ap.add_argument("-d", "--input-dir", required=True,
                    help="Directory of input images (jpg, png, bmp, tif, webp)")
    ap.add_argument("-o", "--output-video", required=True,
                    help="Path to output MP4 (e.g., out.mp4)")
    ap.add_argument("--fps", type=int, default=30, help="Frames per second for output video (default: 30)")
    ap.add_argument("--width", type=int, default=500,
                    help="Resize width before detection/annotation (aspect preserved). Default: 500")
    ap.add_argument("--size", type=str, default=None,
                    help="Force exact output FRAME size, e.g., 1280x720. If omitted, derived from first frame.")
    ap.add_argument("--save-frames", type=str, default=None,
                    help="Optional directory to save annotated frames (in addition to video).")

    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    # Init detectors
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(args.shape_predictor)

    # Enumerate images
    images = list_images(input_dir)
    if not images:
        raise ValueError(f"No images found in {input_dir}")

    # Prepare output frame directory if requested
    out_frames_dir = None
    if args.save_frames:
        out_frames_dir = Path(args.save_frames)
        out_frames_dir.mkdir(parents=True, exist_ok=True)

    # Prepare video writer (size to be determined after first annotated frame if not fixed)
    forced_size = parse_size(args.size) if args.size else None
    writer = None
    frame_size = None  # (W, H)

    # Process
    for idx, img_path in enumerate(images):
        img = cv2.imread(str(img_path))
        if img is None:
            # Skip unreadable files; keep it blunt and move on
            continue

        # Normalize size for detection consistency
        img = imutils.resize(img, width=args.width)
        annotated = annotate(img, detector, predictor)

        # Decide output size
        if writer is None:
            if forced_size is not None:
                frame_size = forced_size
            else:
                # Derive from the first annotated frame
                h, w = annotated.shape[:2]
                frame_size = (w, h)

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # Use "avc1" if your build supports H.264
            writer = cv2.VideoWriter(args.output_video, fourcc, args.fps, frame_size)

        # Letterbox to exact frame size
        framed = letterbox(annotated, frame_size[0], frame_size[1])
        writer.write(framed)

        # Optional: save image
        if out_frames_dir is not None:
            out_name = out_frames_dir / f"frame_{img_path.stem}.png"
            cv2.imwrite(str(out_name), framed)

        if (idx + 1) % 25 == 0 or (idx + 1) == len(images):
            print(f"[{idx + 1}/{len(images)}] {img_path.name}")

    if writer is not None:
        writer.release()

    print(f"Video written to: {args.output_video}")
    if out_frames_dir:
        print(f"Annotated frames saved in: {out_frames_dir}")

if __name__ == "__main__":
    main()
