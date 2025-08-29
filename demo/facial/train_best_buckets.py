###############################################################################
# Face-Landmark Sarcasm Classifier
#
# High-level overview
# -------------------
# This script trains an LSTM classifier to detect sarcasm from variable-length
# sequences of 68-point facial landmarks. The pipeline:
#   1) Loads per-clip CSVs of facial landmarks.
#   2) Converts raw (x, y) landmarks → normalized, temporally-aware features
#      (positions normalized by nose anchor + inter-ocular scale; velocities;
#      accelerations; and vector magnitudes).
#   3) Buckets sequences by length to minimize padding, and pads within a batch.
#   4) Trains an LSTM (pack_padded_sequence) with early stopping on validation
#      loss and a ReduceLROnPlateau scheduler.
#   5) Grid-searches hyper-parameters (hidden size, LSTM layers, LR, batch size).
#   6) Reports metrics (acc, precision/recall/F1, confusion matrix) for
#      Validation and Test splits; writes per-file predictions; saves best model.
#
# Contract
# --------
# - This file is the final authority: logic must not change.
# - All changes below are comments/docstrings explaining the existing behavior.
###############################################################################
import os, time, random, copy, warnings, itertools, glob, math
from pathlib import Path
from typing import List, Tuple, Optional
import shutil
import json

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import ParameterGrid

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, Sampler, BatchSampler
from torch.serialization import add_safe_globals

warnings.simplefilter("ignore", FutureWarning)
warnings.simplefilter("ignore", UserWarning)

# -----------------------------------------------------------------------------
# Repro + device
# -----------------------------------------------------------------------------
# Fixed split ratios used when constructing datasets externally (here, the code
# expects pre-made data/{train,validate,test}/... directories).
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.8, 0.1, 0.1

# Grid-search space for model & training hyperparameters. Each combination will
# be tried via itertools.product inside grid_search_experiments().
param_grid = {
    "hidden_size":   [32],
    "num_layers":    [1],
    "learning_rate": [0.0003],
    "batch_size":    [8],
}

# Device selection with preference order: Apple Silicon (MPS) → CUDA → CPU.
device = torch.device("cpu")
if torch.backends.mps.is_available():
    device = torch.device("mps");  print("[device] Using Apple Silicon MPS")
elif torch.cuda.is_available():
    device = torch.device("cuda"); print("[device] Using CUDA GPU")
else:
    print("[device] Using CPU")

# -----------------------------------------------------------------------------
# Landmarks + features
# -----------------------------------------------------------------------------
# Canonical ordering of the 68 facial landmarks. The order here drives the
# feature layout and must remain consistent across preprocessing and inference.
LANDMARK_LABELS: List[str] = [
    # Jaw 0-16
    "jaw_left_extreme","jaw_left_2","jaw_left_3","jaw_left_4",
    "jaw_left_5","jaw_left_6","jaw_left_7","jaw_left_8","jaw_tip",
    "jaw_right_8","jaw_right_7","jaw_right_6","jaw_right_5",
    "jaw_right_4","jaw_right_3","jaw_right_2","jaw_right_extreme",
    # Right brow 17-21
    "brow_right_inner","brow_right_2","brow_right_3","brow_right_4","brow_right_outer",
    # Left brow 22-26
    "brow_left_inner","brow_left_2","brow_left_3","brow_left_4","brow_left_outer",
    # Nose bridge 27-30
    "nose_bridge_1","nose_bridge_2","nose_bridge_3","nose_tip",
    # Nose base 31-35
    "nose_left_base","nose_left_2","nose_center_base","nose_right_2","nose_right_base",
    # Right eye 36-41
    "eye_right_outer","eye_right_top_1","eye_right_top_2",
    "eye_right_inner","eye_right_bottom_2","eye_right_bottom_1",
    # Left eye 42-47
    "eye_left_inner","eye_left_top_1","eye_left_top_2",
    "eye_left_outer","eye_left_bottom_2","eye_left_bottom_1",
    # Outer mouth 48-59
    "mouth_left_corner","mouth_upper_left_2","mouth_upper_left_1",
    "mouth_upper_center","mouth_upper_right_1","mouth_upper_right_2",
    "mouth_right_corner","mouth_lower_right_2","mouth_lower_right_1",
    "mouth_lower_center","mouth_lower_left_1","mouth_lower_left_2",
    # Inner mouth 60-67
    "mouth_inner_left_corner","mouth_inner_upper_left","mouth_inner_upper_center",
    "mouth_inner_upper_right","mouth_inner_right_corner","mouth_inner_lower_right",
    "mouth_inner_lower_center","mouth_inner_lower_left",
]

# Final feature order: for each landmark we keep x,y and their first and second
# temporal differences (velocity/acceleration). The legacy schema totals 408:
# 68 landmarks × (x,y) × (pos, vel, acc) = 408 columns.
FEATURE_COLUMNS: List[str] = []
for lm in LANDMARK_LABELS:
    for ax in ("x", "y"):
        FEATURE_COLUMNS.extend([f"{ax}_{lm}", f"{ax}_{lm}_vel", f"{ax}_{lm}_acc"])
N_FEATURES = len(FEATURE_COLUMNS)  # 68 landmarks × (x,y) × (pos,vel,acc) = 408

# -----------------------------------------------------------------------------
# Hyper-parameters / search space
# -----------------------------------------------------------------------------
# Training controls (common across runs in the grid search).
MAX_EPOCHS = 50
VAL_PATIENCE_DEFAULT = 5    # early-stop after N stagnant validation epochs
WEIGHT_DECAY = 5e-4
MIN_DELTA_ABS = 1e-4
MIN_DELTA_REL = 2e-3        # relative improvement threshold (~0.2%)
SCHED_FACTOR   = 0.5        # LR decay factor on plateau
SCHED_PATIENCE = 2          # how many epochs of no val-improvement before LR step
SCHED_THRESH   = 1e-3       # tiny oscillations are ignored by the scheduler

def _meaningful_improvement(curr: float, best: float) -> bool:
    """
    Returns True if 'curr' is meaningfully lower than 'best' (for loss metrics).
    Uses a hybrid absolute/relative threshold to avoid saving on trivial noise.
    """
    if not math.isfinite(best):
        return True
    min_delta = max(MIN_DELTA_ABS, MIN_DELTA_REL * max(abs(best), 1e-8))
    return (best - curr) > min_delta

# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------
class LSTMClassifier(nn.Module):
    """
    LSTM-based sequence classifier.

    - Expects padded batches of shape [B, T, N_FEATURES] + a lengths vector.
    - Uses pack_padded_sequence to avoid computing over pad tokens.
    - Classification is done via the last hidden state (h_n) → Linear → logits.
    """
    def __init__(self, input_size, hidden_size, num_layers, num_classes=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x_padded: torch.Tensor,
                      lengths:  torch.Tensor):
        # Pack padded sequences so the LSTM ignores right-side padding.
        # Returns only the final hidden state per sequence for classification.
        packed = nn.utils.rnn.pack_padded_sequence(
            x_padded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (h_n, _) = self.lstm(packed)
        return self.fc(h_n[-1])

# ─────────────────────────────────────────────────── Feature engineering ──
def _ensure_landmark_col(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalizes the name/type of the landmark column.

    - If 'landmark' already exists, passes through.
    - Else if 'label' exists, renames to 'landmark'.
    - If landmarks are numeric indices, maps them to LANDMARK_LABELS.
    """
    if "landmark" in df.columns:
        return df
    df = df.rename(columns={"label": "landmark"})
    if np.issubdtype(df["landmark"].dtype, np.number):
        df["landmark"] = df["landmark"].astype(int).apply(
            lambda i: LANDMARK_LABELS[i] if 0 <= i < 68 else f"unknown_{i}"
        )
    return df


def compute_face_features_v2(
    df_raw: pd.DataFrame,
    *,
    landmark_labels: List[str] = None,
    anchor_label: str = "nose_center_base",
    left_eye_label: str = "eye_left_outer",
    right_eye_label: str = "eye_right_outer",
    # Smoothing controls
    use_savgol: bool = True,
    savgol_window: int = 7,
    savgol_polyorder: int = 2,
    # Optional global schema override (otherwise derived from labels)
    feature_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Convert raw landmark CSV → normalized wide frame with position, velocity,
    acceleration, and per-landmark magnitudes; fixed schema; no fragmentation.

    Pipeline:
      1) Tidy & interpolate (by frame)
      2) Wide pivot: x_<label>, y_<label>
      3) Normalize: subtract anchor (nose_center_base), divide by inter-ocular distance
      4) Optional smoothing (Savitzky-Golay or rolling mean fallback)
      5) Velocity/acceleration via first/second difference
      6) Magnitudes: speed_<label> = ||v||, accel_<label> = ||a||
      7) One-shot concat → interpolate/bfill/ffill → reindex to fixed schema

    Parameters
    ----------
    df_raw : DataFrame with columns: ['frame_id' or 'frame', 'landmark', 'x', 'y'].
             'landmark' may be int indices (0..L-1) or string labels.
    landmark_labels : List[str], ordering used for schema. Defaults to LANDMARK_LABELS global.
    anchor_label : str, translation anchor (e.g., 'nose_center_base').
    left_eye_label, right_eye_label : str, used to compute scale (inter-ocular distance).
    use_savgol, savgol_window, savgol_polyorder : smoothing controls (pre-diff).
    feature_columns : explicit column order. If None, derived from labels.

    Returns
    -------
    DataFrame with columns:
        frame,
        x_<label>, y_<label>,
        x_<label>_vel, y_<label>_vel,
        x_<label>_acc, y_<label>_acc,
        speed_<label>, accel_<label>
    """
    if landmark_labels is None:
        try:
            landmark_labels = LANDMARK_LABELS
        except NameError:
            raise ValueError("Provide landmark_labels or define LANDMARK_LABELS globally.")

    # ───────────────────────────── helpers ──────────────────────────────
    def _normalize_landmark_column(df: pd.DataFrame) -> pd.DataFrame:
        """Map int-coded landmark indices → provided labels, if needed."""
        if "landmark" not in df.columns:
            raise ValueError("df_raw must include a 'landmark' column.")
        ser = df["landmark"]
        # Try to coerce numerics to labels
        if pd.api.types.is_integer_dtype(ser) or pd.api.types.is_float_dtype(ser):
            s_int = ser.astype(int)
            if (s_int >= 0).all() and (s_int < len(landmark_labels)).all():
                df = df.copy()
                df["landmark"] = s_int.map(lambda i: landmark_labels[i])
        return df

    def _build_feature_columns(labels: List[str]) -> List[str]:
        """
        Constructs a canonical feature layout:
          [all x_*, all y_*, all x_*_vel, all y_*_vel, all x_*_acc, all y_*_acc,
           all speed_*, all accel_*]
        """
        cols = []
        # base
        for k in ("x", "y"):
            cols.extend([f"{k}_{lb}" for lb in labels])
        # vel
        for k in ("x", "y"):
            cols.extend([f"{k}_{lb}_vel" for lb in labels])
        # acc
        for k in ("x", "y"):
            cols.extend([f"{k}_{lb}_acc" for lb in labels])
        # magnitudes
        cols.extend([f"speed_{lb}" for lb in labels])
        cols.extend([f"accel_{lb}" for lb in labels])
        return cols

    def _savgol_or_rolling(df: pd.DataFrame) -> pd.DataFrame:
        """Apply Savitzky-Golay if available/valid; else centered rolling mean."""
        n = len(df)
        if n < 3:
            return df  # too short to smooth meaningfully
        try:
            from scipy.signal import savgol_filter  # type: ignore
            # enforce valid odd window <= n and > polyorder
            min_odd = (savgol_polyorder + 1) if ((savgol_polyorder + 1) % 2 == 1) else (savgol_polyorder + 2)
            w = savgol_window
            w = min(w, n if n % 2 == 1 else n - 1)
            if w < min_odd:
                w = min_odd if min_odd <= (n if n % 2 == 1 else n - 1) else None
            if w is not None and w > savgol_polyorder and w % 2 == 1:
                arr = savgol_filter(df.to_numpy(), window_length=w, polyorder=savgol_polyorder,
                                    axis=0, mode="interp")
                return pd.DataFrame(arr, index=df.index, columns=df.columns)
        except Exception:
            pass
        # Fallback: centered rolling mean with odd window (clip to n)
        w = min(5, n)  # small default if SavGol not used
        if w % 2 == 0:
            w = max(3, w - 1)
        return df.rolling(window=w, center=True, min_periods=1).mean()

    def _safe_cols(wide: pd.DataFrame, base: str) -> pd.Series:
        """Fetch a required column, raising a helpful error if missing."""
        if base not in wide.columns:
            raise KeyError(f"Missing required column '{base}' in wide matrix.")
        return wide[base]

    # ─── tidy raw → interpolate missing frames ──────────────────────────
    # Normalizes column names, sorts by frame, linearly interpolates gaps,
    # and retains a clean integer-like index for subsequent pivoting.
    df = (
        df_raw.rename(columns={"frame_id": "frame"})
        .pipe(_normalize_landmark_column)
        .sort_values("frame")
        .reset_index(drop=True)
        .set_index("frame")
        .interpolate("linear")
        .reset_index()
    )

    # ─── wide format: x_<label>, y_<label> ──────────────────────────────
    # Pivot per-frame 2D coordinates to a single-row-wide matrix.
    wide = df.pivot_table(index="frame", columns="landmark", values=["x", "y"])
    wide.columns = [f"{a}_{b}" for (a, b) in wide.columns]  # flatten MultiIndex

    # ─── anchor & scale (inter-ocular distance) ─────────────────────────
    # Anchor removes global translation (center at anchor landmark).
    ax = _safe_cols(wide, f"x_{anchor_label}")
    ay = _safe_cols(wide, f"y_{anchor_label}")

    # Primary eye pair; if absent, fall back to inner eye corners.
    try:
        lx = _safe_cols(wide, f"x_{left_eye_label}")
        ly = _safe_cols(wide, f"y_{left_eye_label}")
        rx = _safe_cols(wide, f"x_{right_eye_label}")
        ry = _safe_cols(wide, f"y_{right_eye_label}")
    except KeyError:
        lx = _safe_cols(wide, "x_eye_left_inner")
        ly = _safe_cols(wide, "y_eye_left_inner")
        rx = _safe_cols(wide, "x_eye_right_inner")
        ry = _safe_cols(wide, "y_eye_right_inner")

    # Scale removes per-frame size variance via inter-ocular distance.
    scale = np.sqrt((lx - rx) ** 2 + (ly - ry) ** 2)
    # Stabilize/repair scale (avoid divide-by-zero and short streak anomalies).
    scale = scale.replace(0, np.nan).interpolate("linear").bfill().ffill().fillna(scale.median() or 1.0)

    # ─── normalize positions by (anchor, scale) ─────────────────────────
    # Vectorized per-column (x and y blocks) normalization.
    xcols = [c for c in wide.columns if c.startswith("x_")]
    ycols = [c for c in wide.columns if c.startswith("y_")]

    # Broadcast-subtract center, then divide by per-frame scale.
    pos_x = wide[xcols].sub(ax, axis=0).div(scale, axis=0)
    pos_y = wide[ycols].sub(ay, axis=0).div(scale, axis=0)
    pos = pd.concat([pos_x, pos_y], axis=1)  # one-shot concat avoids fragmentation

    # ─── optional smoothing before differencing ─────────────────────────
    # Smoothing reduces numerical noise prior to finite-differencing.
    if use_savgol:
        pos = _savgol_or_rolling(pos)

    # ─── velocity & acceleration (vectorized) ───────────────────────────
    # First and second temporal differences per column; fill initial NaNs with 0.
    vel = pos.diff().fillna(0)
    vel.columns = [f"{c}_vel" for c in pos.columns]

    acc = vel.diff().fillna(0)
    acc.columns = [f"{c}_acc" for c in pos.columns]

    # ─── per-landmark magnitudes: speed & accel ─────────────────────────
    # Derived scalar magnitudes for additional motion cues; 0 if a component is missing.
    speed = pd.DataFrame(index=pos.index)
    accel_mag = pd.DataFrame(index=pos.index)
    for lb in landmark_labels:
        xv, yv = f"x_{lb}_vel", f"y_{lb}_vel"
        xa, ya = f"x_{lb}_acc", f"y_{lb}_acc"
        if xv in vel.columns and yv in vel.columns:
            speed[f"speed_{lb}"] = np.sqrt(vel[xv] ** 2 + vel[yv] ** 2)
        else:
            speed[f"speed_{lb}"] = 0.0
        if xa in acc.columns and ya in acc.columns:
            accel_mag[f"accel_{lb}"] = np.sqrt(acc[xa] ** 2 + acc[ya] ** 2)
        else:
            accel_mag[f"accel_{lb}"] = 0.0

    # ─── one-shot concat → polish → fixed schema ────────────────────────
    # Single concat keeps the frame compact (prevents pandas fragmentation).
    full = pd.concat([pos, vel, acc, speed, accel_mag], axis=1)
    full = full.interpolate("linear").bfill().ffill()

    if feature_columns is None:
        # If not enforcing the legacy 408-column schema, derive it from labels.
        feature_columns = _build_feature_columns(landmark_labels)

    # Ensure identical shape/order across clips; fill any absent features with 0.
    full = full.reindex(columns=feature_columns, fill_value=0)

    # Keep 'frame' as a column for downstream joins/debugging.
    return full.reset_index()  # 'frame' comes from the index


def compute_face_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Thin wrapper around compute_face_features_v2 that:
      - Normalizes the 'landmark' column name/type first, and
      - Enforces the legacy FEATURE_COLUMNS schema (shape T × 408).
    """
    # Preserve prior compatibility: allow 'label'→'landmark' mapping first.
    df_raw = _ensure_landmark_col(df_raw)
    return compute_face_features_v2(
        df_raw,
        landmark_labels=LANDMARK_LABELS,
        anchor_label="nose_center_base",
        left_eye_label="eye_left_outer",
        right_eye_label="eye_right_outer",
        use_savgol=True,
        savgol_window=7,
        savgol_polyorder=2,
        feature_columns=FEATURE_COLUMNS,  # keep the legacy (T, 408) shape
    )

# ─────────────────────────────────────────────── Dataset & Bucketing glue ─
class FaceSeqDataset(Dataset):
    """
    Minimal dataset wrapper holding precomputed sequences and integer labels.

    - sequences: List of numpy arrays [Ti, N_FEATURES] (variable-length).
    - labels   : List[int] with class ids (0 = normal, 1 = sarcasm).
    """
    def __init__(self, sequences: List[np.ndarray], labels: List[int]):
        self.seqs  = sequences
        self.labels = labels
        # Cache lengths to avoid recomputing in samplers/collate.
        self.lengths = [seq.shape[0] for seq in sequences]

    def __len__(self) -> int:  return len(self.seqs)

    def __getitem__(self, idx: int):
        return self.seqs[idx], self.labels[idx], self.lengths[idx]


def pad_collate(batch):
    """
    Collate fn for variable-length sequences:
    - Pads to the longest sequence in the batch.
    - Returns (padded_tensor [B, T*, F], labels [B], lengths [B]).
    """
    seqs, labels, lengths = zip(*batch)
    max_len = max(lengths)
    padded = torch.zeros(len(seqs), max_len, N_FEATURES, dtype=torch.float32)
    for i, seq in enumerate(seqs):
        padded[i, :seq.shape[0]] = torch.from_numpy(seq)
    return (padded.to(device),
            torch.tensor(labels, dtype=torch.long, device=device),
            torch.tensor(lengths, dtype=torch.long, device=device))


class BucketBatchSampler(BatchSampler):
    """
    Length-aware batch sampler.

    Groups examples into local buckets of similar lengths, then yields mini-batches
    within each bucket. This reduces the amount of right-padding and speeds up
    RNN training by minimizing wasted computation on pad tokens.
    """
    def __init__(self, lengths: List[int], batch_size: int,
                 shuffle: bool = True, bucket_size: int = 100):
        self.batch_size = batch_size
        self.shuffle    = shuffle
        self.indices    = list(range(len(lengths)))
        self.lengths    = lengths
        self.bucket_size = bucket_size

    def __iter__(self):
        if self.shuffle:
            random.shuffle(self.indices)

        for i in range(0, len(self.indices), self.bucket_size):
            bucket = self.indices[i:i+self.bucket_size]
            # Sort within the local bucket by sequence length (ascending).
            bucket.sort(key=lambda idx: self.lengths[idx])
            # Chunk into mini-batches of similar lengths.
            for j in range(0, len(bucket), self.batch_size):
                yield bucket[j:j+self.batch_size]

    def __len__(self):
        # Conservative upper bound (number of mini-batches).
        return (len(self.indices) + self.batch_size - 1) // self.batch_size


def make_dataloader(seqs, labels, batch_size, shuffle=True):
    """
    Helper to build a DataLoader with the bucketed sampler and pad_collate.
    """
    ds = FaceSeqDataset(seqs, labels)
    sampler = BucketBatchSampler(ds.lengths, batch_size, shuffle=shuffle)
    return DataLoader(ds, batch_sampler=sampler, collate_fn=pad_collate)

# ───────────────────────────────────────────── Helpers for CSV handling ──
def split_data_files_per_2_class(files, ratio):
    """
    Shuffles and splits a list of file paths into 2 partitions (val/test-style).
    Returns (first_slice, remaining_slice) according to 'ratio'.
    """
    random.shuffle(files)
    total     = len(files)
    val_end = int(ratio * total)
    return files[:val_end], files[val_end:]

def split_data_files_per_3_class(files, train_ratio, val_ratio, test_ratio):
    """
    Shuffles and splits a list of file paths into train / val / test partitions,
    using absolute counts induced by the provided ratios.
    """
    random.shuffle(files)
    total     = len(files)
    train_end = int(train_ratio * total)
    val_end   = train_end + int(val_ratio * total)
    return files[:train_end], files[train_end:val_end], files[val_end:]


def make_label_pairs(file_list, label):
    """Pairs each path with a fixed integer label → [(path, label), ...]."""
    return [(f, label) for f in file_list]


def sequences_from_files(file_paths: List[Path], labels: List[int],
                         scaler: StandardScaler = None
                         ) -> Tuple[List[np.ndarray], List[int]]:
    """
    Loads CSVs, computes engineered features, optionally standardizes them,
    and returns a list of variable-length numpy arrays with their labels.
    """
    seqs, lbls = [], []
    for fp, lbl in zip(file_paths, labels):
        df = compute_face_features(pd.read_csv(fp))
        feats = df.drop(columns=["frame"]).values
        if scaler is not None:
            feats = scaler.transform(feats)
        seqs.append(feats.astype(np.float32))
        lbls.append(lbl)
    return seqs, lbls

# ─────────────────────────────────────────────────── Inference helpers ──
def predict_csv(model: nn.Module, scaler: StandardScaler,
                csv_path: str) -> Tuple[str, float]:
    """
    Convenience method to run a saved model/scaler over a single CSV file.
    Returns (predicted_label_str, predicted_probability_of_that_label).
    """
    if not Path(csv_path).exists():
        print(f"Missing {csv_path}");  return None, 0.0
    df  = compute_face_features(pd.read_csv(csv_path))
    feats = scaler.transform(df.drop(columns=["frame"]))
    seq   = feats.astype(np.float32)
    lens  = torch.tensor([seq.shape[0]], dtype=torch.long, device=device)
    seq_t = torch.from_numpy(seq).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(seq_t, lens), dim=1).squeeze()
    pred = int(probs.argmax())
    return ("normal" if pred == 0 else "sarcasm", probs[pred].item())

# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------
def train_model(model: nn.Module,
                train_dl: DataLoader,
                val_dl: DataLoader,
                batch_size: int,
                learning_rate: float,
                num_epochs: int,
                checkpoint_path: str,
                scaler_to_save: StandardScaler,
                val_patience: int = VAL_PATIENCE_DEFAULT):
    """
    Core training loop.

    - Optimizer: AdamW with weight decay.
    - LR scheduler: ReduceLROnPlateau on validation loss.
    - Early stopping: patience on meaningful validation improvements only.
    - Best checkpoint is saved whenever validation loss improves beyond a
      combined abs/relative threshold to avoid saving on noise.
    - After training, reloads the best checkpoint into 'model'.
    """
    loss_fn  = nn.CrossEntropyLoss()
    opt      = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode='min', factor=SCHED_FACTOR, patience=SCHED_PATIENCE, threshold=SCHED_THRESH
    )

    best_val = float("inf")
    wait = 0
    train_losses, val_losses = [], []

    for epoch in range(1, num_epochs + 1):
        # Train epoch
        model.train()
        running = 0.0
        for xb, yb, ln in train_dl:
            # Forward pass (labels already on device from collate).
            logits = model(xb, ln)
            loss   = loss_fn(logits, yb)
            loss.backward()
            # Gradient clipping for stability on small batches.
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            running += loss.item()
        tr_avg = running / max(1, len(train_dl))
        train_losses.append(tr_avg)

        # Validation epoch
        model.eval()
        vtotal = 0.0
        with torch.no_grad():
            for xb, yb, ln in val_dl:
                vtotal += loss_fn(model(xb, ln), yb).item()
        val_avg = vtotal / max(1, len(val_dl))
        val_losses.append(val_avg)

        # Step LR on validation loss (generalization signal).
        scheduler.step(val_avg)
        lr_now = opt.param_groups[0]["lr"]
        print(f"Epoch {epoch:02d}/{num_epochs}  train={tr_avg:.4f}  val={val_avg:.4f}  lr={lr_now:.2e}")

        # Save if validation meaningfully improved (avoids noise-triggered saves).
        if _meaningful_improvement(val_avg, best_val):
            best_val = val_avg
            wait = 0
            ckpt = {
                "model_state_dict": model.state_dict(),
                "input_size": N_FEATURES,
                "hidden_size": model.lstm.hidden_size,
                "num_layers": model.lstm.num_layers,
                "num_classes": 2,
                "batch_size": batch_size,
                "scaler": scaler_to_save,
                "feature_columns": FEATURE_COLUMNS,
            }
            torch.save(ckpt, checkpoint_path)
        else:
            wait += 1

        if wait >= val_patience:
            print(f"Early stopping (no val improvement for {val_patience} epochs).")
            break

    # Reload best (ensures the returned model reflects the best checkpoint).
    reloaded = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(reloaded["model_state_dict"])
    return train_losses, val_losses

# ─────────────────────────────────────────┐
#  Training driver  —  one hyper-param set │
# ─────────────────────────────────────────┘
def evaluate_and_report(model, data_loader, split_name):
    """
    Evaluate a model on a DataLoader and print a compact report.
    Returns a dict with scalar metrics and arrays.

    Metrics reported:
      - Accuracy
      - Precision/Recall/F1 (binary, pos_label=1 → Sarcasm)
      - Macro F1 (class-balanced)
      - Confusion matrix (rows=true, cols=pred)
    """
    model.eval()
    y_true, y_pred, y_prob = [], [], []
    with torch.no_grad():
        for xb, yb, ln in data_loader:
            logits = model(xb, ln)
            probs  = torch.softmax(logits, dim=1)
            y_true.append(yb.cpu().numpy())
            y_pred.append(probs.argmax(1).cpu().numpy())
            y_prob.append(probs[:, 1].cpu().numpy())  # P(class=1 → Sarcasm)

    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)
    y_prob = np.concatenate(y_prob)

    acc = accuracy_score(y_true, y_pred)

    # Binary: positive class = Sarcasm (1)
    p_bin, r_bin, f1_bin, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    # Macro averages (treat classes equally, useful when imbalanced)
    _, _, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    print(f"\n>> {split_name} metrics:")
    print(f"   Accuracy          : {acc:.3f}")
    print(f"   Precision (pos=1) : {p_bin:.3f}")
    print(f"   Recall    (pos=1) : {r_bin:.3f}")
    print(f"   F1        (pos=1) : {f1_bin:.3f}")
    print(f"   Macro F1          : {f1_macro:.3f}")
    print("   Confusion Matrix [rows=true, cols=pred] (0=Normal, 1=Sarcasm):")
    print(cm)
    print("\n" + classification_report(
        y_true, y_pred, target_names=["Normal (0)", "Sarcasm (1)"], digits=3))

    return {
        "acc": acc,
        "precision": p_bin,
        "recall": r_bin,
        "f1": f1_bin,
        "f1_macro": f1_macro,
        "cm": cm,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }

def train_with_params(data_root, hparams,
                      train_pairs, val_pairs, test_pairs, count):
    """
    Runs a single training/evaluation job for one hyperparameter configuration.

    Steps:
      1) Fit a StandardScaler on concatenated training frames (feature-wise).
      2) Materialize sequences for train/val/test via compute_face_features + scaler.
      3) Build length-bucketed DataLoaders with pad_collate.
      4) Instantiate LSTMClassifier (hidden_size, num_layers from hparams).
      5) Train with early stopping on validation loss; save best checkpoint.
      6) Evaluate on Validation and Test; print per-file predictions for Test.
      7) Return a metrics summary and checkpoint name for the grid runner.
    """
    bs = hparams["batch_size"]

    # ─── Fit scaler on training data ───────────────────────────────────────
    # The scaler is per-frame feature standardization (mean/var) across all
    # frames from all training clips; applied identically to val/test.
    all_train_feats = []
    for csv_path, _ in train_pairs:
        df = compute_face_features(pd.read_csv(csv_path))
        all_train_feats.append(df.drop(columns=["frame"]).values)
    scaler = StandardScaler().fit(np.vstack(all_train_feats))

    # ─── Build (seq,label) buffers ─────────────────────────────────────────
    tr_seqs, tr_lbls = sequences_from_files(
        [p for p,_ in train_pairs], [l for _,l in train_pairs], scaler)
    va_seqs, va_lbls = sequences_from_files(
        [p for p,_ in val_pairs],   [l for _,l in val_pairs],   scaler)
    te_seqs, te_lbls = sequences_from_files(
        [p for p,_ in test_pairs],  [l for _,l in test_pairs],  scaler)

    train_dl = make_dataloader(tr_seqs, tr_lbls, bs, shuffle=True)
    val_dl   = make_dataloader(va_seqs, va_lbls, bs, shuffle=False)
    test_dl  = make_dataloader(te_seqs, te_lbls, bs, shuffle=False)

    # ─── Model ────────────────────────────────────────────────────────────
    model = LSTMClassifier(
        input_size=N_FEATURES,
        hidden_size=hparams["hidden_size"],
        num_layers=hparams["num_layers"]
    ).to(device)

    # Encode hparams into the checkpoint name for easy provenance.
    ckpt_name = (f"{count}_best_h{hparams['hidden_size']}_"
                 f"L{hparams['num_layers']}_"
                 f"lr{hparams['learning_rate']}_"
                 f"bs{bs}.pth")

    # ─── Train (w/ early-stop on val-loss) ─────────────────────────────────
    train_model(
        model, train_dl, val_dl,
        batch_size=bs,
        learning_rate=hparams["learning_rate"],
        num_epochs=MAX_EPOCHS,
        checkpoint_path=ckpt_name,
        scaler_to_save=scaler
    )

    # ─── Test accuracy (quick scalar) ─────────────────────────────────────
    model.eval(); preds, gold = [], []
    with torch.no_grad():
        for xb, yb, ln in test_dl:
            # Forward handles device; keep accumulations on CPU
            preds.append(model(xb, ln).argmax(1).cpu())
            gold.append(yb.cpu())
    test_acc = accuracy_score(torch.cat(gold), torch.cat(preds))
    print(f"\n>> Test accuracy: {test_acc:.3f}")

    # ─── Validation & Test metrics (full report) ─────────────────────────
    val_metrics  = evaluate_and_report(model, val_dl,  "Validation")
    test_metrics = evaluate_and_report(model, test_dl, "Test")

    # ─── Per-file predictions (human-auditable outputs) ───────────────────
    print(">> Per-file predictions:")
    for csv_path, lbl in test_pairs:
        pred, conf = predict_csv(model, scaler, csv_path)
        print(f"  {os.path.basename(csv_path):40s} "
              f"→ pred={pred:7s}  conf={conf:0.3f}  "
              f"(true={'Sarcasm' if lbl else 'Normal'})")

    # Return a tidy summary so the grid runner can log it
    return {
        "model": model,
        "ckpt_name": ckpt_name,
        "val":  val_metrics,
        "test": test_metrics,
    }

# ─────────────────────────────────────────┐
#  Grid-search across *all* param combos   │
# ─────────────────────────────────────────┘
def grid_search_experiments(data_root="data"):
    """
    Outer driver that:
      - Enumerates all hyperparameter combinations in 'param_grid'.
      - Loads data file lists from data_root/{train,validate,test}/{class}/*.csv
      - Randomizes file order (avoid class-order bias).
      - Trains/evaluates for each combination (train_with_params).
      - Tracks and reports best-performing checkpoint on Test accuracy.
      - Persists the validation/test file lists used per run to <ckpt>.txt.
    """
    keys = list(param_grid)

    cnt = 1
    best_acc = 0.0
    best_model = ""

    # Collect pre-split file paths from an on-disk directory layout.
    train_sarcasm_files = glob.glob(os.path.join(data_root, "train", "sarcasm", "*.csv"))
    train_normal_files  = glob.glob(os.path.join(data_root, "train", "normal",  "*.csv"))
    validate_sarcasm_files = glob.glob(os.path.join(data_root, "validate", "sarcasm", "*.csv"))
    validate_normal_files  = glob.glob(os.path.join(data_root, "validate", "normal",  "*.csv"))
    test_sarcasm_files = glob.glob(os.path.join(data_root, "test", "sarcasm", "*.csv"))
    test_normal_files  = glob.glob(os.path.join(data_root, "test", "normal",  "*.csv"))

    for values in itertools.product(*param_grid.values()):
        print("\n" + "="*80)
        hparams = dict(zip(keys, values))
        header  = ", ".join(f"{k}={v}" for k, v in hparams.items())
        print(f">>> Gathering CSV files and splitting — {header}")
        print("="*80)

        # Build {csv,label} collections per split.
        train_pairs = make_label_pairs(train_sarcasm_files, 1) + make_label_pairs(train_normal_files, 0)
        val_pairs   = make_label_pairs(validate_sarcasm_files,   1) + make_label_pairs(validate_normal_files,   0)
        test_pairs  = make_label_pairs(test_sarcasm_files,  1) + make_label_pairs(test_normal_files,  0)

        # Shuffle to avoid class ordering bias within each split.
        for lst in (train_pairs, val_pairs, test_pairs):
            random.shuffle(lst)

        # Print val / test files for transparency/repro (train files are numerous).
        # print("\nTrain files:")
        # for p, _ in train_pairs:
        #     print("  •", os.path.basename(p))
        print("\nValidation files:")
        for p, _ in val_pairs:
            print("  •", os.path.basename(p))
        print("\nTest files:")
        for p, _ in test_pairs:
            print("  •", os.path.basename(p))
        print()

        # Train with current hyper-params
        results = train_with_params(data_root, hparams, train_pairs, val_pairs, test_pairs, cnt)

        # Persist the Validation and Test file lists used in this run.
        with open(f"{results['ckpt_name']}.txt", "w") as f:
            f.write("Validation files:\n")
            for p, _ in val_pairs:
                f.write(f"  • {os.path.basename(p)}\n")
            f.write("\nTest files:\n")
            for p, _ in test_pairs:
                f.write(f"  • {os.path.basename(p)}\n")

        # Track the best checkpoint by Test accuracy.
        if best_acc < results["test"]["acc"]:
            best_acc = results["test"]["acc"]
            best_model = results["ckpt_name"]

        # Human-readable flag when a run exceeds a useful quality bar (0.75).
        if results["test"]["acc"] > 0.75:
            over_75_percent = True
            print("Found a configuration with >75% test accuracy:")
            print("  ", header)
            print("  ", results["test"])
            print()

    # After all runs, copy the best checkpoint with a _BEST suffix that
    # includes its test accuracy for quick identification.
    if len(best_model) > 0:
        print("Best model found:")
        print("  ", best_model)
        shutil.copy(best_model, f"{best_model}_{best_acc}_BEST")
        

# ──────────────────────────────────────────────────────────── Main entry ──
if __name__ == "__main__":
    # Seed everything we touch here (Python, NumPy, Torch) for reproducibility
    # of data shuffling, bucket ordering, and initial weights.
    random.seed(47); np.random.seed(47); torch.manual_seed(47)
    # Assumes a folder structure: data/{train,validate,test}/{normal,sarcasm}/*.csv
    grid_search_experiments(data_root="data")
