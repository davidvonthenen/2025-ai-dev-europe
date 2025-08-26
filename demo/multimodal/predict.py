#!/usr/bin/env python3
"""
Multimodal Sarcasm Inference (Landmarks + Acoustics) with Fusion

This script:
  1) Loads the *landmark* checkpoint EXACTLY the same way as in your inference script.
  2) Loads the *acoustic* checkpoint EXACTLY the same way as in your inference script.
  3) Uses the EXACT landmark evaluation function.
  4) Uses the EXACT acoustic evaluation function.
  5) Finds the intersection of test CSVs that exist for BOTH modalities.
  6) Evaluates each modality on the paired test split, and
  7) Fuses per-file probabilities using methods: avg, logit, product, noisyor, max, entropy, learned.

Directory layout for each modality is expected as:
    <landmark_root>/test/{sarcasm,normal}/*.csv
    <acoustic_root>/test/{sarcasm,normal}/*.csv

Default checkpoint filenames:
    landmark_3_best_h32_L1_lr0.0003_bs8.pth
    acoustic_5_best_h128_L1_lr0.001_bs32.pth

Usage:
    python fused_infer.py \
        --landmark-ckpt landmark_3_best_h32_L1_lr0.0003_bs8.pth \
        --acoustic-ckpt acoustic_5_best_h128_L1_lr0.001_bs32.pth \
        --landmark-root data \
        --acoustic-root data \
        --rules avg,logit,product,noisyor,max,entropy,learned \
        --w-landmark 1.0 --w-acoustic 1.0 \
        --bias 0.0 \
        --threshold 0.5

Notes
-----
- Positive class is Sarcasm=1 across both modalities.
- The "learned" fusion trains a tiny logistic regression stacker over (p_landmark, p_acoustic).
  With weights, we train/infer on scaled inputs [wL*pL, wA*pA] so the learned model reflects importance.
- New CLI flags:
    --w-landmark  : non-negative weight for landmark probability (default 1.0)
    --w-acoustic  : non-negative weight for acoustic probability (default 1.0)
    --bias        : optional bias term added in the weighted logit-sum rule (default 0.0)
"""

# =============================================================================
# Imports
# - Torch, sklearn, numpy/pandas for ML/runtime
# - We keep imports identical to training to guarantee bitwise-consistent I/O
# =============================================================================
import os
import glob
import math
import random
import warnings
import argparse
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

import torch
from torch import nn
import torch.nn.functional as Fnn
from torch.utils.data import Dataset, DataLoader, BatchSampler
from torch.serialization import add_safe_globals

warnings.simplefilter("ignore", FutureWarning)
warnings.simplefilter("ignore", UserWarning)

# -----------------------------------------------------------------------------
# Device (shared)
# -----------------------------------------------------------------------------
# Select runtime device. Priority: MPS (Apple), then CUDA, then CPU.
# This matches training to minimize numerical drift.
device = torch.device("cpu")
if torch.backends.mps.is_available():
    device = torch.device("mps");  print("[device] Using Apple Silicon MPS")
elif torch.cuda.is_available():
    device = torch.device("cuda"); print("[device] Using CUDA GPU")
else:
    print("[device] Using CPU")

# -----------------------------------------------------------------------------
# Landmarks & feature schema
# -----------------------------------------------------------------------------
# Canonical list of 68 dlib-style facial landmark names (left→right semantics).
# These names are used to (a) normalize positions around an anchor and (b) build
# a stable feature schema for inference identical to what training used.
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

def _build_legacy_feature_columns(labels: List[str]) -> List[str]:
    """
    Build the legacy wide feature schema:
      [x_*, y_*, x_*_vel, y_*_vel, x_*_acc, y_*_acc] over all 68 landmarks.
    Velocity/acceleration are first differences over time; no magnitudes.
    """
    cols = []
    for k in ("x","y"):
        cols.extend([f"{k}_{lb}" for lb in labels])
    for k in ("x","y"):
        cols.extend([f"{k}_{lb}_vel" for lb in labels])
    for k in ("x","y"):
        cols.extend([f"{k}_{lb}_acc" for lb in labels])
    return cols

# Will be overwritten by checkpoint; initialized to legacy default for safety.
# N_FEATURES informs padding/pack ops. It must match the checkpoint schema.
FEATURE_COLUMNS: List[str] = _build_legacy_feature_columns(LANDMARK_LABELS)
N_FEATURES: int = len(FEATURE_COLUMNS)

# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------
class LSTMClassifier(nn.Module):
    """
    Minimal LSTM classifier used for landmarks:
      - Packs variable-length sequences (bucketed + pack_padded_sequence).
      - Returns logits for num_classes (binary by default).
    """
    def __init__(self, input_size, hidden_size, num_layers, num_classes=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc   = nn.Linear(hidden_size, num_classes)

    def forward(self, x_padded: torch.Tensor, lengths: torch.Tensor):
        # Pack to avoid computing over padded timesteps
        packed = nn.utils.rnn.pack_padded_sequence(
            x_padded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (h_n, _) = self.lstm(packed)   # h_n[last layer] encodes the sequence
        return self.fc(h_n[-1])           # project final hidden to class logits

# -----------------------------------------------------------------------------
# Feature engineering (same as training; wrapper preserves legacy schema)
# -----------------------------------------------------------------------------
def _ensure_landmark_col(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize the identifying column to 'landmark' (by name or int index).
    Allows old files with 'label' or numeric 0..67 indices.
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
    use_savgol: bool = True,
    savgol_window: int = 7,
    savgol_polyorder: int = 2,
    feature_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Raw landmark long-DF -> normalized wide frame with position, velocity,
    acceleration; reindexed to a fixed schema (feature_columns).

    Pipeline (mirrors training):
      1) Ensure 'landmark' names; sort by 'frame'; time-interpolate missing frames.
      2) Pivot to wide [x_<lm>, y_<lm>].
      3) Anchor-normalize positions against a nose-based origin and scale by
         inter-ocular distance (robust to head distance).
      4) Optional smoothing (Savitzky-Golay with safe fallback to rolling mean).
      5) Compute per-frame velocity/acceleration via first differences.
      6) Reindex to checkpoint's exact feature schema; fill missing with 0.
    """
    if landmark_labels is None:
        landmark_labels = LANDMARK_LABELS

    def _normalize_landmark_column(df: pd.DataFrame) -> pd.DataFrame:
        # Convert numeric landmark indices → names when valid
        if "landmark" not in df.columns:
            raise ValueError("df_raw must include a 'landmark' or 'label' column.")
        ser = df["landmark"]
        if pd.api.types.is_integer_dtype(ser) or pd.api.types.is_float_dtype(ser):
            s_int = ser.astype(int)
            if (s_int >= 0).all() and (s_int < len(landmark_labels)).all():
                df = df.copy()
                df["landmark"] = s_int.map(lambda i: landmark_labels[i])
        return df

    def _savgol_or_rolling(df: pd.DataFrame) -> pd.DataFrame:
        # Smooth positions to reduce derivative noise; fallback to centered rolling
        n = len(df)
        if n < 3:
            return df
        try:
            from scipy.signal import savgol_filter  # type: ignore
            # Ensure an admissible odd window >= polyorder+1 and <= sequence length
            min_odd = (savgol_polyorder + 1) if ((savgol_polyorder + 1) % 2 == 1) else (savgol_polyorder + 2)
            w = min(savgol_window, n if n % 2 == 1 else n - 1)
            if w < min_odd:
                w = min_odd if min_odd <= (n if n % 2 == 1 else n - 1) else None
            if w is not None and w > savgol_polyorder and w % 2 == 1:
                arr = savgol_filter(df.to_numpy(), window_length=w, polyorder=savgol_polyorder,
                                    axis=0, mode="interp")
                return pd.DataFrame(arr, index=df.index, columns=df.columns)
        except Exception:
            pass
        # Fallback: small centered rolling mean with min_periods=1
        w = min(5, n)
        if w % 2 == 0:
            w = max(3, w - 1)
        return df.rolling(window=w, center=True, min_periods=1).mean()

    def _safe_cols(wide: pd.DataFrame, base: str) -> pd.Series:
        # Helpful guard to produce actionable errors when a landmark is missing
        if base not in wide.columns:
            raise KeyError(f"Missing required column '{base}' in wide matrix.")
        return wide[base]

    # --- Normalize structure, interpolate over frame gaps, pivot to wide ---
    df = (
        df_raw.rename(columns={"frame_id": "frame"})
        .pipe(_normalize_landmark_column)
        .sort_values("frame")
        .reset_index(drop=True)
        .set_index("frame")
        .interpolate("linear")
        .reset_index()
    )
    wide = df.pivot_table(index="frame", columns="landmark", values=["x", "y"])
    wide.columns = [f"{a}_{b}" for (a, b) in wide.columns]

    # --- Anchor & scale: position-invariant normalization (nose/eyes heuristic) ---
    ax = _safe_cols(wide, f"x_{anchor_label}")
    ay = _safe_cols(wide, f"y_{anchor_label}")
    try:
        lx = _safe_cols(wide, f"x_{left_eye_label}"); ly = _safe_cols(wide, f"y_{left_eye_label}")
        rx = _safe_cols(wide, f"x_{right_eye_label}"); ry = _safe_cols(wide, f"y_{right_eye_label}")
    except KeyError:
        # Graceful fallback to inner eye landmarks when outer are missing
        lx = _safe_cols(wide, "x_eye_left_inner");  ly = _safe_cols(wide, "y_eye_left_inner")
        rx = _safe_cols(wide, "x_eye_right_inner"); ry = _safe_cols(wide, "y_eye_right_inner")

    # Inter-ocular scale; stabilized with ffill/bfill/median for robustness
    scale = np.sqrt((lx - rx) ** 2 + (ly - ry) ** 2)
    scale = scale.replace(0, np.nan).interpolate("linear").bfill().ffill().fillna(scale.median() or 1.0)

    xcols = [c for c in wide.columns if c.startswith("x_")]
    ycols = [c for c in wide.columns if c.startswith("y_")]

    # Translate by anchor and divide by inter-ocular distance → normalized positions
    pos_x = wide[xcols].sub(ax, axis=0).div(scale, axis=0)
    pos_y = wide[ycols].sub(ay, axis=0).div(scale, axis=0)
    pos   = pd.concat([pos_x, pos_y], axis=1)

    if use_savgol:
        pos = _savgol_or_rolling(pos)

    # First differences → velocity; second differences → acceleration
    vel = pos.diff().fillna(0); vel.columns = [f"{c}_vel" for c in pos.columns]
    acc = vel.diff().fillna(0); acc.columns = [f"{c}_acc" for c in pos.columns]

    full = pd.concat([pos, vel, acc], axis=1)
    full = full.interpolate("linear").bfill().ffill()
    if feature_columns is None:
        feature_columns = _build_legacy_feature_columns(landmark_labels)

    # Exact schema alignment to training checkpoint
    full = full.reindex(columns=feature_columns, fill_value=0)
    return full.reset_index()  # restore 'frame'

def compute_face_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Thin wrapper to preserve training-time knobs (anchor labels, smoothing, schema).
    """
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
        feature_columns=FEATURE_COLUMNS,  # keep training-time schema
    )

# -----------------------------------------------------------------------------
# Dataset / batching (length-bucketed padding identical to training)
# -----------------------------------------------------------------------------
class FaceSeqDataset(Dataset):
    """
    Simple in-memory dataset for landmark sequences (already computed features).
    Stores sequence lengths so the batch sampler can bucket to reduce padding.
    """
    def __init__(self, sequences: List[np.ndarray], labels: List[int]):
        self.seqs    = sequences
        self.labels  = labels
        self.lengths = [seq.shape[0] for seq in sequences]
    def __len__(self): return len(self.seqs)
    def __getitem__(self, idx: int):
        return self.seqs[idx], self.labels[idx], self.lengths[idx]

class BucketBatchSampler(BatchSampler):
    """
    Sorts small *buckets* of indices by sequence length and emits mini-batches
    with similar lengths. This reduces the padding overhead without requiring
    a full global sort (which would hurt randomness/generalization).
    """
    def __init__(self, lengths: List[int], batch_size: int, shuffle: bool = False, bucket_size: int = 100):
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
            bucket.sort(key=lambda idx: self.lengths[idx])  # ascending lengths
            for j in range(0, len(bucket), self.batch_size):
                yield bucket[j:j+self.batch_size]
    def __len__(self):
        return (len(self.indices) + self.batch_size - 1) // self.batch_size

def pad_collate(batch):
    """
    Collate for variable-length sequences; left-justified zero padding.
    Returns:
      padded:  (B, T_max, N_FEATURES)
      labels:  (B,)
      lengths: (B,)
    """
    seqs, labels, lengths = zip(*batch)
    max_len = max(lengths)
    padded = torch.zeros(len(seqs), max_len, N_FEATURES, dtype=torch.float32)
    for i, seq in enumerate(seqs):
        padded[i, :seq.shape[0]] = torch.from_numpy(seq)
    return (padded.to(device),
            torch.tensor(labels, dtype=torch.long, device=device),
            torch.tensor(lengths, dtype=torch.long, device=device))

def make_dataloader(seqs, labels, batch_size):
    """
    Construct DataLoader using bucketed sampler to control padding explosion.
    """
    ds = FaceSeqDataset(seqs, labels)
    sampler = BucketBatchSampler(ds.lengths, batch_size, shuffle=False)
    return DataLoader(ds, batch_sampler=sampler, collate_fn=pad_collate)

# -----------------------------------------------------------------------------
# I/O & inference helpers (landmarks)
# -----------------------------------------------------------------------------
def sequences_from_files(file_paths: List[Path], labels: List[int],
                         scaler: StandardScaler) -> Tuple[List[np.ndarray], List[int]]:
    """
    Read CSVs → compute normalized features → apply scaler → numpy sequences.
    """
    seqs, lbls = [], []
    for fp, lbl in zip(file_paths, labels):
        df = compute_face_features(pd.read_csv(fp))
        feats = df.drop(columns=["frame"]).values
        feats = scaler.transform(feats)
        seqs.append(feats.astype(np.float32))
        lbls.append(lbl)
    return seqs, lbls

@torch.no_grad()
def predict_csv(model: nn.Module, scaler: StandardScaler, csv_path: str) -> Tuple[str, float]:
    """
    Convenience single-file predictor for the landmark model.
    Returns (label_str, confidence_for_that_label).
    """
    if not Path(csv_path).exists():
        print(f"Missing {csv_path}");  return None, 0.0
    df    = compute_face_features(pd.read_csv(csv_path))
    feats = scaler.transform(df.drop(columns=["frame"]))
    seq   = feats.astype(np.float32)
    lens  = torch.tensor([seq.shape[0]], dtype=torch.long, device=device)
    seq_t = torch.from_numpy(seq).unsqueeze(0).to(device)
    probs = torch.softmax(model(seq_t, lens), dim=1).squeeze()
    pred  = int(probs.argmax())
    return ("normal" if pred == 0 else "sarcasm", probs[pred].item())

def evaluate_and_report(model: nn.Module, data_loader: DataLoader, split_name: str = "Test"):
    """
    Batched evaluation with standard metrics. Mirrors the training evaluator so
    landmark-only performance on the *paired* subset is visible for comparison.
    """
    model.eval()
    y_true, y_pred, y_prob = [], [], []
    with torch.no_grad():
        for xb, yb, ln in data_loader:
            logits = model(xb, ln)
            probs  = torch.softmax(logits, dim=1)
            y_true.append(yb.cpu().numpy())
            y_pred.append(probs.argmax(1).cpu().numpy())
            y_prob.append(probs[:, 1].cpu().numpy())  # P(sarcasm)
    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)
    y_prob = np.concatenate(y_prob)

    acc = accuracy_score(y_true, y_pred)
    p_bin, r_bin, f1_bin, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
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

    return {"acc": acc, "precision": p_bin, "recall": r_bin,
            "f1": f1_bin, "f1_macro": f1_macro, "cm": cm,
            "y_true": y_true, "y_pred": y_pred, "y_prob": y_prob}

def load_checkpoint(ckpt_path: str) -> Tuple[nn.Module, StandardScaler, int]:
    """
    Load a landmark checkpoint and reconstruct:
      - LSTMClassifier with exact hidden/layer sizes
      - StandardScaler (stored inside the checkpoint)
      - The exact FEATURE_COLUMNS schema and input_size used by training
    This function also updates the global FEATURE_COLUMNS/N_FEATURES so that
    downstream collate/padding uses the correct dimensionality.
    """
    # Allow unpickling of StandardScaler inside checkpoint (PyTorch safe-unpickling)
    try:
        add_safe_globals({"StandardScaler": StandardScaler})
    except Exception:
        pass

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    # Recover feature schema & input size (updates globals used by collate/features)
    global FEATURE_COLUMNS, N_FEATURES
    FEATURE_COLUMNS = list(ckpt.get("feature_columns", _build_legacy_feature_columns(LANDMARK_LABELS)))
    N_FEATURES      = int(ckpt.get("input_size", len(FEATURE_COLUMNS)))

    hidden_size = int(ckpt["hidden_size"])
    num_layers  = int(ckpt["num_layers"])
    num_classes = int(ckpt.get("num_classes", 2))

    # forgot to save batch size
    if "batch_size" in ckpt:
        batch_size = int(ckpt["batch_size"])
    else:
        batch_size = 8  # default value

    model = LSTMClassifier(
        input_size=N_FEATURES,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_classes=num_classes,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    scaler: StandardScaler = ckpt["scaler"]
    return model, scaler, batch_size

def gather_test_pairs_landmark(data_root: str) -> List[Tuple[str, int]]:
    """
    Legacy helper: collect test CSV paths and labels under a single root.
    Kept for parity and potential debugging; main path uses paired discovery.
    """
    test_sarcasm = glob.glob(os.path.join(data_root, "test", "sarcasm", "*.csv"))
    test_normal  = glob.glob(os.path.join(data_root, "test", "normal",  "*.csv"))
    pairs = [(p, 1) for p in test_sarcasm] + [(p, 0) for p in test_normal]
    # Stable order (optional): keep deterministic listing
    pairs.sort(key=lambda t: os.path.basename(t[0]).lower())
    return pairs

# =============================================================================
#                          ACOUSTICS — EXACT BLOCKS
# =============================================================================
# Feature prefixes used to construct a global, stable feature schema across CSVs.
DEFAULT_FEATURE_PREFIXES = ("pca_", "mfcc_mean_", "mfcc_var_", "cep_mean_", "cep_var_")
DEFAULT_ADDITIONAL_COLS = [
    "pitch_hz", "energy", "spec_bw", "jitter", "shimmer", "hnr",
    "f1_mean", "f1_std", "f2_mean", "f2_std",
    "f3_mean", "f3_std", "f4_mean", "f4_std",
    "word_dur",
]

###############################################################################
# 3. Utility helpers
###############################################################################
def make_label_pairs(file_list: List[str], label: int):
    """Helper: [(path, lbl), ...]"""
    return [(f, label) for f in file_list]


def clamp_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clamp a few known columns to sane numeric ranges to avoid outliers blowing up
    scaling or CNN activations. This mirrors the training-time sanitization.
    """
    if "pitch_hz" in df.columns: df["pitch_hz"] = df["pitch_hz"].clip(0, 2000)
    if "spec_bw"  in df.columns: df["spec_bw"]  = df["spec_bw"].clip(0, 8000)
    if "jitter"   in df.columns: df["jitter"]   = df["jitter"].clip(0, 1.0)
    if "shimmer"  in df.columns: df["shimmer"]  = df["shimmer"].clip(0, 1.0)
    if "word_dur" in df.columns: df["word_dur"] = df["word_dur"].clip(0, 5.0)
    return df


def build_saved_scaler(mean: Optional[np.ndarray], scale: Optional[np.ndarray]) -> Optional[StandardScaler]:
    """
    Create a lightweight scaler shim from saved mean/scale that exposes a `.transform(X)` API.
    Returns None if mean/scale are missing, in which case no scaling will be applied.

    This avoids depending on sklearn object pickling for the acoustic model.
    """
    if mean is None or scale is None:
        return None

    class _SavedScaler:
        def __init__(self, m, s):
            self.mean_ = np.asarray(m, dtype=np.float32)
            self.scale_= np.asarray(s, dtype=np.float32)
        def transform(self, X):
            safe_scale = np.where(self.scale_ == 0, 1.0, self.scale_)
            return (X - self.mean_) / safe_scale

    return _SavedScaler(mean, scale)


###############################################################################
# 4. Dataset Class with Global Feature Schema + Global Scaling
###############################################################################
class SarcasmNormalCsvDataset(Dataset):
    """
    Acoustic utterance dataset:
      - Discovers a *global* union feature schema across all CSVs (stable lexical order).
      - Fits a single scaler (if not provided) over all rows to mimic training behavior.
      - Encodes word/sequence tags to integer IDs for embedding features.
      - Pads time dimension to a multiple of 4 for CNN's (2,1) pooling twice.

    This class is reused for test/eval to guarantee feature alignment to the
    checkpoint's saved schema (when provided) and consistent scaling.
    """

    def __init__(
        self,
        csv_label_pairs: List[Tuple[str, int]],
        feature_prefixes: Tuple[str, ...] = DEFAULT_FEATURE_PREFIXES,
        additional_cols: Optional[List[str]] = None,
        word_col: str = "word",
        word_seq_col: str = "word_seq",
        word_to_idx: Optional[Dict[str, int]] = None,
        seq_to_idx: Optional[Dict[str, int]] = None,
        scaler: Optional[StandardScaler] = None,
        feature_columns: Optional[List[str]] = None,
        do_augmentation: bool = False,
    ):
        """
        Parameters
        ----------
        csv_label_pairs : list of (str, int)
            Each element is (path_to_csv, label).
        feature_prefixes : tuple of str
            Column prefixes used to identify numeric feature columns in each CSV.
        word_col / word_seq_col :
            Optional token columns aligned with frames; encoded to embeddings.
        scaler :
            If provided, applied to all features (mean/scale from checkpoint).
        feature_columns :
            If provided, strictly reindex to this schema instead of inferring.
        do_augmentation :
            Reserved; if True, apply light feature scaling jitter (unused here).
        """
        super().__init__()
        self.csv_label_pairs = csv_label_pairs
        self.feature_prefixes = feature_prefixes
        self.additional_cols = additional_cols if additional_cols is not None else list(DEFAULT_ADDITIONAL_COLS)
        self.word_col = word_col
        self.word_seq_col = word_seq_col
        self.do_augmentation = do_augmentation

        # Build word & seq vocabularies if not provided (from *training* set)
        self.word_to_idx = word_to_idx if word_to_idx else {}
        self.seq_to_idx  = seq_to_idx  if seq_to_idx  else {}

        # 1) Discover feature schema (if not supplied)
        self.feature_columns = feature_columns or self._discover_feature_schema()

        # 2) Pass 1: gather rows across all CSVs for scaler fitting (train only)
        self.scaler = scaler
        if self.scaler is None:
            all_rows = self._collect_rows_for_scaler()
            if len(all_rows):
                self.scaler = StandardScaler()
                self.scaler.fit(np.vstack(all_rows))

        # 3) Pass 2: load, scale, encode, and pad each utterance
        self.data = []
        self._prepare_data()

    # ------- schema discovery ----
    def _discover_feature_schema(self) -> List[str]:
        """
        Build a deterministic feature list (union over files, lexical sort).
        Also collect token vocabularies if columns exist.
        """
        col_union = set()
        word_set, seq_set = set(), set()
        for csv_path, _ in self.csv_label_pairs:
            df = pd.read_csv(csv_path)
            df.replace([np.inf, -np.inf], np.nan, inplace=True)
            df.fillna(0, inplace=True)
            df = clamp_columns(df)

            if self.word_col in df.columns:
                word_set.update(df[self.word_col].astype(str).unique())
            if self.word_seq_col in df.columns:
                seq_set.update(df[self.word_seq_col].astype(str).unique())

            feat_cols = [c for c in df.columns if any(c.startswith(pref) for pref in self.feature_prefixes)]
            for col in self.additional_cols:
                if col in df.columns:
                    feat_cols.append(col)
            col_union.update(feat_cols)

        # Initialize dictionaries if not provided
        if not self.word_to_idx and word_set:
            self.word_to_idx = self._build_word_dict(word_set)
        if not self.seq_to_idx and seq_set:
            self.seq_to_idx = self._build_seq_dict(seq_set)

        # Stable lexical order across all files
        return sorted(col_union)

    def _collect_rows_for_scaler(self) -> List[np.ndarray]:
        """
        Collect all rows across files (in discovered schema) for scaler fitting.
        """
        rows = []
        for csv_path, _ in self.csv_label_pairs:
            df = pd.read_csv(csv_path)
            df.replace([np.inf, -np.inf], np.nan, inplace=True)
            df.fillna(0, inplace=True)
            df = clamp_columns(df)
            if "time_sec" in df.columns:
                df = df.sort_values(by="time_sec", ascending=True)

            # Align to feature schema; fill missing with 0
            feats = df.reindex(columns=self.feature_columns, fill_value=0).values.astype(np.float32)
            rows.append(feats)
        return rows

    # ------- main data build ----
    def _prepare_data(self):
        """
        _prepare_data()
        ---------------
        Second pass: Load each CSV for real, scale the numeric features,
        encode words to IDs, pad the time dimension, store final data
        into self.data for retrieval by __getitem__().

        This ensures eval-time processing mirrors train-time exactly.
        """
        for csv_path, label in self.csv_label_pairs:
            df = pd.read_csv(csv_path)

            # Sort by time_sec in ascending order to preserve temporal structure
            if "time_sec" in df.columns:
                df = df.sort_values(by="time_sec", ascending=True)

            df.replace([np.inf, -np.inf], np.nan, inplace=True)
            df.fillna(0, inplace=True)
            df = clamp_columns(df)

            # Features: stable order, zeros for missing
            feats_np = df.reindex(columns=self.feature_columns, fill_value=0).values.astype(np.float32)

            # Global scaling (fit on training set; reused for val/test)
            if self.scaler is not None:
                shape_orig = feats_np.shape
                feats_np = feats_np.reshape(-1, shape_orig[-1])
                feats_np = self.scaler.transform(feats_np)
                feats_np = feats_np.reshape(shape_orig)

            # Encode tokens
            if self.word_col in df.columns:
                word_ids = [self.word_to_idx.get(str(w), 0) for w in df[self.word_col].values]
            else:
                word_ids = [0] * len(df)
            if self.word_seq_col in df.columns:
                seq_ids  = [self.seq_to_idx.get(str(s), 0) for s in df[self.word_seq_col].values]
            else:
                seq_ids  = [0] * len(df)

            # Pad time to multiple of 4 (2x time pooling)
            feats_np, word_ids_np, seq_ids_np = self._pad_to_multiple_of_4(
                feats_np,
                np.array(word_ids, dtype=np.int64),
                np.array(seq_ids, dtype=np.int64)
            )

            self.data.append((feats_np, word_ids_np, seq_ids_np, label))

    def _pad_to_multiple_of_4(self, feats, word_ids, seq_ids):
        """
        Ensure T is divisible by 4 for two (2,1) MaxPool layers along time.
        Pads with zeros (no information leak).
        """
        T = feats.shape[0]
        remainder = T % 4
        if remainder == 0:
            return feats, word_ids, seq_ids

        needed = 4 - remainder

        # Pad feats (shape: (T, D))
        pad_feats = np.zeros((needed, feats.shape[1]), dtype=feats.dtype)
        feats = np.concatenate([feats, pad_feats], axis=0)
        pad_w = np.zeros((needed,), dtype=word_ids.dtype)
        pad_s = np.zeros((needed,), dtype=seq_ids.dtype)
        word_ids = np.concatenate([word_ids, pad_w], axis=0)
        seq_ids  = np.concatenate([seq_ids,  pad_s], axis=0)
        return feats, word_ids, seq_ids

    def _build_word_dict(self, word_set):
        """
        Word vocabulary: 0 reserved for unknown/'-'.
        """
        cleaned = sorted(word_set - {"-"})
        w2i = {"-": 0}
        for i, w in enumerate(cleaned, start=1):
            w2i[w] = i
        return w2i

    def _build_seq_dict(self, seq_set):
        """
        Sequence tag vocabulary (e.g., '-', 'START', 'CONTINUE').
        0 can represent unknown or '-'.
        """
        cleaned = sorted(seq_set)
        s2i = {}
        for i, s in enumerate(cleaned):
            s2i[s] = i
        return s2i

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        """
        Retrieve tensors for a single utterance with aligned lengths.
        """
        feats_np, word_ids_np, seq_ids_np, label = self.data[idx]
        feats_tensor = torch.tensor(feats_np, dtype=torch.float32)
        word_ids_tensor = torch.tensor(word_ids_np, dtype=torch.long)
        seq_ids_tensor = torch.tensor(seq_ids_np, dtype=torch.long)
        label_tensor = torch.tensor(label, dtype=torch.long)

        return feats_tensor, word_ids_tensor, seq_ids_tensor, label_tensor


###############################################################################
# 5. Collate Function
###############################################################################
def utterance_collate_fn(batch):
    """
    Batch collator for acoustic sequences:
      - Right-pads each sequence in the batch to the max T.
      - Returns acoustic features + token IDs + original lengths.
    """
    lengths = [b[0].size(0) for b in batch]
    max_len = max(lengths)
    B = len(batch)
    acoustic_dim = batch[0][0].size(1)

    acoustic_batch = torch.zeros((B, max_len, acoustic_dim), dtype=torch.float32)
    word_batch     = torch.zeros((B, max_len), dtype=torch.long)
    seq_batch      = torch.zeros((B, max_len), dtype=torch.long)
    labels         = torch.zeros((B,), dtype=torch.long)
    lengths_t      = torch.tensor(lengths, dtype=torch.long)

    for i, (feats, w_ids, s_ids, lab) in enumerate(batch):
        seq_len = feats.size(0)
        acoustic_batch[i, :seq_len, :] = feats
        word_batch[i, :seq_len]        = w_ids
        seq_batch[i,  :seq_len]        = s_ids
        labels[i] = lab

    return acoustic_batch, word_batch, seq_batch, labels, lengths_t


###############################################################################
#6. CNN+LSTM Classifier
###############################################################################
class CNNLSTMClassifier(nn.Module):
    """
    Acoustic hybrid:
      - 2D CNN over (time x features) with two (2,1) MaxPools → downsample time ~4x
      - Token embeddings (word, seq-tag) aligned to downsampled time grid
      - LSTM over concatenated [CNN features || token embeddings]
      - FC head → logits

    Notes:
      - `bidirectional=True` by default for richer temporal context.
      - `use_pack_sequence` supports variable-length batches with packing.
    """
    def __init__(
        self,
        num_features: int,
        cnn_filters: int = 32,
        hidden_size: int = 128,
        num_layers: int = 1,
        num_classes: int = 2,
        dropout: float = 0.5,
        vocab_size: int = 100,     # distinct "word" tokens
        seq_tag_size: int = 3,     # e.g. '-', 'START', 'CONTINUE'
        word_emb_dim: int = 16,
        seq_emb_dim: int = 4,
        use_pack_sequence: bool = True,
        bidirectional: bool = True
    ):
        super().__init__()
        self.use_pack_sequence = use_pack_sequence
        self.num_features = num_features
        self.cnn_filters = cnn_filters
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.dropout = dropout
        self.bidirectional = bidirectional

        # 2x MaxPool2d over time only (kernel_size=(2,1))
        self.cnn = nn.Sequential(
            nn.Conv2d(1, cnn_filters, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2,1)),

            nn.Conv2d(cnn_filters, cnn_filters * 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2,1)),
        )

        # Embeddings for lexical/sequence cues (optional columns)
        self.word_emb = nn.Embedding(num_embeddings=vocab_size, embedding_dim=word_emb_dim)
        self.seq_emb  = nn.Embedding(num_embeddings=seq_tag_size, embedding_dim=seq_emb_dim)

        # Determine post-CNN dims using a dummy (no hard-coding)
        dummy_time = 16
        x_dummy = torch.randn(1, 1, dummy_time, num_features)
        with torch.no_grad():
            out_dummy = self.cnn(x_dummy)
        c_out = out_dummy.size(1)
        t_out = out_dummy.size(2)
        f_out = out_dummy.size(3)
        cnn_out_dim = c_out * f_out  # flatten channel x feature

        # LSTM input dimension = CNN features + word_emb + seq_emb
        self.lstm_input_dim = cnn_out_dim + word_emb_dim + seq_emb_dim

        self.lstm = nn.LSTM(
            input_size=self.lstm_input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=bidirectional
        )

        lstm_output_dim = hidden_size * (2 if bidirectional else 1)

        # Final classification layers
        self.fc1 = nn.Linear(lstm_output_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

        # Will be attached by training code:
        # self.word_to_idx, self.seq_to_idx, self.feature_columns
        # self.scaler_mean, self.scaler_scale

    def forward(self, acoustic, words, seqs, lengths=None):
        """
        Forward pass:
          1) CNN+pool along time → t_out steps
          2) Downsample tokens to t_out (index-aligned)
          3) LSTM over concatenated features
          4) FC → logits
        """
        B, T, F = acoustic.shape
        x = self.cnn(acoustic.unsqueeze(1))         # (B, C, T', F')
        c_out, t_out, f_out = x.shape[1], x.shape[2], x.shape[3]
        x = x.permute(0, 2, 1, 3).reshape(B, t_out, c_out * f_out)

        # Downsample factor in time (should be ~4 with two (2,1) pools)
        downsample = max(1, T // t_out)

        # summarize tokens across the same downsample ratio
        def group_tokens(token_batch):
            """
            Take the last token ID within each downsample window to align with CNN output.
            Ensures the grouped tokens match t_out exactly (trim/pad as needed).
            """
            chunks = []
            for b in range(B):
                row = []
                for s in range(0, T, downsample):
                    idx = min(s + downsample - 1, T - 1)
                    row.append(token_batch[b, idx])
                # ensure same length as t_out (may differ by 1 due to pooling floor)
                if len(row) > t_out:
                    row = row[:t_out]
                elif len(row) < t_out:
                    row.extend([row[-1]] * (t_out - len(row)))
                chunks.append(torch.stack(row))
            return torch.stack(chunks)

        w_g = group_tokens(words)
        s_g = group_tokens(seqs)

        ws = torch.cat([self.word_emb(w_g), self.seq_emb(s_g)], dim=-1)
        lstm_in = torch.cat([x, ws], dim=-1)

        if self.use_pack_sequence and lengths is not None:
            lengths_down = torch.clamp(lengths // downsample, min=1, max=t_out).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                lstm_in, lengths_down, batch_first=True, enforce_sorted=False)
            out, _ = self.lstm(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
            last = torch.stack([out[i, l-1] for i, l in enumerate(lengths_down)])
        else:
            out, _ = self.lstm(lstm_in)
            last = out[:, -1]

        z = Fnn.relu(self.fc1(last))
        z = Fnn.dropout(z, p=self.dropout, training=self.training)
        return self.fc2(z)



def test_model(model: CNNLSTMClassifier, test_loader, split_name: str = "Test"):
    """
    Acoustic evaluator mirroring the training loop's reporting.
    Collects y_true, y_pred, and per-sample P(sarcasm).
    """
    model.eval()
    y_true, y_pred = [], []
    prob_chunks = []

    with torch.no_grad():
        for ac, wd, sd, y, len_ in test_loader:
            ac, wd, sd, y, len_ = [t.to(device) for t in (ac, wd, sd, y, len_)]
            logits = model(ac, wd, sd, len_)
            probs  = torch.softmax(logits, dim=1)

            y_pred.extend(torch.argmax(logits, dim=1).cpu().numpy().tolist())
            y_true.extend(y.cpu().numpy().tolist())
            prob_chunks.append(probs[:, 1].detach().cpu().numpy())  # (batch,)

    # Flatten properly
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    y_prob = np.concatenate(prob_chunks, axis=0).astype(np.float32) if prob_chunks else np.array([], dtype=np.float32)

    acc = accuracy_score(y_true, y_pred)

    # Positive class = 1 (Sarcasm)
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
        y_true, y_pred,
        target_names=["Normal (0)", "Sarcasm (1)"],
        digits=3
    ))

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


###############################################################################
# 8. Single-CSV inference (schema- & scaler-aware)
###############################################################################
def pad_to_multiple_of_4(arr: np.ndarray) -> np.ndarray:
    """Utility: pad time axis to multiple of 4 for CNN pooling."""
    rem = len(arr) % 4
    return arr if rem == 0 else np.vstack([arr, np.zeros((4 - rem, arr.shape[1]), arr.dtype)])


def _apply_saved_scaler(arr: np.ndarray, mean: Optional[np.ndarray], scale: Optional[np.ndarray]) -> np.ndarray:
    """
    Apply saved mean/scale (if present). This mirrors build_saved_scaler logic
    without allocating an object; safe-divides for zero scales.
    """
    if mean is None or scale is None:
        return arr
    # safe division
    safe_scale = np.where(np.asarray(scale) == 0, 1.0, np.asarray(scale))
    return (arr - np.asarray(mean)) / safe_scale


def infer_single_csv(
    csv_path: str,
    model: CNNLSTMClassifier,
    device: torch.device,
    word_col: str = "word",
    seq_col: str = "word_seq"
) -> Tuple[str, float]:
    """
    Load a single CSV, align to saved feature schema, apply saved scaler,
    and run the model to predict "Sarcasm"/"Normal".

    This is the acoustic-side counterpart to predict_csv for landmarks and
    is used to produce per-utterance probabilities for fusion.
    """
    df = pd.read_csv(csv_path).replace([np.inf, -np.inf], 0).fillna(0)
    if "time_sec" in df.columns:
        df = df.sort_values("time_sec")
    df = clamp_columns(df)

    feat_cols = getattr(model, "feature_columns", None)
    if not feat_cols:
        raise RuntimeError("Model is missing feature_columns; cannot infer consistently.")

    # Align to training schema; fill missing with zeros
    feats = df.reindex(columns=feat_cols, fill_value=0).values.astype(np.float32)

    # Scale with saved mean/scale
    feats = _apply_saved_scaler(feats, getattr(model, "scaler_mean", None), getattr(model, "scaler_scale", None))

    feats = pad_to_multiple_of_4(feats)
    T = feats.shape[0]

    # Word/seq tokens aligned to frames (pad to T)
    words = list(df.get(word_col, ["-"] * len(df))) + ["-"] * (T - len(df))
    seqs  = list(df.get(seq_col, ["-"] * len(df)))  + ["-"] * (T - len(df))
    wids  = [model.word_to_idx.get(str(w), 0) for w in words[:T]]
    sids  = [model.seq_to_idx.get(str(s), 0) for s in seqs[:T]]

    ac = torch.tensor(feats).unsqueeze(0).to(device)
    wd = torch.tensor(wids).unsqueeze(0).to(device)
    sd = torch.tensor(sids).unsqueeze(0).to(device)
    ln = torch.tensor([T]).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(ac, wd, sd, ln)
        probs  = torch.softmax(logits, 1)[0]
        pred_i = int(torch.argmax(probs))
    return ("Sarcasm" if pred_i else "Normal", float(probs[pred_i]))


###############################################################################
# 9. Train with a hyper-parameter combo
###############################################################################
def load_acoustic_checkpoint(ckpt_name: str = "acoustic_5_best_h128_L1_lr0.001_bs32.pth") -> Tuple[CNNLSTMClassifier, Dict[str, Any]]:
    """
    Load an acoustic checkpoint and reconstruct:
      - CNNLSTMClassifier with exact architecture & dims
      - Attach saved vocabularies and feature schema for consistent inference
      - Provide a light scaler shim (from saved mean/scale) for dataset preprocessing
    """
    # Load checkpoint (frozen model for inference)
    ckpt = torch.load(ckpt_name, map_location=device, weights_only=False)

    # Build a scaler shim from saved statistics so dataset applies the SAME scaling
    saved_scaler = build_saved_scaler(ckpt.get("scaler_mean", None), ckpt.get("scaler_scale", None))

    # Recreate model exactly as trained
    model = CNNLSTMClassifier(
        num_features=ckpt["num_features"],
        cnn_filters=ckpt.get("cnn_filters", 32),
        hidden_size=ckpt["hidden_size"],
        num_layers=ckpt["num_layers"],
        num_classes=ckpt.get("num_classes", 2),  # ensure binary (2), not 1
        dropout=ckpt.get("dropout", 0.5),
        bidirectional=ckpt.get("bidirectional", True),
        vocab_size=ckpt.get("vocab_size", 100),
        seq_tag_size=ckpt.get("seq_tag_size", 3),
        word_emb_dim=ckpt.get("word_emb_dim", 16),
        seq_emb_dim=ckpt.get("seq_emb_dim", 4),
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.lstm.flatten_parameters()

    # Attach aux state for consistent single-CSV inference
    model.word_to_idx     = ckpt.get("word_to_idx") or {"-": 0}
    model.seq_to_idx      = ckpt.get("seq_to_idx")  or {"-": 0}
    model.feature_columns = ckpt.get("feature_columns")
    model.scaler_mean     = ckpt.get("scaler_mean", None)
    model.scaler_scale    = ckpt.get("scaler_scale", None)

    # Return the model and a small dict with saved_scaler + feature_columns etc. for dataset creation
    info = {
        "ckpt": ckpt,
        "saved_scaler": saved_scaler,
        "feature_columns": ckpt.get("feature_columns"),
        "word_to_idx": model.word_to_idx,
        "seq_to_idx": model.seq_to_idx,
    }
    return model, info

# =============================================================================
#                               FUSION METHODS
# =============================================================================

EPS = 1e-12  # prevent log/ratio singularities

def _clip01(p: float) -> float:
    """Numerically safe clamp to (0,1) open interval (with tiny margins)."""
    return float(min(max(p, EPS), 1.0 - EPS))

def _logit(p: float) -> float:
    """Stable logit by clamping input first."""
    p = _clip01(p)
    return math.log(p / (1.0 - p))

def _sigmoid(z: float) -> float:
    """Stable sigmoid with branch to avoid overflow."""
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    else:
        ez = math.exp(z)
        return ez / (1.0 + ez)

def _sanitize_weights(wL: float, wA: float) -> Tuple[float, float]:
    """Ensure non-negative weights; if both become zero, fall back to 1.0 each."""
    wL = float(max(0.0, wL))
    wA = float(max(0.0, wA))
    if wL == 0.0 and wA == 0.0:
        wL = wA = 1.0
    return wL, wA

# Provided fusion implementation with weight support across rules
def fuse_probabilities(pL: float, pA: float, rule: str,
                       wL: float = 1.0, wA: float = 1.0,
                       bias: float = 0.0,
                       learned_model: Optional[LogisticRegression] = None) -> float:
    """
    Combine modality probabilities with a chosen rule.

    Weight semantics:
      - avg/weighted/softvote: convex combination with (wL, wA)
      - logit/logit_sum/logodds: weighted sum of logits + bias
      - product/prod: weighted product-of-experts (equivalent to weighted logit-sum)
      - noisyor/or: 1 - Π (1 - p_i)^{w_i}
      - max/winner_take_all: choose argmax of |p-0.5| * w
      - entropy/...: reliability weights scaled by (wL, wA)
      - learned: features scaled as [wL*pL, wA*pA] before predict_proba

    If 'learned_model' is None for 'learned' rule, we back off to weighted logit-sum.
    """
    pL = _clip01(pL); pA = _clip01(pA)
    wL, wA = _sanitize_weights(wL, wA)
    rule = rule.lower()

    if rule in ("avg", "weighted", "softvote"):
        return (wL * pL + wA * pA) / (wL + wA + EPS)

    if rule in ("logit", "logit_sum", "logodds"):
        z = wL * _logit(pL) + wA * _logit(pA) + bias
        return _sigmoid(z)

    if rule in ("product", "prod"):
        # Weighted product-of-experts via exponents (equivalent to weighted logit-sum)
        num = (pL ** wL) * (pA ** wA)
        den = num + ((1.0 - pL) ** wL) * ((1.0 - pA) ** wA) + EPS
        return num / den

    if rule in ("noisyor", "or"):
        return 1.0 - ((1.0 - pL) ** wL) * ((1.0 - pA) ** wA)

    if rule in ("max", "maxmargin", "winner_take_all"):
        mL = wL * abs(pL - 0.5)
        mA = wA * abs(pA - 0.5)
        return pL if (mL > mA or (mL == mA and pL >= pA)) else pA

    if rule in ("entropy", "entropy_weighted", "entropy_blend"):
        # Reliability weighting by (1 - normalized entropy)
        def H(p):
            p = _clip01(p)
            return -(p * math.log(p) + (1 - p) * math.log(1 - p))
        rL = (1.0 - H(pL) / math.log(2.0)) * wL
        rA = (1.0 - H(pA) / math.log(2.0)) * wA
        return (rL * pL + rA * pA) / (rL + rA + EPS)

    if rule in ("learned", "stack", "stacked", "stacker"):
        if learned_model is None:
            # Backoff: weighted logit-sum
            z = wL * _logit(pL) + wA * _logit(pA) + bias
            return _sigmoid(z)
        X = np.array([[wL * pL, wA * pA]], dtype=np.float32)
        prob = float(learned_model.predict_proba(X)[0, 1])
        return _clip01(prob)

    raise ValueError(f"Unknown fusion rule: {rule}")

# =============================================================================
#                         PAIR DISCOVERY & EVALUATION
# =============================================================================

def _scan_modality(root: str) -> Dict[str, Tuple[str, int]]:
    """
    Scan <root>/test/{sarcasm,normal}/*.csv and return:
        { base_name_lower : (full_path, label_int) }

    Base name matching is how we ensure the landmark/acoustic files refer to
    the same utterance without relying on cross-directory paths.
    """
    out: Dict[str, Tuple[str, int]] = {}
    for sub, lbl in (("sarcasm", 1), ("normal", 0)):
        for p in glob.glob(os.path.join(root, "test", sub, "*.csv")):
            key = os.path.splitext(os.path.basename(p))[0].lower()
            out[key] = (p, lbl)
    return out

def find_paired_tests(landmark_root: str, acoustic_root: str) -> List[Tuple[str, str, int, str]]:
    """
    Return a list of tuples:
        (landmark_csv, acoustic_csv, label_int, base_key)
    only for files present in BOTH modalities with the SAME label.

    This gives us a guaranteed-aligned test set for fusion evaluation.
    """
    lm = _scan_modality(landmark_root)
    ac = _scan_modality(acoustic_root)
    keys = sorted(set(lm.keys()) & set(ac.keys()))
    pairs: List[Tuple[str, str, int, str]] = []
    for k in keys:
        lmp, ll = lm[k]
        acp, al = ac[k]
        if ll != al:
            # Skip label conflicts
            continue
        pairs.append((lmp, acp, ll, k))
    return pairs

def evaluate_fused(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5, name: str = "Fused"):
    """
    Threshold fused probabilities and compute summary metrics.
    Used for each fusion rule (and for CV oof in the 'learned' case).
    """
    y_pred = (y_prob >= threshold).astype(np.int64)
    acc = accuracy_score(y_true, y_pred)
    p_bin, r_bin, f1_bin, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    _, _, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0,1])

    print(f"\n>> {name} metrics:")
    print(f"   Accuracy          : {acc:.3f}")
    print(f"   Precision (pos=1) : {p_bin:.3f}")
    print(f"   Recall    (pos=1) : {r_bin:.3f}")
    print(f"   F1        (pos=1) : {f1_bin:.3f}")
    print(f"   Macro F1          : {f1_macro:.3f}")
    print("   Confusion Matrix [rows=true, cols=pred] (0=Normal, 1=Sarcasm):")
    print(cm)
    return {
        "acc": acc, "precision": p_bin, "recall": r_bin, "f1": f1_bin, "f1_macro": f1_macro, "cm": cm
    }

def fit_learned_stacker_cv(X: np.ndarray, y: np.ndarray, seed: int = 47, folds: int = 5,
                           wL: float = 1.0, wA: float = 1.0):
    """
    Train a logistic regression stacker using stratified K-fold CV to produce
    out-of-fold probabilities for an honest estimate. Returns:
      - oof_probs: per-sample CV probabilities (shape: [N])
      - final_model: trained on full (X,y) for deployment use

    Weight handling:
      - We scale inputs as Xw = [wL*X[:,0], wA*X[:,1]] so the model learns the intended importance.

    Why OOF?
      - Avoids optimistic bias when reporting 'learned' fusion by predicting
        on folds not seen by the stacker during training. The final_model is
        still trained on all data for deployment/inference usage.
    """
    wL, wA = _sanitize_weights(wL, wA)
    Xw = X.copy().astype(np.float32)
    Xw[:, 0] *= wL
    Xw[:, 1] *= wA

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=np.float32)
    for tr_idx, va_idx in skf.split(Xw, y):
        Xtr, Xva = Xw[tr_idx], Xw[va_idx]
        ytr     = y[tr_idx]
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", solver="lbfgs")
        clf.fit(Xtr, ytr)
        oof[va_idx] = clf.predict_proba(Xva)[:,1]
    final_clf = LogisticRegression(max_iter=1000, class_weight="balanced", solver="lbfgs")
    final_clf.fit(Xw, y)
    return oof, final_clf

# =============================================================================
#                                       MAIN
# =============================================================================

def main():
    """
    Orchestration:
      - Parse CLI (checkpoints, roots, fusion rules, weights/bias).
      - Discover paired test items present in both modalities.
      - Run exact landmark & acoustic evaluators on *paired* set.
      - Extract per-file P(sarcasm) from each modality.
      - Evaluate each fusion rule; 'learned' uses CV OOF for reporting and a
        final stacker trained on all pairs for per-file outputs.
      - Optionally dump a per-file table with fused probabilities by rule.
      - Print a concise fusion summary across rules.
    """
    parser = argparse.ArgumentParser(description="Multimodal sarcasm fusion on paired test CSVs.")
    parser.add_argument("--landmark-ckpt", type=str, default="landmark_3_best_h32_L1_lr0.0003_bs8.pth")
    parser.add_argument("--acoustic-ckpt", type=str, default="acoustic_5_best_h128_L1_lr0.001_bs32.pth")
    parser.add_argument("--landmark-root", type=str, default="landmark")
    parser.add_argument("--acoustic-root", type=str, default="acoustic")
    parser.add_argument("--rules", type=str, default="avg,logit,product,noisyor,max,entropy,learned",
                        help="Comma-separated fusion rules to evaluate.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold for fused probability.")
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--perfile", action="store_true", help="Print per-file predictions table.")
    parser.add_argument("--save-csv", type=str, default=None, help="Optional: path to save per-file results as CSV.")

    # modality weights + optional bias for logit-sum
    parser.add_argument("--w-landmark", type=float, default=1.5, help="Weight for landmark probability.")
    parser.add_argument("--w-acoustic", type=float, default=1.0, help="Weight for acoustic probability.")
    parser.add_argument("--bias", type=float, default=0.0, help="Bias term for weighted logit-sum fusion.")

    args = parser.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    # sanitize weights once
    wL, wA = _sanitize_weights(args.w_landmark, args.w_acoustic)

    # --- Find paired test files
    pairs = find_paired_tests(args.landmark_root, args.acoustic_root)
    if not pairs:
        raise RuntimeError("No paired test CSVs found across landmark and acoustic roots.")
    print(f"[pairs] Found {len(pairs)} paired test items present in BOTH modalities.")
    print(f"[weights] w_landmark={wL:.4f}  w_acoustic={wA:.4f}  bias={args.bias:.4f}")

    # --- LANDMARK: load checkpoint (exact) and evaluate on paired set
    print(f"[load:L] {args.landmark_ckpt}")
    lm_model, lm_scaler, lm_batch_size = load_checkpoint(args.landmark_ckpt)
    lm_model.eval()

    lm_paths = [lp for (lp, _, lbl, _) in pairs]
    labels   = [lbl for (_, _, lbl, _) in pairs]
    lm_seqs, lm_lbls = sequences_from_files(lm_paths, labels, lm_scaler)
    lm_dl = make_dataloader(lm_seqs, lm_lbls, lm_batch_size)
    lm_metrics = evaluate_and_report(lm_model, lm_dl, split_name="Landmark (paired)")

    # --- ACOUSTIC: load checkpoint (exact code path) and evaluate on paired set
    print(f"[load:A] {args.acoustic_ckpt}")
    ac_model, ac_info = load_acoustic_checkpoint(args.acoustic_ckpt)
    test_pairs = [(ap, lbl) for (_, ap, lbl, _) in pairs]
    ac_test_ds = SarcasmNormalCsvDataset(
        test_pairs,
        word_to_idx=ac_info["word_to_idx"],
        seq_to_idx=ac_info["seq_to_idx"],
        scaler=ac_info["saved_scaler"],
        feature_columns=ac_info["feature_columns"],
    )
    ac_test_dl = DataLoader(ac_test_ds, batch_size=32, shuffle=False, collate_fn=utterance_collate_fn)
    ac_metrics = test_model(ac_model, ac_test_dl, split_name="Acoustic (paired)")

    # --- Per-file probabilities for FUSION (aligned to our 'pairs' ordering)
    # Landmark per-file P(sarcasm) using exact single-file path
    pL_list: List[float] = []
    for lp in lm_paths:
        pred, conf = predict_csv(lm_model, lm_scaler, lp)
        if pred is None:
            pL = 0.5
        else:
            if pred.lower().startswith("sarcasm"):
                pL = conf
            else:
                pL = 1.0 - conf
        pL_list.append(_clip01(pL))

    # Acoustic per-file P(sarcasm) with schema/scaler-aware inference
    pA_list: List[float] = []
    for _, ap, _, _ in pairs:
        pred, conf = infer_single_csv(ap, ac_model, device)
        if pred.startswith("Sarcasm"):
            pA = conf
        else:
            pA = 1.0 - conf
        pA_list.append(_clip01(pA))

    y_true = np.array(labels, dtype=np.int64)
    pL_arr = np.array(pL_list, dtype=np.float32)
    pA_arr = np.array(pA_list, dtype=np.float32)

    # --- FUSION EVALUATION
    rules = [r.strip().lower() for r in args.rules.split(",") if r.strip()]
    results_table = []

    learned_oof = None
    learned_model = None
    if "learned" in rules:
        # Build stacker inputs X = [p_landmark, p_acoustic]
        X = np.column_stack([pL_arr, pA_arr]).astype(np.float32)
        # OOF probabilities for honest reporting + full-fit model for per-file outputs
        learned_oof, learned_model = fit_learned_stacker_cv(
            X, y_true, seed=args.seed, folds=5, wL=wL, wA=wA
        )

    for rule in rules:
        if rule == "learned" and learned_oof is not None:
            # Use CV probabilities for reporting, but keep final model for per-file table
            fused = learned_oof
            metrics = evaluate_fused(y_true, fused, threshold=args.threshold, name="Fused[learned-CV]")
        else:
            fused = np.array([
                fuse_probabilities(float(pL_arr[i]), float(pA_arr[i]), rule,
                                   wL=wL, wA=wA, bias=args.bias,
                                   learned_model=learned_model if rule == "learned" else None)
                for i in range(len(y_true))
            ], dtype=np.float32)
            metrics = evaluate_fused(y_true, fused, threshold=args.threshold, name=f"Fused[{rule}]")

        results_table.append((rule, metrics["acc"], metrics["precision"], metrics["recall"], metrics["f1"], metrics["f1_macro"]))

    # --- Optional per-file table
    if args.perfile or args.save_csv:
        # Construct a tidy table with raw modality probs, weights, and fused outputs
        rows = []
        for (lp, ap, lbl, key), pL, pA in zip(pairs, pL_arr, pA_arr):
            row = {
                "id": key,
                "label": int(lbl),
                "landmark_csv": lp,
                "acoustic_csv": ap,
                "p_landmark": float(pL),
                "p_acoustic": float(pA),
                "w_landmark": float(wL),
                "w_acoustic": float(wA),
            }
            # Add fused probabilities for each rule
            for rule in rules:
                if rule == "learned" and learned_model is not None:
                    row[f"p_fused_{rule}"] = float(
                        fuse_probabilities(pL, pA, rule, wL=wL, wA=wA, bias=args.bias, learned_model=learned_model)
                    )
                else:
                    row[f"p_fused_{rule}"] = float(
                        fuse_probabilities(pL, pA, rule, wL=wL, wA=wA, bias=args.bias)
                    )
            rows.append(row)

        df_rows = pd.DataFrame(rows)
        if args.perfile:
            with pd.option_context("display.max_colwidth", 120, "display.width", 180):
                print("\nPer-file predictions (head):")
                print(df_rows.head(20).to_string(index=False))
        if args.save_csv:
            outp = Path(args.save_csv)
            outp.parent.mkdir(parents=True, exist_ok=True)
            df_rows.to_csv(outp, index=False)
            print(f"[save] Per-file results written to: {outp.resolve()}")

    # --- Summary of fusion rules
    if results_table:
        print("\n== Fusion summary ==")
        print(f"{'rule':<12} {'acc':>6} {'prec':>6} {'rec':>6} {'f1':>6} {'macroF1':>8}")
        for r, acc, p, rc, f1, f1m in results_table:
            print(f"{r:<12} {acc:6.3f} {p:6.3f} {rc:6.3f} {f1:6.3f} {f1m:8.3f}")

if __name__ == "__main__":
    main()
