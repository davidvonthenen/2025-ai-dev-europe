#!/usr/bin/env python3
"""
Face-Landmark Sarcasm Classifier — Inference-Only

Loads a trained checkpoint (*.pth) that contains:
  - model_state_dict
  - input_size, hidden_size, num_layers, num_classes
  - scaler (sklearn StandardScaler)
  - feature_columns (training-time ordering)

Then scans the standard directory layout:
    <data_root>/test/sarcasm/*.csv
    <data_root>/test/normal/*.csv

For each CSV:
  • computes the same features as training
  • scales with the saved StandardScaler
  • runs the LSTM classifier
Reports:
  • overall accuracy on the test split
  • precision/recall/F1 (pos class = Sarcasm=1)
  • confusion matrix
  • per-file prediction + confidence
"""

# =============================================================================
# Imports & setup
# =============================================================================
import os, glob, math, random, warnings
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, BatchSampler
from torch.serialization import add_safe_globals

warnings.simplefilter("ignore", FutureWarning)
warnings.simplefilter("ignore", UserWarning)

# -----------------------------------------------------------------------------
# Device
# -----------------------------------------------------------------------------
# Prefer Apple Silicon (MPS) → CUDA → CPU. Keeps behavior consistent with the
# training script so tensor device placement remains compatible.
device = torch.device("cpu")
if torch.backends.mps.is_available():
    device = torch.device("mps");  print("[device] Using Apple Silicon MPS")
elif torch.cuda.is_available():
    device = torch.device("cuda"); print("[device] Using CUDA GPU")
else:
    print("[device] Using CPU")

# -----------------------------------------------------------------------------
# Landmarks & (will be) feature schema
# -----------------------------------------------------------------------------
# Canonical 68-point landmark ordering. This ordering dictates the column layout
# and MUST match the training-time schema, which we also load from the checkpoint
# to prevent any drift.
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
    Construct the legacy feature schema used by training:
    order = [all x_*, all y_*, all x_*_vel, all y_*_vel, all x_*_acc, all y_*_acc]
    Magnitudes were not part of this inference path.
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
# This ensures that code paths referencing FEATURE_COLUMNS before checkpoint
# loading still have a sane structure.
FEATURE_COLUMNS: List[str] = _build_legacy_feature_columns(LANDMARK_LABELS)
N_FEATURES: int = len(FEATURE_COLUMNS)

# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------
class LSTMClassifier(nn.Module):
    """
    Lightweight LSTM sequence classifier:
      - Expects padded batch [B, T, N_FEATURES] + lengths [B]
      - Uses pack_padded_sequence so RNN doesn't compute on padding
      - Classification via last hidden state (h_n) → Linear → logits
    """
    def __init__(self, input_size, hidden_size, num_layers, num_classes=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc   = nn.Linear(hidden_size, num_classes)

    def forward(self, x_padded: torch.Tensor, lengths: torch.Tensor):
        # enforce_sorted=False allows arbitrary order; avoids manual sorting.
        packed = nn.utils.rnn.pack_padded_sequence(
            x_padded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (h_n, _) = self.lstm(packed)  # h_n[-1] is final hidden for top layer
        return self.fc(h_n[-1])

# -----------------------------------------------------------------------------
# Feature engineering (same as training; wrapper preserves legacy schema)
# -----------------------------------------------------------------------------
def _ensure_landmark_col(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize landmark column:
      - if 'label' exists, rename → 'landmark'
      - map integer indices to LANDMARK_LABELS when present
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

    Pipeline mirrors training:
      1) Normalize columns; sort by frame; interpolate gaps.
      2) Pivot to wide matrices: x_<label>, y_<label>.
      3) Normalize by anchor (translation) and inter-ocular distance (scale).
      4) Optionally smooth (Savitzky-Golay or centered rolling mean).
      5) Compute velocity/acceleration via first/second difference.
      6) Reindex to 'feature_columns' to guarantee ordering.
    """
    if landmark_labels is None:
        landmark_labels = LANDMARK_LABELS

    def _normalize_landmark_column(df: pd.DataFrame) -> pd.DataFrame:
        """Ensure 'landmark' exists and map numeric codes to labels when possible."""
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
        """
        Prefer Savitzky-Golay (odd window, > polyorder, ≤ sequence length).
        Fall back to a small centered rolling mean when not feasible.
        """
        n = len(df)
        if n < 3:
            return df
        try:
            from scipy.signal import savgol_filter  # type: ignore
            # Ensure a valid odd window w with w > polyorder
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
        # Rolling fallback (odd window, centered)
        w = min(5, n)
        if w % 2 == 0:
            w = max(3, w - 1)
        return df.rolling(window=w, center=True, min_periods=1).mean()

    def _safe_cols(wide: pd.DataFrame, base: str) -> pd.Series:
        """Helpful error if a required column is missing from the wide matrix."""
        if base not in wide.columns:
            raise KeyError(f"Missing required column '{base}' in wide matrix.")
        return wide[base]

    # Tidy → interpolate frames so temporal diffs have consistent cadence.
    df = (
        df_raw.rename(columns={"frame_id": "frame"})
        .pipe(_normalize_landmark_column)
        .sort_values("frame")
        .reset_index(drop=True)
        .set_index("frame")
        .interpolate("linear")
        .reset_index()
    )

    # Long → wide: flatten MultiIndex to single-level columns like 'x_brow_left_2'.
    wide = df.pivot_table(index="frame", columns="landmark", values=["x", "y"])
    wide.columns = [f"{a}_{b}" for (a, b) in wide.columns]

    # Anchor: remove translation using nose_center_base. Scale: inter-ocular distance.
    ax = _safe_cols(wide, f"x_{anchor_label}")
    ay = _safe_cols(wide, f"y_{anchor_label}")
    try:
        lx = _safe_cols(wide, f"x_{left_eye_label}"); ly = _safe_cols(wide, f"y_{left_eye_label}")
        rx = _safe_cols(wide, f"x_{right_eye_label}"); ry = _safe_cols(wide, f"y_{right_eye_label}")
    except KeyError:
        # Robust fallback if outer corners are missing.
        lx = _safe_cols(wide, "x_eye_left_inner");  ly = _safe_cols(wide, "y_eye_left_inner")
        rx = _safe_cols(wide, "x_eye_right_inner"); ry = _safe_cols(wide, "y_eye_right_inner")

    scale = np.sqrt((lx - rx) ** 2 + (ly - ry) ** 2)
    # Guard against zeros/NaNs with interpolation and median fill.
    scale = scale.replace(0, np.nan).interpolate("linear").bfill().ffill().fillna(scale.median() or 1.0)

    xcols = [c for c in wide.columns if c.startswith("x_")]
    ycols = [c for c in wide.columns if c.startswith("y_")]

    # Normalize positions by subtracting anchor and dividing by per-frame scale.
    pos_x = wide[xcols].sub(ax, axis=0).div(scale, axis=0)
    pos_y = wide[ycols].sub(ay, axis=0).div(scale, axis=0)
    pos   = pd.concat([pos_x, pos_y], axis=1)

    # Smooth BEFORE differencing to reduce noise-amplification in finite diffs.
    if use_savgol:
        pos = _savgol_or_rolling(pos)

    # First/second differences → velocity/acceleration.
    vel = pos.diff().fillna(0); vel.columns = [f"{c}_vel" for c in pos.columns]
    acc = vel.diff().fillna(0); acc.columns = [f"{c}_acc" for c in pos.columns]

    # Reindex to fixed schema required by the model (training-time order).
    full = pd.concat([pos, vel, acc], axis=1)
    full = full.interpolate("linear").bfill().ffill()
    if feature_columns is None:
        feature_columns = _build_legacy_feature_columns(landmark_labels)

    full = full.reindex(columns=feature_columns, fill_value=0)
    return full.reset_index()  # restore 'frame' column for debugging if needed

def compute_face_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Wrapper used by inference:
      - normalizes landmark naming
      - enforces FEATURE_COLUMNS derived from the checkpoint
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
    Holds variable-length sequences and labels for batching:
      - seqs: list of np.ndarrays shaped [Ti, N_FEATURES]
      - labels: list[int]
      - lengths cached for efficient bucketing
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
    Buckets sequences by similar lengths and then yields mini-batches.
    For inference we keep shuffle=False to preserve file order when reporting.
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
            bucket.sort(key=lambda idx: self.lengths[idx])
            for j in range(0, len(bucket), self.batch_size):
                yield bucket[j:j+self.batch_size]
    def __len__(self):
        return (len(self.indices) + self.batch_size - 1) // self.batch_size

def pad_collate(batch):
    """
    Pads sequences in a batch to the max length within the batch, returns:
      - padded tensor [B, T*, N_FEATURES] on device
      - labels [B] on device
      - lengths [B] on device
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
    Build a DataLoader using the bucket sampler and pad_collate.
    No shuffling so evaluation order matches printed per-file predictions.
    """
    ds = FaceSeqDataset(seqs, labels)
    sampler = BucketBatchSampler(ds.lengths, batch_size, shuffle=False)
    return DataLoader(ds, batch_sampler=sampler, collate_fn=pad_collate)

# -----------------------------------------------------------------------------
# I/O & inference helpers
# -----------------------------------------------------------------------------
def sequences_from_files(file_paths: List[Path], labels: List[int],
                         scaler: StandardScaler) -> Tuple[List[np.ndarray], List[int]]:
    """
    Load CSVs → compute features → scale features → collect variable-length
    sequences and their labels. Scaling uses the StandardScaler from the checkpoint.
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
    Run inference on a single CSV file and return:
      (predicted_label_string, confidence_of_predicted_label)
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
    Compute standard classification metrics and print a compact report:
      - Accuracy, Precision/Recall/F1 (binary, pos_label=1), Macro F1,
        Confusion matrix, and full classification_report.
    Returns a dict with metrics and raw arrays (y_true/y_pred/y_prob).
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

def load_checkpoint(ckpt_path: str) -> Tuple[nn.Module, StandardScaler]:
    """
    Load a training checkpoint and reconstruct the model + scaler.

    Notes:
      - Uses add_safe_globals so unpickling the saved StandardScaler is allowed.
      - Updates global FEATURE_COLUMNS & N_FEATURES from the checkpoint to ensure
        collate and feature extraction match training-time order and dimensionality.
      - Returns (model, scaler, batch_size) even though the type hint lists two
        items; this mirrors the original behavior and is relied upon by callers.
    """
    # Allow unpickling of StandardScaler inside checkpoint (PyTorch safe-unpickling)
    try:
        add_safe_globals({"StandardScaler": StandardScaler})
    except Exception:
        # add_safe_globals may not exist or may have been set already; safe to continue.
        pass

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    # Recover feature schema & input size (updates globals used by collate/features)
    global FEATURE_COLUMNS, N_FEATURES
    FEATURE_COLUMNS = list(ckpt.get("feature_columns", _build_legacy_feature_columns(LANDMARK_LABELS)))
    N_FEATURES      = int(ckpt.get("input_size", len(FEATURE_COLUMNS)))

    hidden_size = int(ckpt["hidden_size"])
    num_layers  = int(ckpt["num_layers"])
    num_classes = int(ckpt.get("num_classes", 2))

    # Batch size may or may not exist in older checkpoints; default if absent.
    if "batch_size" in ckpt:
        batch_size = int(ckpt["batch_size"])
    else:
        batch_size = 8  # default value

    # Rebuild the model skeleton and load weights.
    model = LSTMClassifier(
        input_size=N_FEATURES,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_classes=num_classes,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    # Reuse training-time StandardScaler for deterministic inference behavior.
    scaler: StandardScaler = ckpt["scaler"]
    return model, scaler, batch_size

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def gather_test_pairs(data_root: str) -> List[Tuple[str, int]]:
    """
    Collect test CSVs under data_root/test/{sarcasm,normal} and attach labels:
      sarcasm → 1, normal → 0. Sort by basename for deterministic order.
    """
    test_sarcasm = glob.glob(os.path.join(data_root, "test", "sarcasm", "*.csv"))
    test_normal  = glob.glob(os.path.join(data_root, "test", "normal",  "*.csv"))
    pairs = [(p, 1) for p in test_sarcasm] + [(p, 0) for p in test_normal]
    # Stable order (optional): keep deterministic listing
    pairs.sort(key=lambda t: os.path.basename(t[0]).lower())
    return pairs

def main():
    """
    Entry point:
      - Parse args, set seeds, load checkpoint (model+scaler+batch size).
      - Gather test set, build DataLoader with length bucketing.
      - Print quick accuracy, then detailed metrics, then per-file predictions.
    """
    import argparse
    parser = argparse.ArgumentParser(description="Inference-only evaluator for Face-Landmark Sarcasm Classifier")
    parser.add_argument("--ckpt", type=str, default="landmark_3_best_h32_L1_lr0.0003_bs8.pth", help="Path to trained checkpoint (.pth)")
    parser.add_argument("--data-root", type=str, default="data", help="Root data dir containing test/{sarcasm,normal}")
    args = parser.parse_args()

    # Repro seeds ensure consistent bucketing and reporting order when applicable.
    random.seed(47); np.random.seed(47); torch.manual_seed(47)

    if not Path(args.ckpt).exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")

    print(f"[load] Checkpoint: {args.ckpt}")
    model, scaler, batch_size = load_checkpoint(args.ckpt)
    model.eval()
    print(f"[model] input={N_FEATURES}  hidden={model.lstm.hidden_size}  layers={model.lstm.num_layers}")

    test_pairs = gather_test_pairs(args.data_root)
    if not test_pairs:
        raise RuntimeError(f"No test CSV files found under {args.data_root}/test/(sarcasm|normal)")

    print("\nTest files:")
    for p, lbl in test_pairs:
        cls = "Sarcasm" if lbl == 1 else "Normal "
        print(f"  • {os.path.basename(p):40s} [{cls}]")

    # Build (seq,label) buffers using the checkpoint's scaler.
    te_paths = [p for p, _ in test_pairs]
    te_lbls  = [l for _, l in test_pairs]
    te_seqs, te_lbls = sequences_from_files(te_paths, te_lbls, scaler)
    test_dl = make_dataloader(te_seqs, te_lbls, batch_size)

    # Quick accuracy (mirrors the training script's flow).
    model.eval(); preds, gold = [], []
    with torch.no_grad():
        for xb, yb, ln in test_dl:
            preds.append(model(xb, ln).argmax(1).cpu())
            gold.append(yb.cpu())
    test_acc = accuracy_score(torch.cat(gold), torch.cat(preds))
    print(f"\n>> Test accuracy: {test_acc:.3f}")

    # Detailed report (precision/recall/F1, macro F1, confusion matrix, etc.).
    _ = evaluate_and_report(model, test_dl, "Test")

    # Per-file predictions (human-auditable outputs for each CSV).
    print(">> Per-file predictions:")
    for csv_path, lbl in test_pairs:
        pred, conf = predict_csv(model, scaler, csv_path)
        label_name = "Sarcasm" if lbl == 1 else "Normal"
        print(f"  {os.path.basename(csv_path):40s} → pred={pred:7s}  conf={conf:0.3f}  (true={label_name})")

if __name__ == "__main__":
    main()
