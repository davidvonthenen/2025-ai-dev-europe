#!/usr/bin/env python3
"""
Voice-based Sarcasm-vs-Normal classifier with
- PCA / prosodic feature extraction
- CNN + LSTM hybrid network
- Hyper-parameter grid-search with LR scheduling
- Fixed, leakage-free train/val/test splitting
- Stable feature schema saved to checkpoint (order + scaler stats)
- Time-only pooling in the CNN (downsample factor ~4 in time)

This file contains the **inference / evaluation** path:
- Reconstructs the model architecture exactly as trained
- Restores weights + feature schema + scaler stats + token vocabularies
- Applies the *same* scaling/column ordering to evaluation CSVs
- Runs batched evaluation (`test_model`) and per-file single-CSV inference
"""

###############################################################################
# 1. Imports & global config, Device Selection
###############################################################################
import os, glob, random, itertools, warnings, math
import shutil
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as Fnn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)
from sklearn.preprocessing import StandardScaler

import matplotlib.pyplot as plt  # (import present for parity; not used directly here)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Device selection
# Prefer MPS (Apple Silicon), then CUDA, then CPU. This mirrors the training
# behavior so evaluation matches the expected numerical kernels when possible.
device = torch.device("cpu")
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print(">> Using Apple-Silicon MPS")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    print(">> Using CUDA GPU")
else:
    print(">> Using CPU")

###############################################################################
# 2. Experiment-level constants / hyper-parameter grid
###############################################################################
# Columns used to discover/align feature schemas across CSVs.
# In inference we **do not** discover the schema; we reuse the saved schema
# from the checkpoint. These constants are kept for Dataset compatibility.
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
    """Helper: tag each file path with its integer label.

    Returns
    -------
    list[tuple[str,int]] : [(path, lbl), ...]
    """
    return [(f, label) for f in file_list]


def clamp_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Clip outliers on known columns for stability.

    Rationale
    ---------
    Feature extractors may emit extreme values due to noise/VOX issues.
    Clamping reduces the influence of such outliers on the scaler and the net.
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

    Why a shim?
    ----------
    We only need transform-time behavior; fitting is forbidden on eval data.
    This provides a drop-in object with the minimal interface used by the Dataset.
    """
    if mean is None or scale is None:
        return None

    class _SavedScaler:
        def __init__(self, m, s):
            self.mean_ = np.asarray(m, dtype=np.float32)
            self.scale_= np.asarray(s, dtype=np.float32)
        def transform(self, X):
            # Avoid division by zero if any scale term is 0 (defensive).
            safe_scale = np.where(self.scale_ == 0, 1.0, self.scale_)
            return (X - self.mean_) / safe_scale

    return _SavedScaler(mean, scale)


###############################################################################
# 4. Dataset Class with Global Feature Schema + Global Scaling
###############################################################################
class SarcasmNormalCsvDataset(Dataset):
    """
    Custom Torch Dataset that:
      - Discovers a *stable* feature column schema across CSVs (union, lexical order).
      - Loads each CSV, aligns to that schema (fill missing with 0), and stacks all frames.
      - Fits/uses a single StandardScaler (training only; reused for val/test).
      - Encodes word/seq tokens to integer IDs, preserving batch-level temporal order.
      - Pads time axis to multiple of 4 (for 2-stage time pooling).

    In **inference** usage:
    -----------------------
    • We pass `feature_columns` + scaler shim built from checkpoint stats.
    • That prevents accidental schema re-discovery or refitting (data leakage).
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
        word_col : str
            Column storing recognized word token per frame (may be '-').
        word_seq_col : str
            Column with sequence tags (e.g., START/CONTINUE/'-').
        word_to_idx, seq_to_idx : dict, optional
            Token vocabularies (must be supplied at inference for consistency).
        scaler : StandardScaler-like, optional
            Object exposing `.transform(X)` with saved mean/scale stats.
        feature_columns : list[str], optional
            The *exact* feature schema discovered at training time.
        do_augmentation : bool
            Unused here (kept for API parity).
        """
        super().__init__()
        self.csv_label_pairs = csv_label_pairs
        self.feature_prefixes = feature_prefixes
        self.additional_cols = additional_cols if additional_cols is not None else list(DEFAULT_ADDITIONAL_COLS)
        self.word_col = word_col
        self.word_seq_col = word_seq_col
        self.do_augmentation = do_augmentation

        # Build word & seq vocabularies if not provided (training builds them).
        self.word_to_idx = word_to_idx if word_to_idx else {}
        self.seq_to_idx  = seq_to_idx  if seq_to_idx  else {}

        # 1) Discover feature schema (if not supplied)
        #    For inference we *expect* a provided schema; this fallback is present
        #    for completeness/testing, but isn't used in the typical path.
        self.feature_columns = feature_columns or self._discover_feature_schema()

        # 2) Pass 1: gather rows across all CSVs for scaler fitting (train only)
        #    In inference, `scaler` should already be provided (shim); if not,
        #    we fit here as a last resort (not recommended).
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
        """Union feature columns matching prefixes + curated names, lexicographically sorted.

        Also collects word/seq tokens to build vocabularies if none are supplied.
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
        """Collect aligned feature matrices (T, F) to fit a global scaler."""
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
        Load each CSV, apply alignment/scaling/tokenization, and pad to T%4==0.
        Stores tuples of (feats_np, word_ids_np, seq_ids_np, label) for retrieval.
        """
        for csv_path, label in self.csv_label_pairs:
            df = pd.read_csv(csv_path)

            # Sort by time for consistent temporal modeling downstream.
            if "time_sec" in df.columns:
                df = df.sort_values(by="time_sec", ascending=True)

            df.replace([np.inf, -np.inf], np.nan, inplace=True)
            df.fillna(0, inplace=True)
            df = clamp_columns(df)

            # Features: stable order, zeros for missing columns.
            feats_np = df.reindex(columns=self.feature_columns, fill_value=0).values.astype(np.float32)

            # Apply *global* scaling (from training), not per-utterance.
            if self.scaler is not None:
                shape_orig = feats_np.shape
                feats_np = feats_np.reshape(-1, shape_orig[-1])
                feats_np = self.scaler.transform(feats_np)
                feats_np = feats_np.reshape(shape_orig)

            # Encode tokens (unknowns → 0). Absent columns yield zeros.
            if self.word_col in df.columns:
                word_ids = [self.word_to_idx.get(str(w), 0) for w in df[self.word_col].values]
            else:
                word_ids = [0] * len(df)
            if self.word_seq_col in df.columns:
                seq_ids  = [self.seq_to_idx.get(str(s), 0) for s in df[self.word_seq_col].values]
            else:
                seq_ids  = [0] * len(df)

            # Pad time to multiple of 4 (compatible with two (2,1) time pools).
            feats_np, word_ids_np, seq_ids_np = self._pad_to_multiple_of_4(
                feats_np,
                np.array(word_ids, dtype=np.int64),
                np.array(seq_ids, dtype=np.int64)
            )

            self.data.append((feats_np, word_ids_np, seq_ids_np, label))

    def _pad_to_multiple_of_4(self, feats, word_ids, seq_ids):
        """
        Ensure T % 4 == 0 by zero-padding features and aligned token arrays.
        Required due to two time-only max pooling layers (kernel_size=(2,1)).
        """
        T = feats.shape[0]
        remainder = T % 4
        if remainder == 0:
            return feats, word_ids, seq_ids

        needed = 4 - remainder

        # Pad feats (shape: (T, D)) and token sequences to equal new T.
        pad_feats = np.zeros((needed, feats.shape[1]), dtype=feats.dtype)
        feats = np.concatenate([feats, pad_feats], axis=0)
        pad_w = np.zeros((needed,), dtype=word_ids.dtype)
        pad_s = np.zeros((needed,), dtype=seq_ids.dtype)
        word_ids = np.concatenate([word_ids, pad_w], axis=0)
        seq_ids  = np.concatenate([seq_ids,  pad_s], axis=0)
        return feats, word_ids, seq_ids

    def _build_word_dict(self, word_set):
        """
        Build dictionary from words to integer IDs.
        Reserve 0 for unknown/'-'; enumerate others in sorted order.
        """
        cleaned = sorted(word_set - {"-"})
        w2i = {"-": 0}
        for i, w in enumerate(cleaned, start=1):
            w2i[w] = i
        return w2i

    def _build_seq_dict(self, seq_set):
        """
        Build dictionary for word_seq tags: e.g., '-', 'START', 'CONTINUE'.
        0 is not reserved here; full enumeration in sorted order.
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
        Retrieve a single utterance as tensors:
          feats_tensor : (T, F)
          word_ids_tensor : (T,)
          seq_ids_tensor  : (T,)
          label_tensor    : scalar (0/1)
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
    Batch a list of variable-length utterances by zero-padding to the max length.

    Notes
    -----
    • Each element has already been padded to T%4==0 by the Dataset.
    • We compute `lengths` before padding to allow LSTM packing in the model.
    • Output shapes:
        acoustic_batch : (B, T_max, F)
        word_batch     : (B, T_max)
        seq_batch      : (B, T_max)
        labels         : (B,)
        lengths        : (B,)
    """
    lengths = [b[0].size(0) for b in batch]
    max_len = max(lengths)
    B = len(batch)
    acoustic_dim = batch[0][0].size(1)

    # Allocate and fill right-aligned (front-padded) tensors.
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
    CNNLSTMClassifier
    -----------------
    A hybrid architecture with:
      - A CNN front-end operating in (time x feature) space for each utterance
        (with 2D pooling to downsample time dimension).
      - An LSTM back-end that takes the CNN outputs plus embeddings for words/seq tags.
      - Outputs a binary classification (Sarcasm vs Normal).

    Forward path overview
    ---------------------
    1) Convolution + (2,1) max-pooling twice → reduce time by ~4×, keep features.
    2) Summarize "word" and "seq" tokens using the same downsample factor
       (take the last token in each temporal window), embed them, and concatenate
       with CNN features per downsampled time step.
    3) Run an LSTM over downsampled time; take last valid step; MLP → logits.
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

        # 2-stage CNN with time-only pooling: kernel_size=(2,1) halves T each time.
        self.cnn = nn.Sequential(
            nn.Conv2d(1, cnn_filters, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2,1)),

            nn.Conv2d(cnn_filters, cnn_filters * 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2,1)),
        )

        # Embedding layers for auxiliary token streams aligned to frames.
        self.word_emb = nn.Embedding(num_embeddings=vocab_size, embedding_dim=word_emb_dim)
        self.seq_emb  = nn.Embedding(num_embeddings=seq_tag_size, embedding_dim=seq_emb_dim)

        # Compute post-CNN dimensions with a dummy tensor (avoids hard-coding).
        dummy_time = 16
        x_dummy = torch.randn(1, 1, dummy_time, num_features)
        with torch.no_grad():
            out_dummy = self.cnn(x_dummy)
        c_out = out_dummy.size(1)
        t_out = out_dummy.size(2)
        f_out = out_dummy.size(3)
        cnn_out_dim = c_out * f_out  # flatten channel x feature

        # LSTM input = [CNN flattened features | word_emb | seq_emb]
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

        # Small MLP head → logits
        self.fc1 = nn.Linear(lstm_output_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

        # Will be attached by training/inference harness:
        # self.word_to_idx, self.seq_to_idx, self.feature_columns
        # self.scaler_mean, self.scaler_scale

    def forward(self, acoustic, words, seqs, lengths=None):
        """Compute per-utterance logits.

        Parameters
        ----------
        acoustic : FloatTensor (B, T, F)
        words    : LongTensor  (B, T)
        seqs     : LongTensor  (B, T)
        lengths  : LongTensor  (B,) original unpadded lengths

        Returns
        -------
        logits : FloatTensor (B, num_classes)
        """
        B, T, F = acoustic.shape
        # CNN expects (B, 1, T, F); we then flatten (C, F) into one feature dim.
        x = self.cnn(acoustic.unsqueeze(1))         # (B, C, T', F')
        c_out, t_out, f_out = x.shape[1], x.shape[2], x.shape[3]
        x = x.permute(0, 2, 1, 3).reshape(B, t_out, c_out * f_out)

        # Effective temporal downsample factor (~4 for two (2,1) pools).
        downsample = max(1, T // t_out)

        # Summarize tokens across the same stride: pick the *last* token in each
        # window [s, s+downsample). Handle off-by-one vs. t_out via clip/repeat.
        def group_tokens(token_batch):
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

        # Concatenate embeddings with CNN features along the feature axis.
        ws = torch.cat([self.word_emb(w_g), self.seq_emb(s_g)], dim=-1)
        lstm_in = torch.cat([x, ws], dim=-1)

        # LSTM over downsampled time. Use packing to ignore padded steps.
        if self.use_pack_sequence and lengths is not None:
            lengths_down = torch.clamp(lengths // downsample, min=1, max=t_out).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                lstm_in, lengths_down, batch_first=True, enforce_sorted=False)
            out, _ = self.lstm(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
            # Gather last valid timestep for each sequence.
            last = torch.stack([out[i, l-1] for i, l in enumerate(lengths_down)])
        else:
            out, _ = self.lstm(lstm_in)
            last = out[:, -1]

        # MLP head → logits
        z = Fnn.relu(self.fc1(last))
        z = Fnn.dropout(z, p=self.dropout, training=self.training)
        return self.fc2(z)



def test_model(model: CNNLSTMClassifier, test_loader, split_name: str = "Test"):
    """Evaluate a (restored) model on a DataLoader and print a concise report.

    Metrics include Accuracy, Precision/Recall/F1 for positive class (1=Sarcasm),
    Macro F1, and the confusion matrix. Also returns raw y_true/y_pred/y_prob for
    downstream fusion/analysis.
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

    # Flatten properly (prob_chunks is a list of arrays; concatenate to (N,))
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    y_prob = np.concatenate(prob_chunks, axis=0).astype(np.float32) if prob_chunks else np.array([], dtype=np.float32)

    acc = accuracy_score(y_true, y_pred)

    # Positive class = 1 (Sarcasm). zero_division=0 to avoid warnings in edge cases.
    p_bin, r_bin, f1_bin, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    # Macro averages treat classes equally (robust for class imbalance).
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
    """Pad a (T, F) feature array to the next multiple of 4 rows with zeros."""
    rem = len(arr) % 4
    return arr if rem == 0 else np.vstack([arr, np.zeros((4 - rem, arr.shape[1]), arr.dtype)])


def _apply_saved_scaler(arr: np.ndarray, mean: Optional[np.ndarray], scale: Optional[np.ndarray]) -> np.ndarray:
    """Apply saved StandardScaler statistics (mean/scale) robustly."""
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

    Returns
    -------
    (pred_label_str, confidence_float)
      pred_label_str ∈ {"Sarcasm", "Normal"}
      confidence_float = predicted probability for the chosen class
    """
    # Load + sanitize numeric extremes; keep frame order.
    df = pd.read_csv(csv_path).replace([np.inf, -np.inf], 0).fillna(0)
    if "time_sec" in df.columns:
        df = df.sort_values("time_sec")
    df = clamp_columns(df)

    # Saved column order is *mandatory* to ensure consistent feature mapping.
    feat_cols = getattr(model, "feature_columns", None)
    if not feat_cols:
        raise RuntimeError("Model is missing feature_columns; cannot infer consistently.")

    # Align to training schema; fill missing with zeros
    feats = df.reindex(columns=feat_cols, fill_value=0).values.astype(np.float32)

    # Scale with saved mean/scale
    feats = _apply_saved_scaler(feats, getattr(model, "scaler_mean", None), getattr(model, "scaler_scale", None))

    feats = pad_to_multiple_of_4(feats)
    T = feats.shape[0]

    # Word/seq tokens aligned to frames (pad to T so shapes match).
    words = list(df.get(word_col, ["-"] * len(df))) + ["-"] * (T - len(df))
    seqs  = list(df.get(seq_col, ["-"] * len(df)))  + ["-"] * (T - len(df))
    wids  = [model.word_to_idx.get(str(w), 0) for w in words[:T]]
    sids  = [model.seq_to_idx.get(str(s), 0) for s in seqs[:T]]

    # Prepare tensors and run a 1-utterance forward pass.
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
def train_with_params(data_root: str,
                      test_pairs:  List[Tuple[str,int]],
                      ) -> Dict[str, Any]:
    """
    Inference harness (name kept for parity with training script).

    Steps
    -----
    1) Load the chosen checkpoint file (weights + metadata).
    2) Build a scaler shim from saved (mean, scale).
    3) Construct the Test Dataset locked to TRAINING schema/vocab/scaler.
    4) Recreate the model architecture exactly and load weights.
    5) Evaluate on the Test set; print per-file predictions as an audit trail.
    """
    # Load checkpoint (frozen model for inference)
    ckpt_name = "acoustic_5_best_h128_L1_lr0.001_bs32.pth"
    ckpt = torch.load(ckpt_name, map_location=device, weights_only=False)

    # Build a scaler shim from saved statistics so dataset applies the SAME scaling
    saved_scaler = build_saved_scaler(ckpt.get("scaler_mean", None), ckpt.get("scaler_scale", None))

    # Construct test dataset aligned to TRAINING schema + vocab; NO schema/scaler discovery on test.
    test_ds  = SarcasmNormalCsvDataset(
        test_pairs,
        word_to_idx=ckpt.get("word_to_idx") or {"-": 0},
        seq_to_idx=ckpt.get("seq_to_idx")  or {"-": 0},
        scaler=saved_scaler,
        feature_columns=ckpt.get("feature_columns")
    )

    test_dl  = DataLoader(test_ds, 32, shuffle=False, collate_fn=utterance_collate_fn)

    # Recreate model exactly as trained (mirror hyperparameters from checkpoint).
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

    # Evaluate
    test_metrics = test_model(model, test_dl)

    # Per-test-file inference printout (useful for debugging and auditability)
    print(f">> Test accuracy: {test_metrics['acc'] * 100:.2f}%")
    print(">> Per-file predictions:")
    for csv_path, lbl in test_pairs:
        pred, conf = infer_single_csv(csv_path, model, device)
        print(f"  {os.path.basename(csv_path):40s} → pred={pred:7s}  conf={conf:0.3f}  "
              f"(true={'Sarcasm' if lbl else 'Normal'})")

    # Return a tidy summary so the driver can log it
    return {
        "model": model,
        "ckpt_name": ckpt_name,
        "test": test_metrics,
    }

# -----------------------------------------------------------------
# 9. Grid-search driver
# -----------------------------------------------------------------
def grid_search_experiments(data_root="data"):
    """Driver that collects Test CSVs and runs the inference harness."""
    test_sarcasm_files=glob.glob(os.path.join(data_root, "test", "sarcasm","*.csv"))
    test_normal_files =glob.glob(os.path.join(data_root, "test", "normal","*.csv"))
    test_pairs  = make_label_pairs(test_sarcasm_files,1)+make_label_pairs(test_normal_files,0)

    train_with_params(data_root, test_pairs)


# -----------------------------------------------------------------
# 10. Main - chooses grid-search by default
# -----------------------------------------------------------------
if __name__=="__main__":
    # Seed core RNGs for deterministic file ordering and any incidental ops.
    random.seed(47); np.random.seed(47); torch.manual_seed(47)
    grid_search_experiments("data")
