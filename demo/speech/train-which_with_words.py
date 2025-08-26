#!/usr/bin/env python3
"""
Voice-based Sarcasm-vs-Normal classifier with
- PCA / prosodic feature extraction
- CNN + LSTM hybrid network
- Hyper-parameter grid-search with LR scheduling
- Fixed, leakage-free train/val/test splitting
- Stable feature schema saved to checkpoint (order + scaler stats)
- Time-only pooling in the CNN (downsample factor ~4 in time)

High-level flow
---------------
1) Files are organized under data/{train,validate,test}/{sarcasm,normal}/*.csv.
2) The training Dataset discovers a *global* feature schema (union of columns
   matching known prefixes + curated columns), fits a single StandardScaler on
   all training frames, and builds small vocabularies for word/seq tokens.
3) Validation/Test Datasets reuse the discovered schema, vocab, and scaler to
   prevent train→eval leakage and to guarantee consistent feature ordering.
4) A CNN front-end downsamples along *time only* via (2,1) max-pools twice
   (≈ /4). Word/seq tokens are summarized using the same downsample stride and
   embedded, then concatenated with CNN features and fed to an LSTM.
5) Training monitors validation loss with a significance-aware improvement
   check; on improvement, a rich checkpoint is written containing model weights
   *and* schema/scaler/vocab metadata to enable consistent inference later.
6) Grid search sweeps a compact space (hidden size, LSTM layers, LR, batch size),
   evaluates on validation and test splits, logs per-file predictions, and
   copies the best-performing checkpoint aside with its score in the filename.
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

import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Device selection prefers MPS on Apple Silicon, then CUDA, then CPU.
# This is intentionally simple and prints what backend is used.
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
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.6, 0.2, 0.2

# Grid-search space over core LSTM/CNN training knobs.
param_grid = {
    "hidden_size":   [128],
    "num_layers":    [1],
    "learning_rate": [0.001],
    "batch_size":    [32],
}

MAX_EPOCHS = 50
VAL_PATIENCE_DEFAULT = 3  # early-stop patience on **validation-loss** only

# --- knobs you can tune if needed ---
WEIGHT_DECAY = 5e-4            # encourages smaller weights / better generalization
MIN_DELTA_ABS = 1e-4           # minimal absolute improvement required
MIN_DELTA_REL = 2e-3           # and minimal relative (~0.2%) improvement required
SCHED_FACTOR  = 0.5            # LR is halved when plateauing on val loss
SCHED_PATIENCE= 2              # epochs to wait before reducing LR
SCHED_THRESH  = 1e-3           # ignore tiny val-loss wiggles when plateau-checking

# Feature schema discovery uses prefixes + a curated list of prosodic/formant features.
DEFAULT_FEATURE_PREFIXES = ("pca_", "mfcc_mean_", "mfcc_var_", "cep_mean_", "cep_var_")
DEFAULT_ADDITIONAL_COLS = [
    "pitch_hz", "energy", "spec_bw", "jitter", "shimmer", "hnr",
    "f1_mean", "f1_std", "f2_mean", "f2_std",
    "f3_mean", "f3_std", "f4_mean", "f4_std",
    "word_dur",
]

def improved(curr: float, best: float) -> bool:
    """Return True if `curr` is meaningfully better (lower) than `best`.

    This uses both an absolute and a relative threshold to avoid
    saving checkpoints on numerically insignificant fluctuations.
    """
    if not math.isfinite(best):
        return True  # first finite value beats inf
    min_delta = max(MIN_DELTA_ABS, MIN_DELTA_REL * max(abs(best), 1e-8))
    return (best - curr) > min_delta


###############################################################################
# 3. Utility helpers
###############################################################################
def split_data_files_per_2_class(files, ratio):
    """
    Shuffles and splits a list of file paths into two parts (prefix/suffix)
    according to the given ratio. Despite the name, it is not class-aware.
    """
    files = files[:]  # copy
    random.shuffle(files)
    total     = len(files)
    split_end = int(ratio * total)
    return files[:split_end], files[split_end:]

def split_data_files_per_3_class(files, train_ratio, val_ratio, test_ratio):
    """
    Shuffles and splits a list of file paths into train / val / test.
    Despite the name, this function is also not class-aware; callers
    should build per-class lists and then label them explicitly.
    """
    files = files[:]  # copy
    random.shuffle(files)
    total     = len(files)
    train_end = int(train_ratio * total)
    val_end   = train_end + int(val_ratio * total)
    return files[:train_end], files[train_end:val_end], files[val_end:]

def make_label_pairs(file_list: List[str], label: int):
    """Helper: [(path, lbl), ...] pairs used to build Datasets and minibatches."""
    return [(f, label) for f in file_list]


def clamp_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Clip outliers on known columns for stability.

    These bounds keep extreme values (often outliers or extraction artifacts)
    from overwhelming the scaler and the network. Columns are only clipped
    if present in the DataFrame.
    """
    if "pitch_hz" in df.columns: df["pitch_hz"] = df["pitch_hz"].clip(0, 2000)
    if "spec_bw"  in df.columns: df["spec_bw"]  = df["spec_bw"].clip(0, 8000)
    if "jitter"   in df.columns: df["jitter"]   = df["jitter"].clip(0, 1.0)
    if "shimmer"  in df.columns: df["shimmer"]  = df["shimmer"].clip(0, 1.0)
    if "word_dur" in df.columns: df["word_dur"] = df["word_dur"].clip(0, 5.0)
    return df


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

    Design notes
    ------------
    • The training instance (scaler=None) performs a first pass over all training
      CSVs to fit a single StandardScaler on *all frames*, not utterance-wise,
      which yields a stable global normalization.
    • Validation/Test instances receive the training instance's schema/vocab/scaler
      to avoid data leakage and to ensure feature ordering is identical across splits.
    • Padding to a multiple of 4 guarantees divisibility for two (2,1) max-pool ops.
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
            Name of the column that stores the recognized word token.
        word_seq_col : str
            Name of the column that indicates whether it's START/CONTINUE/'-'.
        word_to_idx : dict, optional
            Mapping of words -> integer IDs (for embeddings). If None, built here.
        seq_to_idx : dict, optional
            Mapping of sequence tags -> integer IDs. If None, built here.
        do_augmentation : bool
            If True, performs simple feature-level augmentation by random scaling.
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
        #    Only the training Dataset will proceed to fit; val/test receive scaler.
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
        """Union feature columns across CSVs, filtered by known prefixes
        plus curated columns, then sort lexicographically for stability.

        Also collects unique tokens for word/seq columns to build small
        vocabularies, assigning '-' → 0 for words and enumerating seq tags.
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

            # Keep only columns matching configured feature prefixes,
            # then enrich with additional curated columns if present.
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

        # Stable lexical order across all files guarantees same index→feature mapping.
        return sorted(col_union)

    def _collect_rows_for_scaler(self) -> List[np.ndarray]:
        """Collect (T, F) arrays from each CSV aligned to the discovered schema.

        These are stacked to fit a *global* StandardScaler on all training frames.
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
        """
        for csv_path, label in self.csv_label_pairs:
            df = pd.read_csv(csv_path)

            # Ensure temporal order: some features are time-based; preserving
            # ordering helps both CNN (time conv) and LSTM (sequence modeling).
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

            # Optional lightweight augmentation could be enabled here (commented)
            # to simulate small multiplicative noise at the feature level.

            # Encode tokens (unknowns/absences map to 0)
            if self.word_col in df.columns:
                word_ids = [self.word_to_idx.get(str(w), 0) for w in df[self.word_col].values]
            else:
                word_ids = [0] * len(df)
            if self.word_seq_col in df.columns:
                seq_ids  = [self.seq_to_idx.get(str(s), 0) for s in df[self.word_seq_col].values]
            else:
                seq_ids  = [0] * len(df)

            # Pad time to multiple of 4 to remain compatible with two (2,1) pools.
            feats_np, word_ids_np, seq_ids_np = self._pad_to_multiple_of_4(
                feats_np,
                np.array(word_ids, dtype=np.int64),
                np.array(seq_ids, dtype=np.int64)
            )

            self.data.append((feats_np, word_ids_np, seq_ids_np, label))

    def _pad_to_multiple_of_4(self, feats, word_ids, seq_ids):
        """
        _pad_to_multiple_of_4(feats, word_ids, seq_ids)
        -----------------------------------------------
        Ensures the time dimension T is a multiple of 4 by zero-padding
        (important for a CNN with 2 levels of pooling).

        Returns
        -------
        feats, word_ids, seq_ids : np.array
            Padded arrays in time dimension if needed.
        """
        T = feats.shape[0]
        remainder = T % 4
        if remainder == 0:
            return feats, word_ids, seq_ids

        needed = 4 - remainder

        # Pad feats (shape: (T, D)) and the aligned token arrays.
        pad_feats = np.zeros((needed, feats.shape[1]), dtype=feats.dtype)
        feats = np.concatenate([feats, pad_feats], axis=0)
        pad_w = np.zeros((needed,), dtype=word_ids.dtype)
        pad_s = np.zeros((needed,), dtype=seq_ids.dtype)
        word_ids = np.concatenate([word_ids, pad_w], axis=0)
        seq_ids  = np.concatenate([seq_ids,  pad_s], axis=0)
        return feats, word_ids, seq_ids

    def _build_word_dict(self, word_set):
        """
        _build_word_dict(word_set)
        --------------------------
        Builds a dictionary from words to integer IDs.
        0 => unknown/'-'

        Returns
        -------
        dict
            word -> integer ID
        """
        # Remove '-' from the set so it can be assigned 0
        cleaned = sorted(word_set - {"-"})
        w2i = {"-": 0}
        for i, w in enumerate(cleaned, start=1):
            w2i[w] = i
        return w2i

    def _build_seq_dict(self, seq_set):
        """
        _build_seq_dict(seq_set)
        ------------------------
        Build dictionary for word_seq: e.g. '-', 'START', 'CONTINUE'
        0 => unknown or '-'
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
        Retrieves the (feats_tensor, word_ids_tensor, seq_ids_tensor, label_tensor)
        for a given utterance index. Shapes: (T, F), (T,), (T,), (), respectively.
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
    utterance_collate_fn(batch)
    ---------------------------
    Collate function to combine a list of samples into a batch for the DataLoader.

    Each item in batch = (feats_tensor, word_ids, seq_ids, label).
    We zero-pad to the maximum sequence length in the batch if needed, but in this
    pipeline, each utterance has already been padded to a multiple of 4. So we just
    align them to the largest T in the batch.

    Returns
    -------
    acoustic_batch : (B, T_max, F) FloatTensor
    word_batch : (B, T_max) LongTensor
    seq_batch : (B, T_max) LongTensor
    labels : (B,) LongTensor
    lengths : (B,) LongTensor
        The original length of each utterance (before padding).
    """
    lengths = [b[0].size(0) for b in batch]
    max_len = max(lengths)
    B = len(batch)
    acoustic_dim = batch[0][0].size(1)

    # Pre-allocate padded tensors; zeros correspond to padded timesteps/tokens.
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

    The forward pass handles:
      1) Convolution + pooling layers => downsample time dimension by factor of ~4
      2) Summarize the "word" and "seq" tokens over the same downsample factor
      3) LSTM => final hidden => fully connected layer => logits

    Implementation notes
    --------------------
    • 2D CNN treats features as a spatial dimension. Pooling uses kernel_size=(2,1)
      so only time is reduced; feature axes are preserved for better temporal encoding.
    • Post-CNN dimensionality is computed using a dummy tensor to stay robust to
      future architectural changes (no hard-coded sizes).
    • Token summarization groups frames according to the CNN's effective stride and
      selects the *last* frame's token in each group (a causal-ish choice).
    • If packing is enabled, lengths are downsampled to match the CNN time steps.
    """

    def __init__(
        self,
        num_features: int,
        cnn_filters: int = 32,
        hidden_size: int = 128,
        num_layers: int = 2,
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

        # Embeddings for auxiliary token streams aligned to frames.
        self.word_emb = nn.Embedding(num_embeddings=vocab_size, embedding_dim=word_emb_dim)
        self.seq_emb  = nn.Embedding(num_embeddings=seq_tag_size, embedding_dim=seq_emb_dim)

        # Determine post-CNN dims using a dummy forward to avoid manual calc.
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

        # Final classification layers operate on the last valid LSTM timestep.
        self.fc1 = nn.Linear(lstm_output_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

        # Will be attached by training code:
        # self.word_to_idx, self.seq_to_idx, self.feature_columns
        # self.scaler_mean, self.scaler_scale

    def forward(self, acoustic, words, seqs, lengths=None):
        """
        Forward pass
        ------------
        acoustic : (B, T, F)
        words    : (B, T) token ids
        seqs     : (B, T) sequence tag ids
        lengths  : (B,) original (unpadded) lengths

        Returns logits of shape (B, num_classes).
        """
        B, T, F = acoustic.shape
        # CNN expects (B, C=1, T, F); pools reduce T only → T' ≈ T/4.
        x = self.cnn(acoustic.unsqueeze(1))         # (B, C, T', F')
        c_out, t_out, f_out = x.shape[1], x.shape[2], x.shape[3]
        x = x.permute(0, 2, 1, 3).reshape(B, t_out, c_out * f_out)

        # Downsample factor in time: map original T → CNN time steps T'
        downsample = max(1, T // t_out)

        # Summarize token streams across CNN's time stride by selecting the last
        # frame's token within each downsample window. Handles small off-by-one
        # discrepancies by clipping or repeating the last token as needed.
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

        # Concatenate CNN features with embeddings of summarized tokens.
        ws = torch.cat([self.word_emb(w_g), self.seq_emb(s_g)], dim=-1)
        lstm_in = torch.cat([x, ws], dim=-1)

        # LSTM over downsampled time axis; pack sequences to skip padding work.
        if self.use_pack_sequence and lengths is not None:
            lengths_down = torch.clamp(lengths // downsample, min=1, max=t_out).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                lstm_in, lengths_down, batch_first=True, enforce_sorted=False)
            out, _ = self.lstm(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
            # Gather last valid timestep per sequence.
            last = torch.stack([out[i, l-1] for i, l in enumerate(lengths_down)])
        else:
            out, _ = self.lstm(lstm_in)
            last = out[:, -1]

        # Small MLP head to logits.
        z = Fnn.relu(self.fc1(last))
        z = Fnn.dropout(z, p=self.dropout, training=self.training)
        return self.fc2(z)

###############################################################################
# 7. Training / evaluation helpers
###############################################################################
def train_model(model,
                train_loader,
                val_loader,
                learning_rate: float,
                num_epochs: int,
                checkpoint_path: str,
                val_patience: int = VAL_PATIENCE_DEFAULT):
    """
    Train the model with early stopping on validation loss only.
    Learning rate is reduced on plateau (val loss), and checkpoints
    are written only when validation loss improves *significantly*
    (per `improved()` absolute/relative thresholding).
    """
    criterion = nn.CrossEntropyLoss()
    optim     = torch.optim.AdamW(model.parameters(),
                                  lr=learning_rate,
                                  weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optim, mode='min', factor=SCHED_FACTOR,
                    patience=SCHED_PATIENCE, threshold=SCHED_THRESH)

    best_val_loss   = float('inf')
    no_improve_val  = 0

    train_losses, val_losses = [], []

    for epoch in range(1, num_epochs + 1):
        # ---- training ----
        model.train()
        total = 0.0
        for ac, wd, sd, y, len_ in train_loader:
            ac, wd, sd, y, len_ = [t.to(device) for t in (ac, wd, sd, y, len_)]
            optim.zero_grad()
            out   = model(ac, wd, sd, len_)
            loss  = criterion(out, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)  # stabilize updates
            optim.step()
            total += loss.item()
        avg_train = total / max(1, len(train_loader))
        train_losses.append(avg_train)

        # ---- validation ----
        model.eval()
        vtotal = 0.0
        with torch.no_grad():
            for ac, wd, sd, y, len_ in val_loader:
                ac, wd, sd, y, len_ = [t.to(device) for t in (ac, wd, sd, y, len_)]
                vtotal += nn.CrossEntropyLoss()(model(ac, wd, sd, len_), y).item()
        avg_val = vtotal / max(1, len(val_loader))
        val_losses.append(avg_val)

        # Step LR scheduler on validation loss
        scheduler.step(avg_val)

        print(f"Epoch {epoch:02d}/{num_epochs}  train={avg_train:.4f}  val={avg_val:.4f}  "
              f"lr={optim.param_groups[0]['lr']:.2e}")

        # detect improvement before updating bests
        val_improved = improved(avg_val, best_val_loss)

        # Save checkpoint when validation improves (within tight epsilon)
        if val_improved:
            best_val_loss = avg_val
            no_improve_val = 0

            # Assemble a rich checkpoint payload with metadata needed for
            # consistent, schema-aware inference later on.

            # print("Saving best model...")
            # print("Word to index:", model.word_to_idx)
            # print("Sequence to index:", model.seq_to_idx)
            # print("Number of features:", model.num_features)
            # print("CNN filters 1:", model.cnn[0].out_channels)
            # print("CNN filters 2:", model.cnn_filters)
            # print("Hidden size:", model.hidden_size)
            # print("Number of layers:", model.num_layers)
            # print("Number of classes:", model.num_classes)
            # print("Dropout:", model.dropout)
            # print("Bidirectional:", model.bidirectional)
            # print("Vocabulary size:", model.word_emb.num_embeddings)
            # print("Sequence tag size:", model.seq_emb.num_embeddings)
            # print("Word embedding dimension:", model.word_emb.embedding_dim)
            # print("Sequence embedding dimension:", model.seq_emb.embedding_dim)

            checkpoint = {
                "model_state_dict": model.state_dict(),
                # Model hyperparams
                "batch_size": model.batch_size,
                "num_features": model.num_features,
                "cnn_filters": model.cnn_filters,
                "hidden_size": model.hidden_size,
                "num_layers": model.num_layers,
                "num_classes": model.num_classes,
                "dropout": model.dropout,
                "bidirectional": model.bidirectional,
                "vocab_size": model.word_emb.num_embeddings,
                "seq_tag_size": model.seq_emb.num_embeddings,
                "word_emb_dim": model.word_emb.embedding_dim,
                "seq_emb_dim": model.seq_emb.embedding_dim,
                # Token dictionaries
                "word_to_idx": getattr(model, "word_to_idx", None),
                "seq_to_idx": getattr(model, "seq_to_idx", None),
                # Feature schema + scaler stats for inference
                "feature_columns": getattr(model, "feature_columns", None),
                "scaler_mean": getattr(model, "scaler_mean", None),
                "scaler_scale": getattr(model, "scaler_scale", None),
            }
            torch.save(checkpoint, checkpoint_path)
        else:
            no_improve_val += 1

        # early stop on validation only after no significant improvements
        if no_improve_val >= val_patience:
            print(">> Early-stop (val-loss plateau).")
            break

    # Load the best model (from the last saved checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.lstm.flatten_parameters()

    # Reattach aux state for downstream inference convenience
    model.word_to_idx     = checkpoint.get("word_to_idx")
    model.seq_to_idx      = checkpoint.get("seq_to_idx")
    model.feature_columns = checkpoint.get("feature_columns")
    model.scaler_mean     = checkpoint.get("scaler_mean")
    model.scaler_scale    = checkpoint.get("scaler_scale")

    # These locals are informational (useful for debugging/logging if needed)
    word_to_idx = checkpoint["word_to_idx"]
    seq_to_idx = checkpoint["seq_to_idx"]
    batch_size = checkpoint["batch_size"]
    num_features = checkpoint["num_features"]
    cnn_filters = checkpoint["cnn_filters"]
    hidden_size = checkpoint["hidden_size"]
    num_layers = checkpoint["num_layers"]
    num_classes = checkpoint["num_classes"]
    dropout = checkpoint["dropout"]
    bidirectional = checkpoint["bidirectional"]
    vocab_size = checkpoint["vocab_size"]
    seq_tag_size = checkpoint["seq_tag_size"]
    word_emb_dim = checkpoint["word_emb_dim"]
    seq_emb_dim = checkpoint["seq_emb_dim"]

    # print("Loading best model with the following parameters:")
    # print("Word to index:", word_to_idx)
    # print("Sequence to index:", seq_to_idx)
    # print("Batch size:", batch_size)
    # print("Number of features:", num_features)
    # print("CNN filters:", cnn_filters)
    # print("Hidden size:", hidden_size)
    # print("Number of layers:", num_layers)
    # print("Number of classes:", num_classes)
    # print("Dropout:", dropout)
    # print("Bidirectional:", bidirectional)
    # print("Vocabulary size:", vocab_size)
    # print("Sequence tag size:", seq_tag_size)
    # print("Word embedding dimension:", word_emb_dim)
    # print("Sequence embedding dimension:",seq_emb_dim)

    return train_losses, val_losses


def test_model(model: CNNLSTMClassifier, test_loader, split_name: str = "Test"):
    """
    Evaluate a model on a given DataLoader and print a tidy metrics report.

    Returns a dictionary containing:
      - acc, precision (pos=1), recall (pos=1), f1 (pos=1), macro-f1
      - confusion matrix
      - y_true, y_pred, y_prob (for downstream analysis/fusion)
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
    """Pad time axis to the next multiple of 4 by adding zero frames at the end."""
    rem = len(arr) % 4
    return arr if rem == 0 else np.vstack([arr, np.zeros((4 - rem, arr.shape[1]), arr.dtype)])


def _apply_saved_scaler(arr: np.ndarray, mean: Optional[np.ndarray], scale: Optional[np.ndarray]) -> np.ndarray:
    """Apply saved StandardScaler statistics safely (avoid divide-by-zero)."""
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
    Returns a (label, confidence) tuple where confidence is the predicted
    class probability.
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
def train_with_params(data_root: str,
                      hparams: Dict[str, Any],
                      train_pairs: List[Tuple[str,int]],
                      val_pairs:   List[Tuple[str,int]],
                      test_pairs:  List[Tuple[str,int]],
                      count: int) -> Dict[str, Any]:
    """
    Build train/val/test Datasets and DataLoaders with a *training-discovered*
    schema/scaler/vocab, instantiate a model with the given hyperparameters,
    train it (with early stopping + LR scheduling), evaluate on val/test,
    sanity-check the checkpoint by reloading, and print per-file test inferences.
    """
    bs = hparams["batch_size"]

    # Training dataset discovers feature schema + fits scaler
    train_ds = SarcasmNormalCsvDataset(train_pairs)
    # Reuse schema + scaler + vocab for val/test to avoid leakage
    val_ds   = SarcasmNormalCsvDataset(
        val_pairs,
        word_to_idx=train_ds.word_to_idx,
        seq_to_idx=train_ds.seq_to_idx,
        scaler=train_ds.scaler,
        feature_columns=train_ds.feature_columns
    )
    test_ds  = SarcasmNormalCsvDataset(
        test_pairs,
        word_to_idx=train_ds.word_to_idx,
        seq_to_idx=train_ds.seq_to_idx,
        scaler=train_ds.scaler,
        feature_columns=train_ds.feature_columns
    )

    train_dl = DataLoader(train_ds, bs, shuffle=True,  collate_fn=utterance_collate_fn)
    val_dl   = DataLoader(val_ds,   bs, shuffle=False, collate_fn=utterance_collate_fn)
    test_dl  = DataLoader(test_ds,  bs, shuffle=False, collate_fn=utterance_collate_fn)

    num_feats  = len(train_ds.feature_columns)
    vocab_size = len(train_ds.word_to_idx)
    seq_size   = len(train_ds.seq_to_idx)

    model = CNNLSTMClassifier(
        num_features=num_feats,
        hidden_size=hparams["hidden_size"],
        num_layers=hparams["num_layers"],
        vocab_size=vocab_size,
        seq_tag_size=seq_size,
    ).to(device)

    # Attach schema + vocab + scaler stats to model for checkpointing/inference
    model.batch_size      = bs
    model.word_to_idx     = train_ds.word_to_idx
    model.seq_to_idx      = train_ds.seq_to_idx
    model.feature_columns = train_ds.feature_columns
    if train_ds.scaler is not None:
        model.scaler_mean  = train_ds.scaler.mean_.astype(np.float32)
        model.scaler_scale = train_ds.scaler.scale_.astype(np.float32)
    else:
        model.scaler_mean = model.scaler_scale = None

    ckpt_name = (f"{count}_best_h{hparams['hidden_size']}_L{hparams['num_layers']}_"
                 f"lr{hparams['learning_rate']}_bs{bs}.pth")

    # Train with LR scheduler and early stopping on validation loss only
    train_losses, val_losses = train_model(
        model, train_dl, val_dl,
        learning_rate=hparams["learning_rate"],
        num_epochs=MAX_EPOCHS,
        checkpoint_path=ckpt_name,
        val_patience=VAL_PATIENCE_DEFAULT
    )

    # Evaluate consistently with test_model, which prints a detailed report.
    val_metrics  = test_model(model, val_dl, "Validation")
    test_metrics = test_model(model, test_dl, "Test")

    # Quick reload smoke-test (ensure checkpoint works and metadata restores)
    reloaded = torch.load(ckpt_name, map_location=device, weights_only=False)
    model.load_state_dict(reloaded["model_state_dict"])
    model.lstm.flatten_parameters()

    # Per-test-file inference printout (useful for auditing/class-by-file errors)
    print(f">> Test accuracy: {test_metrics['acc'] * 100:.2f}%")
    print(">> Per-file predictions:")
    for csv_path, lbl in test_pairs:
        pred, conf = infer_single_csv(csv_path, model, device)
        print(f"  {os.path.basename(csv_path):40s} → pred={pred:7s}  conf={conf:0.3f}  "
              f"(true={'Sarcasm' if lbl else 'Normal'})")

    # Return a tidy summary so the grid runner can log it
    return {
        "model": model,
        "ckpt_name": ckpt_name,
        "val":  val_metrics,
        "test": test_metrics,
    }

# -----------------------------------------------------------------
# 9. Grid-search driver
# -----------------------------------------------------------------
def grid_search_experiments(data_root="data"):
    """
    Run a Cartesian grid search over `param_grid` hyperparameters.

    Expects the following directory layout:
      data/
        train/{sarcasm,normal}/*.csv
        validate/{sarcasm,normal}/*.csv
        test/{sarcasm,normal}/*.csv

    For each configuration:
      • builds labeled (path, y) pairs for each split,
      • shuffles pairs to avoid class-order bias,
      • trains/evaluates, and
      • writes out the validation/test file lists next to the checkpoint.
    Tracks the best test accuracy and copies its checkpoint with the score suffix.
    """
    # Hyper-parameter product
    keys=list(param_grid)

    cnt = 1
    best_acc = 0.0
    best_model = ""

    print("== Gathering CSV files and splitting ...")
    train_sarcasm_files=glob.glob(os.path.join(data_root, "train", "sarcasm","*.csv"))
    train_normal_files =glob.glob(os.path.join(data_root, "train", "normal","*.csv"))
    validate_sarcasm_files=glob.glob(os.path.join(data_root, "validate", "sarcasm","*.csv"))
    validate_normal_files =glob.glob(os.path.join(data_root, "validate", "normal","*.csv"))
    test_sarcasm_files=glob.glob(os.path.join(data_root, "test", "sarcasm","*.csv"))
    test_normal_files =glob.glob(os.path.join(data_root, "test", "normal","*.csv"))

    for values in itertools.product(*param_grid.values()):
        # Build {csv,label} collections
        train_pairs = make_label_pairs(train_sarcasm_files,1)+make_label_pairs(train_normal_files,0)
        val_pairs   = make_label_pairs(validate_sarcasm_files,1)+make_label_pairs(validate_normal_files,0)
        test_pairs  = make_label_pairs(test_sarcasm_files,1)+make_label_pairs(test_normal_files,0)

        # Shuffle to avoid class ordering bias (important when concatenating)
        for lst in (train_pairs,val_pairs,test_pairs): random.shuffle(lst)

        # Print val / test files for traceability of splits
        # print("\nTrain files:")
        # for p,_ in val_pairs:  print("  •",os.path.basename(p))
        print("\nValidation files:")
        for p,_ in val_pairs:  print("  •",os.path.basename(p))
        print("\nTest files:")
        for p,_ in test_pairs: print("  •",os.path.basename(p))
        print()

        # Prepare hyper-params
        hparams=dict(zip(keys,values))
        header=(", ".join(f"{k}={v}" for k,v in hparams.items()))
        print("\n"+"="*80)
        print(">>> Training with",header)
        print("="*80)

        results = train_with_params(data_root,hparams,train_pairs,val_pairs,test_pairs,cnt)

        # Persist the validation and test filenames next to the checkpoint for auditing.
        with open(f"{results['ckpt_name']}.txt", "w") as f:
            f.write("Validation files:\n")
            for p, _ in val_pairs:
                f.write(f"  • {os.path.basename(p)}\n")
            f.write("\nTest files:\n")
            for p, _ in test_pairs:
                f.write(f"  • {os.path.basename(p)}\n")

        # Track the best config by test accuracy and echo notable thresholds.
        if best_acc < results["test"]["acc"]:
            best_acc = results["test"]["acc"]
            best_model = results["ckpt_name"]

        if results["test"]["acc"] > 0.75:
            over_75_percent = True
            print("Found a configuration with >75% test accuracy:")
            print("  ", header)
            print("  ", results["test"])
            print()

    if len(best_model) > 0:
        print("Best model found:")
        print("  ", best_model)
        # copy model and set aside
        shutil.copy(best_model, f"{best_model}_{best_acc}_BEST")


# -----------------------------------------------------------------
# 10. Main - chooses grid-search by default
# -----------------------------------------------------------------
if __name__=="__main__":
    # Seed everything important for reproducibility of data order and initializations.
    random.seed(47); np.random.seed(47); torch.manual_seed(47)
    grid_search_experiments("data")
