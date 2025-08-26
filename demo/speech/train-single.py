#!/usr/bin/env python3
"""
Voice-based Sarcasm-vs-Normal classifier with
- PCA / prosodic feature extraction
- CNN + LSTM hybrid network
- Early stopping
- Per-class train/val/test splitting **or** fixed splits
- Checkpoint save & reload validation

This version trains a single experiment with:
    hidden_size   = 128
    num_layers    = 1
    learning_rate = 0.0003
    batch_size    = 32

The dataset folders are expected under:

    single/
        ├── train/
        │   ├── normal/
        │   └── sarcasm/
        ├── validate/
        │   ├── normal/
        │   └── sarcasm/
        └── test/
            ├── normal/
            └── sarcasm/
"""

###############################################################################
# 1. Imports & global config, Device Selection
###############################################################################
import os, glob, random, itertools, warnings, math
import numpy as np, pandas as pd, torch
from torch import nn
import torch.nn.functional as Fnn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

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
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.8, 0.1, 0.1

# Grid-search space
param_grid = {
    "hidden_size":   [128],
    "num_layers":    [1],
    "learning_rate": [0.0003],
    "batch_size":    [32],
}

MAX_EPOCHS = 50
TRN_PATIENCE_DEFAULT = 6 # early-stop patience on **training-loss**
VAL_PATIENCE_DEFAULT = 3 # early-stop patience on **validation-loss**

###############################################################################
# 3. Utility helpers
###############################################################################
def split_data_files_per_class(files, train_ratio, val_ratio, test_ratio):
    """
    Shuffles and splits a list of file paths into train / val / test.
    (Unused for the fixed single/ dataset but retained for completeness.)
    """
    random.shuffle(files)
    total     = len(files)
    train_end = int(train_ratio * total)
    val_end   = train_end + int(val_ratio * total)
    return files[:train_end], files[train_end:val_end], files[val_end:]

def make_label_pairs(file_list, label):
    """Helper: [(path, lbl), ...]"""
    return [(f, label) for f in file_list]

###############################################################################
# 4. Dataset Class with Global Feature Scaling
###############################################################################
class SarcasmNormalCsvDataset(Dataset):
    """
    SarcasmNormalCsvDataset
    --------------------------
    Custom Torch Dataset that:
      - Loads each CSV, which represents one utterance with multiple frames.
      - Extracts acoustic/prosodic features (like PCA columns, MFCC stats, etc.).
      - Applies global StandardScaler across all CSVs to standardize features.
      - Encodes words/word_seq columns into IDs if present.

    Implementation details:
      - We do two passes over the CSV paths:
        1) `_collect_for_scaler()`: Gather all numeric data to fit StandardScaler.
        2) `_prepare_data()`: Actually load + scale + store each utterance.
      - Also handles zero-padding the time dimension to be divisible by 4 so
        the CNN's pooling doesn't run out of frames.
    """
    def __init__(
        self,
        csv_label_pairs,
        feature_prefixes=("pca_", "mfcc_mean_", "mfcc_var_", "cep_mean_", "cep_var_"),
        word_col="word",
        word_seq_col="word_seq",
        word_to_idx=None,
        seq_to_idx=None,
        do_augmentation=False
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
        self.word_col = word_col
        self.word_seq_col = word_seq_col
        self.do_augmentation = do_augmentation

        # If user doesn't supply a dictionary for words, we create it
        self.word_to_idx = word_to_idx if word_to_idx else {}
        self.seq_to_idx = seq_to_idx if seq_to_idx else {}

        # Will hold (feats, word_ids, seq_ids, label) for each CSV
        self.data = []

        # 1) Gather numeric data across all CSVs for scaling
        all_feature_rows = []
        self._collect_for_scaler(all_feature_rows)

        # 2) Fit the StandardScaler (global for the entire dataset)
        self.scaler = None
        if len(all_feature_rows) > 0:
            self.scaler = StandardScaler()
            self.scaler.fit(np.vstack(all_feature_rows))

        # 3) Load the data fully (scaled + padded)
        self._prepare_data()

    # ------- internal helpers ----
    def _collect_for_scaler(self, all_feature_rows):
        """
        _collect_for_scaler(all_feature_rows)
        -------------------------------------
        First pass: read each CSV, accumulate its numeric rows into 'all_feature_rows'.
        Also build or update the dictionaries for recognized words/seq tags.

        Parameters
        ----------
        all_feature_rows : list
            We append each utterance's 2D array of numeric features to this list.
        """
        word_set = set()
        seq_set = set()

        for csv_path, _ in self.csv_label_pairs:
            df = pd.read_csv(csv_path)
            df.replace([np.inf, -np.inf], np.nan, inplace=True)
            df.fillna(0, inplace=True)

            # Collect any new words or seq tags
            if self.word_col in df.columns:
                word_set.update(df[self.word_col].unique())
            if self.word_seq_col in df.columns:
                seq_set.update(df[self.word_seq_col].unique())

            # Clamp suspiciously large or small values
            if "pitch_hz" in df.columns:
                df["pitch_hz"] = df["pitch_hz"].clip(0, 2000)
            if "spec_bw" in df.columns:
                df["spec_bw"] = df["spec_bw"].clip(0, 8000)
            if "jitter" in df.columns:
                df["jitter"] = df["jitter"].clip(0, 1.0)
            if "shimmer" in df.columns:
                df["shimmer"] = df["shimmer"].clip(0, 1.0)
            if "word_dur" in df.columns:
                df["word_dur"] = df["word_dur"].clip(0, 5.0)

            # Additional numeric columns to consider
            additional_cols = [
                "pitch_hz", "energy", "spec_bw", "jitter", "shimmer",
                "hnr",
                "f1_mean", "f1_std", "f2_mean", "f2_std",
                "f3_mean", "f3_std", "f4_mean", "f4_std",
                "word_dur",
            ]

            # Identify the columns matching our feature prefixes
            feat_cols = [
                c for c in df.columns
                if any(c.startswith(pref) for pref in self.feature_prefixes)
            ]

            # Add the explicitly named columns if they exist
            for col in additional_cols:
                if col in df.columns:
                    feat_cols.append(col)

            # Build a 2D array of just the numeric features for scaling
            feats_np = df[feat_cols].values.astype(np.float32)
            all_feature_rows.append(feats_np)

        # Build dictionary for words if not already provided
        if not self.word_to_idx and word_set:
            self.word_to_idx = self._build_word_dict(word_set)

        # Build dictionary for seq tags if not already provided
        if not self.seq_to_idx and seq_set:
            self.seq_to_idx = self._build_seq_dict(seq_set)


    def _prepare_data(self):
        """
        Second pass: Load each CSV for real, scale the numeric features,
        encode words to IDs, pad the time dimension, store final data.
        """
        for csv_path, label in self.csv_label_pairs:
            df = pd.read_csv(csv_path)

            # print(df[["pitch", "energy", "spectral_bandwidth", "formant_f1", "formant_f2", "formant_f3", "jitter", "shimmer", "hnr", "word_duration"]].describe())
            # print("Any NaNs? ", df.isna().any())
            # print("Any Infs? ", np.isinf(df).any().any())

            # Sort by time_sec in ascending order to preserve temporal structure
            if "time_sec" in df.columns:
                df = df.sort_values(by="time_sec", ascending=True)

            df.replace([np.inf, -np.inf], np.nan, inplace=True)
            df.fillna(0, inplace=True)

            # Same clamping logic
            if "pitch_hz" in df.columns:
                df["pitch_hz"] = df["pitch_hz"].clip(0, 2000)
            if "spec_bw" in df.columns:
                df["spec_bw"] = df["spec_bw"].clip(0, 8000)
            if "jitter" in df.columns:
                df["jitter"] = df["jitter"].clip(0, 1.0)
            if "shimmer" in df.columns:
                df["shimmer"] = df["shimmer"].clip(0, 1.0)
            if "word_dur" in df.columns:
                df["word_dur"] = df["word_dur"].clip(0, 5.0)

            # Additional aggregator columns that might be present
            additional_cols = [
                "pitch_hz", "energy", "spec_bw", "jitter", "shimmer",
                "hnr",
                "f1_mean", "f1_std", "f2_mean", "f2_std",
                "f3_mean", "f3_std", "f4_mean", "f4_std",
                "word_dur",
            ]
            feat_cols = [
                c for c in df.columns
                if any(c.startswith(pref) for pref in self.feature_prefixes)
            ]
	        # print("-----------> Feature columns:", feature_cols)
            for col in additional_cols:
                if col in df.columns:
                    feat_cols.append(col)
            # print("-----------> Feature columns:", feature_cols)

            # Convert to numeric array
            feats_np = df[feat_cols].values.astype(np.float32)

            # Scale using the previously fitted StandardScaler
            if self.scaler is not None:
                shape_orig = feats_np.shape
                feats_np = feats_np.reshape(-1, shape_orig[-1])
                feats_np = self.scaler.transform(feats_np)
                feats_np = feats_np.reshape(shape_orig)

            # Optional data augmentation
            if self.do_augmentation and random.random() < 0.3:
                # Multiply by (1 + Gaussian noise) ~ 10% variation
                feats_np = feats_np * (1.0 + 0.1 * np.random.randn(*feats_np.shape))

            # Convert word -> ID
            if self.word_col in df.columns:
                word_ids = [self.word_to_idx.get(w, 0) for w in df[self.word_col].values]
            else:
                word_ids = [0] * len(df)

            # Convert word_seq -> ID
            if self.word_seq_col in df.columns:
                seq_ids = [self.seq_to_idx.get(s, 0) for s in df[self.word_seq_col].values]
            else:
                seq_ids = [0] * len(df)

            # Pad to multiple of 4 in time dimension
            feats_np, word_ids_np, seq_ids_np = self._pad_to_multiple_of_4(
                feats_np,
                np.array(word_ids, dtype=np.int64),
                np.array(seq_ids, dtype=np.int64)
            )

            self.data.append((feats_np, word_ids_np, seq_ids_np, label))


    def _pad_to_multiple_of_4(self, feats, word_ids, seq_ids):
        """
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

        # Pad feats (shape: (T, D))
        pad_feats = np.zeros((needed, feats.shape[1]), dtype=feats.dtype)
        feats = np.concatenate([feats, pad_feats], axis=0)

        # Pad word_ids (shape: (T,))
        pad_word_ids = np.zeros((needed,), dtype=word_ids.dtype)
        word_ids = np.concatenate([word_ids, pad_word_ids], axis=0)

        # Pad seq_ids (shape: (T,))
        pad_seq_ids = np.zeros((needed,), dtype=seq_ids.dtype)
        seq_ids = np.concatenate([seq_ids, pad_seq_ids], axis=0)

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
        i = 1
        for w in cleaned:
            w2i[w] = i
            i += 1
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
        i = 0
        for s in cleaned:
            s2i[s] = i
            i += 1
        return s2i

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        """
        Retrieves the (feats_tensor, word_ids_tensor, seq_ids_tensor, label_tensor)
        for a given utterance index.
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

    acoustic_batch = torch.zeros((B, max_len, acoustic_dim), dtype=torch.float32)
    word_batch = torch.zeros((B, max_len), dtype=torch.long)
    seq_batch = torch.zeros((B, max_len), dtype=torch.long)
    labels = torch.zeros((B,), dtype=torch.long)
    lengths_t = torch.tensor(lengths, dtype=torch.long)

    for i, (feats, w_ids, s_ids, lab) in enumerate(batch):
        seq_len = feats.size(0)
        acoustic_batch[i, :seq_len, :] = feats
        word_batch[i, :seq_len] = w_ids
        seq_batch[i, :seq_len] = s_ids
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
    """
    def __init__(
        self,
        num_features,
        cnn_filters=32,
        hidden_size=128,
        num_layers=2,
        num_classes=2,
        dropout=0.5,
        vocab_size=100,        # distinct "word" tokens
        seq_tag_size=3,        # e.g. '-', 'START', 'CONTINUE'
        word_emb_dim=16,
        seq_emb_dim=4,
        use_pack_sequence=True,
        bidirectional=True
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

        # 2 successive MaxPool2d => /4 in time dimension
        self.cnn = nn.Sequential(
            nn.Conv2d(1, cnn_filters, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(cnn_filters, cnn_filters * 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )

        # Embeddings for 'word' and 'seq' tokens
        self.word_emb = nn.Embedding(num_embeddings=vocab_size, embedding_dim=word_emb_dim)
        self.seq_emb = nn.Embedding(num_embeddings=seq_tag_size, embedding_dim=seq_emb_dim)

        # Determine dimension after CNN
        # We run a dummy input through the CNN just to figure out the shape
        dummy_time = 16
        x_dummy = torch.randn(1, 1, dummy_time, num_features)
        with torch.no_grad():
            out_dummy = self.cnn(x_dummy)
        c_out = out_dummy.size(1)
        t_out = out_dummy.size(2)
        f_out = out_dummy.size(3)
        cnn_out_dim = c_out * f_out  # We flatten the last 2D dimension into 1D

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

    def forward(self,acoustic,words,seqs,lengths=None):
        B,T,F=acoustic.shape
        x=self.cnn(acoustic.unsqueeze(1))
        c_out,t_out,f_out=x.shape[1],x.shape[2],x.shape[3]
        x=x.permute(0,2,1,3).reshape(B,t_out,c_out*f_out)
        downsample=T//t_out

        # group word / seq over same downsample factor
        def group_tokens(token_batch):
            chunks=[]
            for b in range(B):
                row=[]
                for s in range(0,T,downsample):
                    row.append(token_batch[b,s+downsample-1])
                chunks.append(torch.stack(row))
            return torch.stack(chunks)
        w_g=group_tokens(words)
        s_g=group_tokens(seqs)

        ws=torch.cat([self.word_emb(w_g),self.seq_emb(s_g)],dim=-1)
        lstm_in=torch.cat([x,ws],dim=-1)

        if self.use_pack_sequence and lengths is not None:
            lengths_down=torch.clamp(lengths//downsample,min=1,max=t_out).cpu()
            packed=nn.utils.rnn.pack_padded_sequence(lstm_in,lengths_down,
                                                     batch_first=True,enforce_sorted=False)
            out,_=self.lstm(packed)
            out,_=nn.utils.rnn.pad_packed_sequence(out,batch_first=True)
            last=torch.stack([out[i,l-1] for i,l in enumerate(lengths_down)])
        else:
            out,_=self.lstm(lstm_in)
            last=out[:,-1]

        z=Fnn.relu(self.fc1(last))
        z=Fnn.dropout(z,p=self.dropout,training=self.training)
        return self.fc2(z)

###############################################################################
# 7. Training / evaluation helpers
###############################################################################
def train_model(model,
                train_loader,
                val_loader,
                learning_rate,
                num_epochs,
                checkpoint_path,
                patience: int = TRN_PATIENCE_DEFAULT,
                val_patience: int = VAL_PATIENCE_DEFAULT):
    """
    Train the model with early stopping on both training loss and validation
    loss. `patience` controls training-loss early stopping, while `val_patience`
    (default = 3) controls validation-loss early stopping.
    """
    criterion = nn.CrossEntropyLoss()
    optim     = torch.optim.Adam(model.parameters(),
                                 lr=learning_rate,
                                 weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optim, mode='min', factor=0.5, patience=2)

    best_train_loss = float('inf')
    best_val_loss   = float('inf')
    no_improve_train = 0
    no_improve_val   = 0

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
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optim.step()
            total += loss.item()
        avg_train = total / len(train_loader)
        train_losses.append(avg_train)

        # ---- validation ----
        model.eval()
        vtotal = 0.0
        with torch.no_grad():
            for ac, wd, sd, y, len_ in val_loader:
                ac, wd, sd, y, len_ = [t.to(device)
                                       for t in (ac, wd, sd, y, len_)]
                vtotal += criterion(model(ac, wd, sd, len_), y).item()
        avg_val = vtotal / len(val_loader)
        val_losses.append(avg_val)

        scheduler.step(avg_train)  # scheduler on train-loss

        print(f"Epoch {epoch:02d}/{num_epochs}  "
              f"train={avg_train:.4f}  val={avg_val:.4f}")

        # ---- early stopping on TRAIN loss ----
        if avg_train < best_train_loss - 1e-4:
            best_train_loss = avg_train
            no_improve_train = 0
        else:
            no_improve_train += 1

        # ---- early stopping on VAL loss ----
        if avg_val < best_val_loss - 1e-4:
            best_val_loss = avg_val
            no_improve_val = 0
        else:
            no_improve_val += 1

        # Save checkpoint when *either* loss improves (keeps behaviour)
        if (avg_train <= best_train_loss + 1e-4) or (avg_val <= best_val_loss + 1e-4):

            # Save the best model state
            # torch.save(model.state_dict(), "best_model_cnn_lstm.pth")

            # print("Saving best model...")
            # print("Word to index:", model.word_to_idx)
            # print("Sequence to index:", model.seq_to_idx)
            # print("------------ Number of features:", model.num_features)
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
                "word_to_idx": model.word_to_idx,
                "seq_to_idx": model.seq_to_idx,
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
                "seq_emb_dim": model.seq_emb.embedding_dim
            }

            # torch.save(checkpoint, "best_model_cnn_lstm.pth")
            torch.save(checkpoint, checkpoint_path)

        # ---- combined early-stop check ----
        if no_improve_train >= patience:
            print(">> Early-stop triggered (no train-loss improvement).")
            break
        if no_improve_val >= val_patience:
            print(">> Early-stop triggered (no val-loss improvement).")
            break

    # Load the best model
    # checkpoint = torch.load("best_model_cnn_lstm.pth")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.lstm.flatten_parameters()

    word_to_idx = checkpoint["word_to_idx"]
    seq_to_idx = checkpoint["seq_to_idx"]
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


def test_model(model, test_loader):
    model.eval()
    lbls, preds = [], []
    with torch.no_grad():
        for ac, wd, sd, y, len_ in test_loader:
            ac, wd, sd, y, len_ = [t.to(device) for t in (ac, wd, sd, y, len_)]
            out = model(ac, wd, sd, len_)
            preds.extend(torch.argmax(out, 1).cpu().numpy())
            lbls.extend(y.cpu().numpy())
    acc = accuracy_score(lbls, preds)
    print(f">> Test accuracy: {acc * 100:.2f}%")
    return acc

# -----------------------------------------------------------------
# 8. Single-CSV inference (identical to original, minor tweaks)
# -----------------------------------------------------------------
def pad_to_multiple_of_4(arr):
    rem=len(arr)%4
    return arr if rem==0 else np.vstack([arr,np.zeros((4-rem,arr.shape[1]),arr.dtype)])

def infer_single_csv(csv_path, model, device,
                     feature_prefixes=("pca_","mfcc_mean_","mfcc_var_","cep_mean_","cep_var_"),
                     word_col="word", seq_col="word_seq"):

    df = pd.read_csv(csv_path).replace([np.inf, -np.inf], 0).fillna(0)
    if "time_sec" in df:
        df = df.sort_values("time_sec")

    # same numeric clipping as in training ...
    for c, lo, hi in [("pitch_hz", 0, 2000), ("spec_bw", 0, 8000),
                      ("jitter", 0, 1.0),   ("shimmer", 0, 1.0),
                      ("word_dur", 0, 5.0)]:
        if c in df:
            df[c] = df[c].clip(lo, hi)

    additional_cols = [
        "pitch_hz", "energy", "spec_bw", "jitter", "shimmer", "hnr",
        "f1_mean", "f1_std", "f2_mean", "f2_std",
        "f3_mean", "f3_std", "f4_mean", "f4_std", "word_dur",
    ]

    feat_cols  = [c for c in df.columns
                  if any(c.startswith(p) for p in feature_prefixes)]
    for col in additional_cols:
        if col in df.columns:
            feat_cols.append(col)

    feats = df[feat_cols].values.astype(np.float32)

    # pad / trim so feats.shape[1] == model.num_features
    exp_dim = model.num_features
    if feats.shape[1] < exp_dim:                       # pad zeros on the right
        pad_width = exp_dim - feats.shape[1]
        feats = np.concatenate(
            [feats, np.zeros((feats.shape[0], pad_width), dtype=feats.dtype)],
            axis=1)
    elif feats.shape[1] > exp_dim:                     # truncate extras
        feats = feats[:, :exp_dim]

    feats = pad_to_multiple_of_4(feats)
    T = feats.shape[0]

    words = list(df.get(word_col, ["-"] * T)) + ["-"] * (T - len(df))
    seqs  = list(df.get(seq_col, ["-"] * T)) + ["-"] * (T - len(df))
    wids  = [model.word_to_idx.get(w, 0) for w in words]
    sids  = [model.seq_to_idx.get(s, 0) for s in seqs]

    ac = torch.tensor(feats).unsqueeze(0).to(device)
    wd = torch.tensor(wids).unsqueeze(0).to(device)
    sd = torch.tensor(sids).unsqueeze(0).to(device)
    ln = torch.tensor([T]).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(ac, wd, sd, ln)
        probs  = torch.softmax(logits, 1)[0]
        pred   = int(torch.argmax(probs))
    return ("Sarcasm" if pred else "Normal", float(probs[pred]))


# -----------------------------------------------------------------
# 8. Training routine for a given hyper-param combination
# -----------------------------------------------------------------
def train_with_params(data_root, hparams, train_pairs, val_pairs, test_pairs):
    bs = hparams["batch_size"]
    train_ds = SarcasmNormalCsvDataset(train_pairs)
    val_ds   = SarcasmNormalCsvDataset(val_pairs,
              word_to_idx=train_ds.word_to_idx, seq_to_idx=train_ds.seq_to_idx)
    test_ds  = SarcasmNormalCsvDataset(test_pairs,
              word_to_idx=train_ds.word_to_idx, seq_to_idx=train_ds.seq_to_idx)

    train_dl = DataLoader(train_ds, bs, shuffle=True,
                          collate_fn=utterance_collate_fn)
    val_dl   = DataLoader(val_ds, bs, shuffle=False,
                          collate_fn=utterance_collate_fn)
    test_dl  = DataLoader(test_ds, bs, shuffle=False,
                          collate_fn=utterance_collate_fn)

    num_feats  = train_ds[0][0].shape[1]
    vocab_size = len(train_ds.word_to_idx)
    seq_size   = len(train_ds.seq_to_idx)

    model = CNNLSTMClassifier(
        num_features=num_feats,
        hidden_size=hparams["hidden_size"],
        num_layers=hparams["num_layers"],
        vocab_size=vocab_size,
        seq_tag_size=seq_size,
    ).to(device)
    model.word_to_idx = train_ds.word_to_idx
    model.seq_to_idx  = train_ds.seq_to_idx

    ckpt_name = (f"best_h{hparams['hidden_size']}_L{hparams['num_layers']}_"
                 f"lr{hparams['learning_rate']}_bs{bs}.pth")
    train_losses, val_losses = train_model(
        model, train_dl, val_dl,
        learning_rate=hparams["learning_rate"],
        num_epochs=MAX_EPOCHS,
        checkpoint_path=ckpt_name,        # file to save
        patience=TRN_PATIENCE_DEFAULT,                # train-loss patience
        val_patience=VAL_PATIENCE_DEFAULT # val-loss patience
    )

    test_acc = test_model(model, test_dl)

    # Quick reload smoke-test
    reloaded = torch.load(ckpt_name, map_location=device)
    model.load_state_dict(reloaded["model_state_dict"])
    model.lstm.flatten_parameters()

    # Per-test-file inference printout
    print(">> Per-file predictions:")
    for csv_path, lbl in test_pairs:
        pred, conf = infer_single_csv(csv_path, model, device)
        print(f"  {os.path.basename(csv_path):40s} "
              f"→ pred={pred:7s}  conf={conf:0.3f}  "
              f"(true={'Sarcasm' if lbl else 'Normal'})")

    return model, ckpt_name, test_acc

# -----------------------------------------------------------------
# 10. Grid-search driver (repurposed for *fixed* splits)
# -----------------------------------------------------------------
def grid_search_experiments(data_root="single"):
    """
    Runs exactly one experiment with the fixed hyper-parameter set and
    pre-partitioned train/validate/test folders under `data_root`.
    """
    # Gather fixed CSV lists
    def gather(subdir, label):
        pattern = os.path.join(data_root, subdir, "sarcasm" if label else "normal", "*.csv")
        result = glob.glob(pattern)
        return result

    train_pairs = (make_label_pairs(gather("train", 1), 1) +
                   make_label_pairs(gather("train", 0), 0))
    val_pairs   = (make_label_pairs(gather("validate", 1), 1) +
                   make_label_pairs(gather("validate", 0), 0))
    test_pairs  = (make_label_pairs(gather("test", 1), 1) +
                   make_label_pairs(gather("test", 0), 0))

    # Shuffle within each split to avoid class ordering bias
    for lst in (train_pairs, val_pairs, test_pairs):
        random.shuffle(lst)

    # List validation / test files for reference
    print("\nValidation files:")
    for p, _ in val_pairs:
        print("  •", os.path.basename(p))
    print("\nTest files:")
    for p, _ in test_pairs:
        print("  •", os.path.basename(p))
    print()

    # Only one combination
    hparams = {k: v[0] for k, v in param_grid.items()}
    header  = (", ".join(f"{k}={v}" for k, v in hparams.items()))
    print("\n" + "=" * 80)
    print(">>> Training with", header)
    print("=" * 80)
    train_with_params(data_root, hparams, train_pairs, val_pairs, test_pairs)


# -----------------------------------------------------------------
# 11. Main
# -----------------------------------------------------------------
if __name__ == "__main__":
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    grid_search_experiments("single")
