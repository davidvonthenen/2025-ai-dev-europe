import os
import json
import time
import inspect
from typing import Tuple, List, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)

# ----------------------------
# Configuration & Constants
# ----------------------------
SEED: int = 42
MAX_LENGTH: int = 64
N_TRIALS: int = 20  # Optuna trials
BERT_MODEL: str = "bert-base-uncased"  # English-only BERT
DATASET_FILE: str = "Sarcasm_Headlines_Dataset_v2.json"  # user-uploaded file
MODEL_DIR_NAME: str = "sarcasm_bert_en"

np.random.seed(SEED)
torch.manual_seed(SEED)

# Ensure CUDA, but allow CPU fallback
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Output directories
CURRENT_DIRECTORY: str = os.getcwd()
OUTPUT_ROOT: str = os.path.join(CURRENT_DIRECTORY, "results", MODEL_DIR_NAME)
BEST_MODEL_DIR: str = os.path.join(OUTPUT_ROOT, "best_model")
PARTIAL_RESULTS_DIR: str = os.path.join(OUTPUT_ROOT, "partial_results")
LOG_DIR: str = os.path.join(OUTPUT_ROOT, "logs")
CHECKPOINT_FILE: str = os.path.join(BEST_MODEL_DIR, "model_state_dict.pth")

os.makedirs(PARTIAL_RESULTS_DIR, exist_ok=True)
os.makedirs(BEST_MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ----------------------------
# Dataset helpers
# ----------------------------
class SarcasmDataset(torch.utils.data.Dataset):
    """Torch dataset wrapper for sarcasm headlines."""

    def __init__(self, encodings, labels=None):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.encodings["input_ids"])


def load_dataset(file_path: str) -> pd.DataFrame:
    """Load the JSON sarcasm dataset shipped with this script."""
    df = pd.read_json(file_path, lines=True)
    df.rename(columns={"headline": "text", "is_sarcastic": "label"}, inplace=True)
    return df


def train_val_test_split(df: pd.DataFrame, test_size: float = 0.1) -> Tuple:
    x = df["text"].tolist()
    y = df["label"].astype(int).tolist()

    x_train_full, x_test, y_train_full, y_test = train_test_split(
        x, y, test_size=test_size, stratify=y, random_state=SEED
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full, y_train_full, test_size=test_size, stratify=y_train_full, random_state=SEED
    )
    return x_train, x_val, x_test, y_train, y_val, y_test


# ----------------------------
# Metrics
# ----------------------------

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


# ----------------------------
# Adaptive TrainingArguments builder
# ----------------------------

def build_training_arguments(**desired_kwargs) -> TrainingArguments:
    """Create TrainingArguments while remaining compatible with older HF versions."""
    sig_params = set(inspect.signature(TrainingArguments.__init__).parameters)
    supported_kwargs = {k: v for k, v in desired_kwargs.items() if k in sig_params}

    # If eval strategy not supported, drop dependent args to avoid post-init conflicts
    if "evaluation_strategy" not in sig_params:
        for key in ("save_strategy", "load_best_model_at_end", "metric_for_best_model"):
            supported_kwargs.pop(key, None)
    return TrainingArguments(**supported_kwargs)


# ----------------------------
# Main training routine
# ----------------------------

def main():
    print(f"Loading dataset from {DATASET_FILE} …")
    df = load_dataset(DATASET_FILE)
    x_train, x_val, x_test, y_train, y_val, y_test = train_val_test_split(df)

    tokenizer = BertTokenizer.from_pretrained(BERT_MODEL)

    def encode(texts: List[str]):
        return tokenizer(texts, padding=True, truncation=True, max_length=MAX_LENGTH)

    train_dataset = SarcasmDataset(encode(x_train), y_train)
    val_dataset = SarcasmDataset(encode(x_val), y_val)
    test_dataset = SarcasmDataset(encode(x_test), y_test)

    def model_init():
        return BertForSequenceClassification.from_pretrained(BERT_MODEL, num_labels=2)

    # Desired arguments (may be filtered if unsupported)
    desired_args = dict(
        output_dir=PARTIAL_RESULTS_DIR,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        num_train_epochs=5,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        logging_dir=LOG_DIR,
        seed=SEED,
    )

    training_args = build_training_arguments(**desired_args)

    # Determine if early stopping is usable (requires eval during training)
    supports_early_stop = hasattr(training_args, "evaluation_strategy") and training_args.evaluation_strategy != "no"
    callbacks: Optional[List] = [EarlyStoppingCallback(early_stopping_patience=1)] if supports_early_stop else None

    trainer = Trainer(
        model_init=model_init,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=callbacks,
    )

    print("Starting training …")
    start_time = time.time()
    trainer.train()
    duration = time.time() - start_time
    print(f"Training finished in {duration / 60:.2f} minutes.")

    # Save best model and checkpoint
    print(f"Saving best model to {BEST_MODEL_DIR} …")
    trainer.save_model(BEST_MODEL_DIR)
    torch.save(trainer.model.state_dict(), CHECKPOINT_FILE)
    print(f"Checkpoint (.pth) saved to {CHECKPOINT_FILE}.")

    # Evaluate on test set
    metrics = trainer.evaluate(test_dataset, metric_key_prefix="test")
    print("Test metrics:\n", json.dumps(metrics, indent=2))
    with open(os.path.join(OUTPUT_ROOT, "test_metrics.json"), "w") as fp:
        json.dump(metrics, fp, indent=2)


if __name__ == "__main__":
    main()
