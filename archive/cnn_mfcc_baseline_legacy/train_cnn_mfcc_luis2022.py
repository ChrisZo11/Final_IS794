"""
Replikasi Baseline CNN + MFCC — Luis & Rokhman (2022), IJCCS Vol. 16 No. 4, pp. 379–388
DOI: 10.22146/ijccs.73910
Diterapkan pada dataset Unified_Pulau (7 pulau, 16 kHz, 5 detik per chunk).

Arsitektur & Hyperparameter (persis Table 3 & Figure 3 paper):
- Conv1: 64 filters, kernel 7x7, ReLU, MaxPool 2x2, Dropout 0.15
- Conv2: 64 filters, kernel 3x3, ReLU, MaxPool 2x2, Dropout 0.20
- Conv3: 96 filters, kernel 3x3, ReLU, MaxPool 2x2, Dropout 0.15
- FC:    96 units, ReLU -> Output 7 kelas
- Optimizer: Adam, lr = 0.001
- Evaluasi: Chunk-level & Song-level Majority Vote (Modus Label, Sec. 2.5 paper)
"""

import json
import os
import random
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, TensorDataset


# ===================== CONFIG =====================
SEED = 42
DATA_ROOT = Path(r"C:\Users\chris\Documents\Kuliah\Semester_5\IS794 - Deep Learning\Final_Project\Data")
DATASET_DIR = DATA_ROOT / "Unified_Pulau"
METADATA_CSV = DATASET_DIR / "metadata.csv"
CLASS_WEIGHTS_JSON = DATASET_DIR / "class_weights.json"

SCRIPT_DIR = Path(__file__).resolve().parent
CACHE_DIR = SCRIPT_DIR / "mfcc_cache"
OUT_DIR = SCRIPT_DIR / "outputs"

# Audio & MFCC (librosa default parameters at native 16 kHz)
SAMPLE_RATE = 16000
TARGET_SAMPLES = SAMPLE_RATE * 5  # 80,000 samples (5.0s)
N_MFCC = 20
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128

# Training hyperparameters
LR = 0.001  # Table 3 paper
BATCH_SIZE = 64
EPOCHS = 50
EARLY_STOP_PATIENCE = 10


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class LuisRokhmanCNN(nn.Module):
    """Exact CNN architecture from Luis & Rokhman (2022), Figure 3 & Table 3."""

    def __init__(self, num_classes: int = 7, input_shape=(1, 20, 157)):
        super().__init__()
        self.features = nn.Sequential(
            # Layer 1: Conv(64, k=7) -> ReLU -> MaxPool(2) -> Dropout(0.15)
            nn.Conv2d(1, 64, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout(p=0.15),
            # Layer 2: Conv(64, k=3) -> ReLU -> MaxPool(2) -> Dropout(0.20)
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout(p=0.20),
            # Layer 3: Conv(96, k=3) -> ReLU -> MaxPool(2) -> Dropout(0.15)
            nn.Conv2d(64, 96, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout(p=0.15),
        )

        # Infer flattened dimension dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape)
            flat_dim = self.features(dummy).view(1, -1).shape[1]

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 96),
            nn.ReLU(inplace=True),
            nn.Linear(96, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def extract_or_load_mfcc(df_split: pd.DataFrame, split_name: str, label2id: dict, device: torch.device):
    """Extract MFCC for a split using GPU-accelerated librosa-compatible torchaudio, with disk caching."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    x_cache = CACHE_DIR / f"X_{split_name}.npy"
    y_cache = CACHE_DIR / f"y_{split_name}.npy"
    s_cache = CACHE_DIR / f"songs_{split_name}.npy"

    if x_cache.exists() and y_cache.exists() and s_cache.exists():
        print(f"[{split_name}] Loading cached MFCC from {x_cache}")
        X = np.load(x_cache)
        y = np.load(y_cache)
        songs = np.load(s_cache, allow_pickle=True)
        return X, y, songs

    print(f"[{split_name}] Extracting MFCC for {len(df_split)} chunks on {device}...")
    t0 = time.time()

    mfcc_transform = torchaudio.transforms.MFCC(
        sample_rate=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        dct_type=2,
        norm="ortho",
        log_mels=False,  # librosa uses power_to_db (10*log10) inside torchaudio when log_mels=False
        melkwargs={
            "n_fft": N_FFT,
            "hop_length": HOP_LENGTH,
            "n_mels": N_MELS,
            "mel_scale": "slaney",
            "norm": "slaney",
            "center": True,
        },
    ).to(device)

    paths = [DATA_ROOT / p for p in df_split["chunk_path"].tolist()]
    labels = np.array([label2id[lbl] for lbl in df_split["label"].tolist()], dtype=np.int64)
    songs = np.array(df_split["song_id"].tolist(), dtype=object)

    # Probe output shape
    with torch.no_grad():
        probe = mfcc_transform(torch.zeros(1, TARGET_SAMPLES, device=device))
        _, n_mfcc_out, n_frames = probe.shape

    X = np.empty((len(paths), n_mfcc_out, n_frames), dtype=np.float32)

    batch_size = 256
    wav_buf = np.zeros((batch_size, TARGET_SAMPLES), dtype=np.float32)

    for start in range(0, len(paths), batch_size):
        end = min(start + batch_size, len(paths))
        bs = end - start
        for i, p in enumerate(paths[start:end]):
            wav, sr = sf.read(str(p), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if len(wav) >= TARGET_SAMPLES:
                wav_buf[i] = wav[:TARGET_SAMPLES]
            else:
                wav_buf[i, : len(wav)] = wav
                wav_buf[i, len(wav) :] = 0.0

        with torch.no_grad():
            batch_tensor = torch.from_numpy(wav_buf[:bs]).to(device, non_blocking=True)
            mfcc = mfcc_transform(batch_tensor)
            X[start:end] = mfcc.cpu().numpy()

        if (start // batch_size) % 40 == 0 or end == len(paths):
            elapsed = time.time() - t0
            print(f"  [{split_name}] {end}/{len(paths)} ({elapsed:.1f}s)")

    np.save(x_cache, X)
    np.save(y_cache, labels)
    np.save(s_cache, songs)
    print(f"[{split_name}] Done in {time.time() - t0:.1f}s -> shape={X.shape}")
    return X, labels, songs


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], title: str, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_training_curves(history: dict, save_path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(epochs, history["train_loss"], label="Train Loss")
    ax1.plot(epochs, history["val_loss"], label="Val Loss")
    ax1.set_title("Loss per Epoch")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], label="Train Acc")
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]], label="Val Acc")
    ax2.set_title("Accuracy per Epoch")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict:
    acc = accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    return {
        "accuracy": float(acc),
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "per_class": {
            c: {
                "precision": float(report[c]["precision"]),
                "recall": float(report[c]["recall"]),
                "f1": float(report[c]["f1-score"]),
                "support": int(report[c]["support"]),
            }
            for c in class_names
        },
        "confusion_matrix": cm.tolist(),
    }


def song_level_majority_vote(y_true: np.ndarray, y_pred: np.ndarray, songs: np.ndarray):
    """Section 2.5 of Luis & Rokhman (2022): Modus label across chunks per song."""
    song_to_preds = {}
    song_to_true = {}
    for yt, yp, sid in zip(y_true, y_pred, songs):
        song_to_preds.setdefault(sid, []).append(int(yp))
        song_to_true[sid] = int(yt)

    s_true, s_pred = [], []
    for sid, preds in song_to_preds.items():
        modus = Counter(preds).most_common(1)[0][0]
        s_true.append(song_to_true[sid])
        s_pred.append(modus)
    return np.array(s_true, dtype=np.int64), np.array(s_pred, dtype=np.int64)


def main():
    seed_everything(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    with open(CLASS_WEIGHTS_JSON, "r", encoding="utf-8") as f:
        meta_json = json.load(f)
    label2id = meta_json["label2id"]
    id2label = {int(k): v for k, v in meta_json["id2label"].items()}
    class_names = [id2label[i] for i in range(len(id2label))]
    num_classes = len(class_names)

    df = pd.read_csv(METADATA_CSV)
    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)

    X_train, y_train, _ = extract_or_load_mfcc(df_train, "train", label2id, device)
    X_val, y_val, _ = extract_or_load_mfcc(df_val, "val", label2id, device)
    X_test, y_test, songs_test = extract_or_load_mfcc(df_test, "test", label2id, device)

    # Add channel dimension: (N, 1, 20, 157)
    train_ds = TensorDataset(torch.from_numpy(X_train).unsqueeze(1), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(X_val).unsqueeze(1), torch.from_numpy(y_val))
    test_ds = TensorDataset(torch.from_numpy(X_test).unsqueeze(1), torch.from_numpy(y_test))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)

    input_shape = (1, X_train.shape[1], X_train.shape[2])
    model = LuisRokhmanCNN(num_classes=num_classes, input_shape=input_shape).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model: LuisRokhmanCNN | input_shape={input_shape} | params={total_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0
    best_model_path = OUT_DIR / "best_model.pt"

    print(f"\nStarting training (epochs={EPOCHS}, batch_size={BATCH_SIZE}, lr={LR}, patience={EARLY_STOP_PATIENCE})...")
    t_train_start = time.time()

    for epoch in range(1, EPOCHS + 1):
        ep_t0 = time.time()
        model.train()
        tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            tr_loss_sum += loss.item() * yb.size(0)
            tr_correct += (logits.argmax(dim=1) == yb).sum().item()
            tr_total += yb.size(0)

        train_loss = tr_loss_sum / tr_total
        train_acc = tr_correct / tr_total

        model.eval()
        va_loss_sum, va_correct, va_total = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                logits = model(xb)
                loss = criterion(logits, yb)
                va_loss_sum += loss.item() * yb.size(0)
                va_correct += (logits.argmax(dim=1) == yb).sum().item()
                va_total += yb.size(0)

        val_loss = va_loss_sum / va_total
        val_acc = va_correct / va_total

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        improved = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
            improved = " *"
        else:
            patience_counter += 1

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc*100:.2f}% | "
            f"val_loss={val_loss:.4f} val_acc={val_acc*100:.2f}% | "
            f"{time.time() - ep_t0:.1f}s{improved}"
        )

        if patience_counter >= EARLY_STOP_PATIENCE:
            print(f"Early stopping triggered at epoch {epoch} (best epoch={best_epoch}, best val_loss={best_val_loss:.4f})")
            break

    total_train_sec = time.time() - t_train_start
    print(f"\nTraining finished in {total_train_sec:.1f}s. Loading best checkpoint (epoch {best_epoch})...")

    # Evaluate on Test set
    model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    model.eval()
    test_preds = []
    with torch.no_grad():
        for xb, _ in test_loader:
            xb = xb.to(device, non_blocking=True)
            logits = model(xb)
            test_preds.append(logits.argmax(dim=1).cpu().numpy())
    y_pred_chunk = np.concatenate(test_preds)

    chunk_metrics = evaluate_predictions(y_test, y_pred_chunk, class_names)
    s_true, s_pred = song_level_majority_vote(y_test, y_pred_chunk, songs_test)
    song_metrics = evaluate_predictions(s_true, s_pred, class_names)

    print("\n================ TEST RESULTS (CHUNK-LEVEL, N=3720) ================")
    print(f"Accuracy       : {chunk_metrics['accuracy']*100:.2f}%")
    print(f"Macro Precision: {chunk_metrics['precision_macro']*100:.2f}%")
    print(f"Macro Recall   : {chunk_metrics['recall_macro']*100:.2f}%")
    print(f"Macro F1       : {chunk_metrics['f1_macro']*100:.2f}%")
    print(f"Weighted F1    : {chunk_metrics['f1_weighted']*100:.2f}%")
    print(classification_report(y_test, y_pred_chunk, target_names=class_names, digits=4, zero_division=0))

    print("\n================ TEST RESULTS (SONG-LEVEL MODUS, N=186) ================")
    print(f"Accuracy       : {song_metrics['accuracy']*100:.2f}%")
    print(f"Macro Precision: {song_metrics['precision_macro']*100:.2f}%")
    print(f"Macro Recall   : {song_metrics['recall_macro']*100:.2f}%")
    print(f"Macro F1       : {song_metrics['f1_macro']*100:.2f}%")
    print(f"Weighted F1    : {song_metrics['f1_weighted']*100:.2f}%")
    print(classification_report(s_true, s_pred, target_names=class_names, digits=4, zero_division=0))

    # Save plots & JSON summary
    plot_training_curves(history, OUT_DIR / "training_curves.png")
    plot_confusion_matrix(
        np.array(chunk_metrics["confusion_matrix"]),
        class_names,
        f"CNN+MFCC (Luis & Rokhman 2022) — Chunk-Level Test (Acc {chunk_metrics['accuracy']*100:.2f}%)",
        OUT_DIR / "confusion_matrix_chunk.png",
    )
    plot_confusion_matrix(
        np.array(song_metrics["confusion_matrix"]),
        class_names,
        f"CNN+MFCC (Luis & Rokhman 2022) — Song-Level Modus Test (Acc {song_metrics['accuracy']*100:.2f}%)",
        OUT_DIR / "confusion_matrix_song.png",
    )

    summary = {
        "paper": "Luis & Rokhman (2022) IJCCS Vol.16 No.4 pp.379-388 (DOI: 10.22146/ijccs.73910)",
        "dataset": str(DATASET_DIR),
        "num_classes": num_classes,
        "class_names": class_names,
        "mfcc_params": {
            "sample_rate": SAMPLE_RATE,
            "duration_sec": 5.0,
            "n_mfcc": N_MFCC,
            "n_fft": N_FFT,
            "hop_length": HOP_LENGTH,
            "n_mels": N_MELS,
            "input_shape": list(input_shape),
        },
        "hyperparameters_table3": {
            "conv1_filters": 64,
            "conv1_kernel": 7,
            "pool1_kernel": 2,
            "dropout1": 0.15,
            "conv2_filters": 64,
            "conv2_kernel": 3,
            "pool2_kernel": 2,
            "dropout2": 0.20,
            "conv3_filters": 96,
            "conv3_kernel": 3,
            "pool3_kernel": 2,
            "dropout3": 0.15,
            "fc_units": 96,
            "learning_rate": LR,
            "optimizer": "Adam",
            "batch_size": BATCH_SIZE,
            "max_epochs": EPOCHS,
            "early_stop_patience": EARLY_STOP_PATIENCE,
        },
        "total_params": total_params,
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "best_val_acc": float(best_val_acc),
        "training_time_sec": round(total_train_sec, 2),
        "test_chunk_level": chunk_metrics,
        "test_song_level_modus": song_metrics,
        "history": history,
    }

    with open(OUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
