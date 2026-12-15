from collections import Counter
import json
from pathlib import Path
import tempfile

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.functional as AF


APP_DIR = Path(__file__).resolve().parent
CKPT_PATH = APP_DIR / "outputs" / "ecapa1d_notebook" / "best_music_ecapa1d.pt"
EVAL_SUMMARY_PATH = APP_DIR / "outputs" / "ecapa1d_notebook" / "evaluation_summary.json"

SAMPLE_RATE = 16000
CHUNK_SEC = 5.0
TARGET_SAMPLES = int(SAMPLE_RATE * CHUNK_SEC)

ISLAND_DISPLAY = {
    "Bali_Nusa_Tenggara": "Bali & Nusa Tenggara",
    "Jawa": "Jawa",
    "Kalimantan": "Kalimantan",
    "Maluku": "Maluku",
    "Papua": "Papua",
    "Sulawesi": "Sulawesi",
    "Sumatera": "Sumatera",
}


class CepstralTransform(nn.Module):
    """6-channel [MFCC, delta, delta2]: Global-Std (train stats) + Per-Chunk CMVN."""

    def __init__(self, n_mfcc: int = 20):
        super().__init__()
        self.register_buffer("mean", torch.zeros(1, 3, n_mfcc, 1))
        self.register_buffer("std", torch.ones(1, 3, n_mfcc, 1))

    @staticmethod
    def add_deltas(x: torch.Tensor) -> torch.Tensor:
        d1 = AF.compute_deltas(x, win_length=5)
        d2 = AF.compute_deltas(d1, win_length=5)
        return torch.cat([x, d1, d2], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.add_deltas(x)
        global_norm = (feats - self.mean) / self.std
        c_mean = feats.mean(dim=-1, keepdim=True)
        c_std = feats.std(dim=-1, unbiased=False, keepdim=True).clamp_min(1e-5)
        return torch.cat([global_norm, (feats - c_mean) / c_std], dim=1)


def _conv_bn_silu(
    in_ch: int, out_ch: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, bias=False),
        nn.BatchNorm1d(out_ch),
        nn.SiLU(inplace=True),
    )


class SE1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(4, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x).unsqueeze(-1)


class SERes2Block1D(nn.Module):
    def __init__(self, channels: int = 256, scale: int = 4, kernel_size: int = 3, dilation: int = 2):
        super().__init__()
        assert channels % scale == 0
        self.scale = scale
        width = channels // scale
        pad = dilation * (kernel_size - 1) // 2
        self.proj_in = _conv_bn_silu(channels, channels, kernel_size=1)
        self.convs = nn.ModuleList(
            [_conv_bn_silu(width, width, kernel_size, padding=pad, dilation=dilation) for _ in range(scale - 1)]
        )
        self.proj_out = _conv_bn_silu(channels, channels, kernel_size=1)
        self.se = SE1D(channels, reduction=8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        splits = torch.chunk(self.proj_in(x), self.scale, dim=1)
        outs = [splits[0]]
        for i, conv in enumerate(self.convs):
            outs.append(conv(splits[i + 1] if i == 0 else splits[i + 1] + outs[-1]))
        return self.se(self.proj_out(torch.cat(outs, dim=1))) + x


class AttentiveStatsPool(nn.Module):
    def __init__(self, channels: int, bottleneck: int = 128):
        super().__init__()
        self.att = nn.Sequential(
            nn.Conv1d(channels, bottleneck, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(bottleneck, channels, kernel_size=1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        alpha = torch.softmax(self.att(h), dim=-1)
        mu = (alpha * h).sum(dim=-1)
        var = ((alpha * (h * h)).sum(dim=-1) - mu * mu).clamp_min(1e-5)
        return torch.cat([mu, torch.sqrt(var)], dim=1)


class MusicECAPA1D(nn.Module):
    def __init__(self, num_classes: int = 7, input_shape=(6, 20, 157)):
        super().__init__()
        in_channels = input_shape[0] * input_shape[1]
        self.stem = _conv_bn_silu(in_channels, 256, kernel_size=5, stride=2, padding=2)
        self.block1 = SERes2Block1D(channels=256, scale=4, kernel_size=3, dilation=2)
        self.block2 = SERes2Block1D(channels=256, scale=4, kernel_size=3, dilation=3)
        self.block3 = SERes2Block1D(channels=256, scale=4, kernel_size=3, dilation=4)
        self.mfa = _conv_bn_silu(768, 384, kernel_size=1)
        self.asp = AttentiveStatsPool(384, bottleneck=128)
        self.head = nn.Sequential(
            nn.BatchNorm1d(768),
            nn.Dropout(p=0.30),
            nn.Linear(768, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.20),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, f_dim, t = x.shape
        h0 = self.stem(x.reshape(b, c * f_dim, t))
        h1 = self.block1(h0)
        h2 = self.block2(h1)
        h3 = self.block3(h2)
        h = self.mfa(torch.cat([h1, h2, h3], dim=1))
        return self.head(self.asp(h))


@st.cache_resource
def load_model_bundle():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(CKPT_PATH, map_location=device, weights_only=False)

    model = MusicECAPA1D(num_classes=payload["num_classes"], input_shape=payload["input_shape"]).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    cepstral_tf = CepstralTransform(n_mfcc=payload["input_shape"][1]).to(device)
    cepstral_tf.load_state_dict(payload["transform_state_dict"])
    cepstral_tf.eval()

    cfg = payload.get("config", {})
    mfcc_tx = torchaudio.transforms.MFCC(
        sample_rate=cfg.get("sample_rate", SAMPLE_RATE),
        n_mfcc=cfg.get("n_mfcc", 20),
        dct_type=2,
        norm="ortho",
        log_mels=False,
        melkwargs={
            "n_fft": cfg.get("n_fft", 2048),
            "hop_length": cfg.get("hop_length", 512),
            "n_mels": cfg.get("n_mels", 128),
            "mel_scale": "slaney",
            "norm": "slaney",
            "center": True,
        },
    ).to(device)

    return model, cepstral_tf, mfcc_tx, payload, device


def split_audio_into_chunks(y: np.ndarray, hop_sec: float = 5.0) -> np.ndarray:
    """Split 1D mono waveform into fixed 5-second chunks (pad last chunk if needed)."""
    if len(y) == 0:
        return np.zeros((1, TARGET_SAMPLES), dtype=np.float32)

    hop_samples = max(1, int(SAMPLE_RATE * hop_sec))
    chunks = []
    if len(y) <= TARGET_SAMPLES:
        padded = np.zeros(TARGET_SAMPLES, dtype=np.float32)
        padded[: len(y)] = y
        chunks.append(padded)
    else:
        for start in range(0, len(y), hop_samples):
            seg = y[start : start + TARGET_SAMPLES]
            if len(seg) < TARGET_SAMPLES:
                if len(seg) < int(0.5 * SAMPLE_RATE) and chunks:
                    break
                padded = np.zeros(TARGET_SAMPLES, dtype=np.float32)
                padded[: len(seg)] = seg
                seg = padded
            chunks.append(seg.astype(np.float32))
            if start + TARGET_SAMPLES >= len(y):
                break
    return np.stack(chunks, axis=0)


@torch.no_grad()
def predict_audio(chunks: np.ndarray, model, cepstral_tf, mfcc_tx, class_names, device):
    wav_tensor = torch.from_numpy(chunks).to(device=device, dtype=torch.float32)
    mfcc_tensor = mfcc_tx(wav_tensor).unsqueeze(1)
    feat_6ch = cepstral_tf(mfcc_tensor)
    logits = model(feat_6ch)
    probs = F.softmax(logits.float(), dim=-1).cpu().numpy()

    chunk_preds = probs.argmax(axis=1).tolist()
    vote_counts = Counter(chunk_preds)
    modus_idx = vote_counts.most_common(1)[0][0]
    mean_probs = probs.mean(axis=0)

    return {
        "predicted_class": class_names[modus_idx],
        "mean_probs": mean_probs,
        "chunk_probs": probs,
        "vote_counts": {class_names[k]: int(v) for k, v in vote_counts.most_common()},
        "sample_6ch": feat_6ch[0].cpu().numpy(),
    }


def main():
    st.set_page_config(
        page_title="Klasifikasi Musik Tradisional Indonesia (ECAPA-1D)",
        page_icon="🎵",
        layout="wide",
    )

    st.title("🎵 Klasifikasi Asal Wilayah Musik Tradisional Indonesia")
    st.caption(
        "Model **MusicECAPA1D** (Multi-Scale SE-Res2Net-1D + Attentive Statistics Pooling) dengan fitur **6-Channel MFCC** "
        "untuk 7 klaster pulau pada dataset `Unified_Pulau`."
    )

    if not CKPT_PATH.exists():
        st.error(f"Checkpoint model tidak ditemukan di `{CKPT_PATH}`.")
        st.stop()

    model, cepstral_tf, mfcc_tx, payload, device = load_model_bundle()
    class_names = payload["class_names"]

    with st.sidebar:
        st.header("Informasi Model")
        st.markdown(
            f"- **Arsitektur:** `MusicECAPA1D`\n"
            f"- **Best Epoch:** `{payload.get('best_epoch', '-')}`\n"
            f"- **Best Val Song F1:** `{payload.get('best_val_song_f1', 0.0) * 100:.2f}%`\n"
            f"- **Device:** `{device.type.upper()}`\n"
            f"- **Sample Rate:** `{SAMPLE_RATE} Hz` | **Window:** `{CHUNK_SEC:.0f}s`"
        )
        hop_sec = st.slider(
            "Stride antar chunk (detik)",
            min_value=2.5,
            max_value=5.0,
            value=5.0,
            step=0.5,
            help="Gunakan 2.5s untuk overlapping 50%, atau 5.0s untuk non-overlapping.",
        )

        if EVAL_SUMMARY_PATH.exists():
            with open(EVAL_SUMMARY_PATH, encoding="utf-8") as f:
                summary = json.load(f)
            test_song = summary.get("test", {}).get("song", {})
            if test_song:
                st.divider()
                st.subheader("Performa Held-Out Test")
                st.metric("Song-Level Accuracy", f"{test_song.get('accuracy', 0) * 100:.2f}%")
                st.metric("Song-Level Macro F1", f"{test_song.get('macro_f1', 0) * 100:.2f}%")

    uploaded = st.file_uploader(
        "Unggah file audio musik tradisional (.wav, .mp3, .m4a, .ogg, .flac)",
        type=["wav", "mp3", "m4a", "ogg", "flac"],
    )

    if uploaded is None:
        st.info("Silakan unggah file audio untuk memulai prediksi asal klaster pulau.")
        return

    st.audio(uploaded)

    suffix = Path(uploaded.name).suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getbuffer())
        tmp_path = Path(tmp.name)

    try:
        with st.spinner("Memuat audio, mengekstrak 6-channel MFCC, dan menjalankan inferensi..."):
            y, _ = librosa.load(str(tmp_path), sr=SAMPLE_RATE, mono=True)
            duration_sec = len(y) / SAMPLE_RATE
            chunks = split_audio_into_chunks(y, hop_sec=hop_sec)
            res = predict_audio(chunks, model, cepstral_tf, mfcc_tx, class_names, device)
    finally:
        tmp_path.unlink(missing_ok=True)

    pred_raw = res["predicted_class"]
    pred_label = ISLAND_DISPLAY.get(pred_raw, pred_raw)
    pred_idx = class_names.index(pred_raw)
    pred_conf = float(res["mean_probs"][pred_idx]) * 100.0

    col1, col2, col3 = st.columns(3)
    col1.metric("Prediksi Klaster Pulau", pred_label)
    col2.metric("Rata-rata Probabilitas", f"{pred_conf:.2f}%")
    col3.metric("Durasi & Jumlah Chunk", f"{duration_sec:.1f}s ({len(chunks)} chunks)")

    st.subheader("Distribusi Probabilitas Rata-rata per Pulau")
    prob_df = pd.DataFrame(
        {
            "Klaster Pulau": [ISLAND_DISPLAY.get(c, c) for c in class_names],
            "Probabilitas (%)": res["mean_probs"] * 100.0,
            "Jumlah Vote Chunk": [res["vote_counts"].get(c, 0) for c in class_names],
        }
    ).sort_values("Probabilitas (%)", ascending=False)

    st.bar_chart(prob_df.set_index("Klaster Pulau")["Probabilitas (%)"])
    st.dataframe(prob_df, use_container_width=True, hide_index=True)

    with st.expander("Visualisasi 6-Channel MFCC (Chunk Pertama)"):
        ch_titles = (
            "Global-Std: MFCC",
            "Global-Std: Delta (Δ)",
            "Global-Std: Delta-Delta (Δ²)",
            "Per-Chunk CMVN: MFCC",
            "Per-Chunk CMVN: Delta (Δ)",
            "Per-Chunk CMVN: Delta-Delta (Δ²)",
        )
        fig, axes = plt.subplots(2, 3, figsize=(13, 5.5), sharex=True, sharey=True)
        for idx_ch, ax in enumerate(axes.flat):
            img = res["sample_6ch"][idx_ch]
            vmax = float(np.percentile(np.abs(img), 98)) or 1.0
            ax.imshow(img, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            ax.set_title(ch_titles[idx_ch], fontsize=9, fontweight="bold")
        fig.tight_layout()
        st.pyplot(fig)


if __name__ == "__main__":
    main()
