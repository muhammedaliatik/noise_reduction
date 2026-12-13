"""2D STFT U-Net (Scratch) Veri Yükleyici, Eğitim ve GPU RTF Çıkarım Kodu."""

import os
import random
import time
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from unet.model import SmallSTFTUNet2D, compute_unet_loss


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class VBDemandSegmentDataset(Dataset):
    def __init__(self, split_dir: str, segment_len: int = 32000, deterministic: bool = False):
        self.clean_dir = os.path.join(split_dir, "clean")
        self.noisy_dir = os.path.join(split_dir, "noisy")
        self.files = sorted([f for f in os.listdir(self.clean_dir) if f.endswith(".wav")])
        self.segment_len = segment_len
        self.deterministic = deterministic

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        c, _ = sf.read(os.path.join(self.clean_dir, fname), dtype="float32")
        n, _ = sf.read(os.path.join(self.noisy_dir, fname), dtype="float32")
        L = len(c)
        if L >= self.segment_len:
            start = 0 if self.deterministic else random.randint(0, L - self.segment_len)
            c = c[start : start + self.segment_len]
            n = n[start : start + self.segment_len]
        else:
            pad = self.segment_len - L
            c = np.pad(c, (0, pad))
            n = np.pad(n, (0, pad))
        return torch.from_numpy(n), torch.from_numpy(c)


@torch.no_grad()
def run_inference_and_rtf(
    model: nn.Module,
    local_data_dir: str,
    split: str,
    out_wav_dir: str,
    device: str = "cuda",
) -> float:
    os.makedirs(out_wav_dir, exist_ok=True)
    noisy_dir = os.path.join(local_data_dir, split, "noisy")
    files = sorted([f for f in os.listdir(noisy_dir) if f.endswith(".wav")])
    model.eval()

    # GPU Isinma (RTF disinda tutulur)
    for wf in files[:5]:
        w_arr, _ = sf.read(os.path.join(noisy_dir, wf), dtype="float32")
        w_t = torch.from_numpy(w_arr).unsqueeze(0).to(device)
        _ = model(w_t)
    if device == "cuda":
        torch.cuda.synchronize()

    total_proc_sec = 0.0
    total_audio_sec = 0.0

    for fname in tqdm(files, desc=f"Inference [{split}]"):
        x_np, _ = sf.read(os.path.join(noisy_dir, fname), dtype="float32")
        total_audio_sec += len(x_np) / 16000.0
        x_t = torch.from_numpy(x_np).unsqueeze(0).to(device)

        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        enh_t, _ = model(x_t)

        if device == "cuda":
            torch.cuda.synchronize()
        total_proc_sec += (time.perf_counter() - t0)

        enh_np = np.clip(enh_t.squeeze(0).cpu().numpy(), -1.0, 1.0).astype(np.float32)
        sf.write(os.path.join(out_wav_dir, fname), enh_np, 16000, subtype="PCM_16")

    return total_proc_sec / total_audio_sec


def train_unet_experiment(
    local_data_dir: str,
    exp_name: str,
    loss_mode: str,
    epochs: int,
    lr: float = 1e-3,
    batch_size: int = 32,
    seed: int = 42,
    save_ckpt_path: str = None,
):
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_ds = VBDemandSegmentDataset(os.path.join(local_data_dir, "train"), segment_len=32000, deterministic=False)
    val_ds = VBDemandSegmentDataset(os.path.join(local_data_dir, "val"), segment_len=32000, deterministic=True)

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = SmallSTFTUNet2D(base_ch=16, n_fft=512, hop_length=128, win_length=512).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    best_val_loss = float("inf")
    history = []

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        tr_losses = []
        for noisy_b, clean_b in train_loader:
            noisy_b = noisy_b.to(device, non_blocking=True)
            clean_b = clean_b.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            enh_wav, enh_mag = model(noisy_b)
            loss = compute_unet_loss(model, enh_wav, enh_mag, clean_b, loss_mode=loss_mode)
            assert torch.isfinite(loss), f"Kayip sonlu degil: {loss.item()}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            tr_losses.append(loss.item())

        model.eval()
        va_losses = []
        with torch.no_grad():
            for noisy_b, clean_b in val_loader:
                noisy_b = noisy_b.to(device, non_blocking=True)
                clean_b = clean_b.to(device, non_blocking=True)
                enh_wav, enh_mag = model(noisy_b)
                vloss = compute_unet_loss(model, enh_wav, enh_mag, clean_b, loss_mode=loss_mode)
                va_losses.append(vloss.item())

        tr_m, va_m = float(np.mean(tr_losses)), float(np.mean(va_losses))
        scheduler.step(va_m)
        cur_lr = optimizer.param_groups[0]["lr"]
        history.append({"epoch": ep, "train_loss": tr_m, "val_loss": va_m, "lr": cur_lr})

        tag = ""
        if va_m < best_val_loss:
            best_val_loss = va_m
            tag = " *BEST*"
            if save_ckpt_path:
                os.makedirs(os.path.dirname(save_ckpt_path), exist_ok=True)
                torch.save(
                    {
                        "epoch": ep,
                        "model_state": model.state_dict(),
                        "loss_mode": loss_mode,
                        "val_loss": va_m,
                        "history": history,
                    },
                    save_ckpt_path,
                )
        print(f"[{exp_name}] Epoch {ep:02d}/{epochs:02d} | train={tr_m:.5f} | val={va_m:.5f} | lr={cur_lr:.1e} | {time.time()-t_ep:.1f}s{tag}")

    return model, history
