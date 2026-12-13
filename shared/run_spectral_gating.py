"""Kilitli Spectral Gating (noisereduce) baseline cikarim modulu.

Temiz referans kullanilmadan yalnizca gurultulu giris uzerinden calisir.
Dogrulama (val) kumesinde secilen kilitli ayar:
    stationary=True, prop_decrease=0.75, n_std_thresh_stationary=1.5
"""

import json
import os
import time
import numpy as np
import noisereduce as nr
import soundfile as sf
from tqdm import tqdm


def run_locked_spectral_gating(noisy_dir: str, out_wav_dir: str, lock_json_path: str) -> float:
    with open(lock_json_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)["config"]

    os.makedirs(out_wav_dir, exist_ok=True)
    files = sorted([fn for fn in os.listdir(noisy_dir) if fn.endswith(".wav")])
    assert len(files) > 0, f"WAV bulunamadi: {noisy_dir}"

    # Isinma (RTF disinda tutulur)
    w_audio, _ = sf.read(os.path.join(noisy_dir, files[0]), dtype="float32")
    _ = nr.reduce_noise(y=w_audio, sr=16000, **cfg)

    proc_sec = 0.0
    audio_sec = 0.0
    for fname in tqdm(files, desc="Spectral Gating"):
        x, sr = sf.read(os.path.join(noisy_dir, fname), dtype="float32")
        assert sr == 16000
        audio_sec += len(x) / 16000.0

        t0 = time.perf_counter()
        y_hat = nr.reduce_noise(y=x, sr=16000, **cfg)
        proc_sec += (time.perf_counter() - t0)

        y_hat = np.clip(y_hat, -1.0, 1.0).astype(np.float32)
        sf.write(os.path.join(out_wav_dir, fname), y_hat, 16000, subtype="PCM_16")

    return proc_sec / audio_sec
