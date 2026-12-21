"""Local SonicLab web server using the project's trained checkpoints."""

import io
import json
import os
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parent
ROOT = WEB_DIR.parent
RUNTIME = WEB_DIR / ".runtime"
WEIGHTS = RUNTIME / "model_weights"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(RUNTIME / "deps"))
sys.path.insert(0, str(RUNTIME / "gtcrn-source"))

import numpy as np
from flask import Flask, jsonify, request, send_file
from scipy.io import wavfile

SR = 16000
MAX_SECONDS = 120
LOCK = threading.Lock()
MODEL_FILES = {
    "unet": "unet_scratch_best.pt",
    "demucs": "demucs_E6_best.pt",
    "gtcrn": "gtcrn_E4_best.pt",
    "gtcrn_e6": "gtcrn_dns3_E6_adamw_lr5e-5_fixed_s42_b5_ep05_best.pt",
}
MODELS = ("spectral_gating", "unet", "demucs", "gtcrn", "gtcrn_e6")
app = Flask(__name__, static_folder=str(WEB_DIR / "static"))
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024


@app.get("/")
def index():
    return app.send_static_file("index.html")


@lru_cache(maxsize=None)
def get_engine(method, device_preference="auto", cpu_threads=4):
    if method == "spectral_gating":
        import noisereduce as nr

        with (ROOT / "manifests/spectral_gating_lock.json").open(encoding="utf-8") as lock:
            config = json.load(lock)["config"]

        def enhance(wav):
            padding = max(0, 2048 - len(wav))
            padded = np.pad(wav, (0, padding))
            return nr.reduce_noise(y=padded, sr=SR, **config)[:len(wav)]

        return enhance, "CPU"

    import torch

    checkpoint_path = WEIGHTS / MODEL_FILES[method]
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model ağırlığı bulunamadı: {checkpoint_path.name}")
    if device_preference == "auto":
        device_preference = "cuda" if torch.cuda.is_available() else "cpu"
    if device_preference not in {"cpu", "cuda"}:
        raise ValueError(f"Unknown inference device: {device_preference}")
    if device_preference == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    device = torch.device(device_preference)
    if device.type == "cpu":
        torch.set_num_threads(min(cpu_threads, os.cpu_count() or 1))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    if method == "unet":
        from unet.model import SmallSTFTUNet2D

        model = SmallSTFTUNet2D()
        model.load_state_dict(checkpoint["model_state"])

        def predict(x):
            return model(x)[0]

    elif method == "demucs":
        from denoiser.pretrained import dns48

        model = dns48(pretrained=False)
        model.load_state_dict(checkpoint["model"])

        def predict(x):
            return model(x.unsqueeze(1)).squeeze(1)

    else:
        from gtcrn import GTCRN

        model = GTCRN()
        model.load_state_dict(checkpoint["model"] if method == "gtcrn_e6" else checkpoint["model_state_dict"])
        window = torch.hann_window(512, device=device)

        def predict(x):
            # Identical STFT/iSTFT configuration to 03_Caner_GTCRN.ipynb.
            spec = torch.stft(x, n_fft=512, hop_length=256, win_length=512,
                              window=window, return_complex=True)
            enhanced = model(torch.view_as_real(spec))
            if isinstance(enhanced, (list, tuple)):
                enhanced = enhanced[0]
            return torch.istft(torch.view_as_complex(enhanced.contiguous()),
                               n_fft=512, hop_length=256, win_length=512,
                               window=window, length=x.shape[-1])

    model.to(device).eval()

    @torch.inference_mode()
    def enhance(wav):
        # A short pad also satisfies centered STFT constraints for very short clips.
        original_length = len(wav)
        padded = np.pad(wav, (0, max(0, 1024 - original_length)))
        x = torch.from_numpy(padded.astype(np.float32, copy=False)).unsqueeze(0).to(device)
        output = predict(x).reshape(-1)[:original_length].cpu().numpy()
        return output

    # Load and check the actual model before advertising it as available.
    sample = np.zeros(SR, dtype=np.float32)
    warmup = enhance(sample)
    if warmup.shape != sample.shape or not np.isfinite(warmup).all():
        raise RuntimeError("Model başlangıç kontrolü başarısız oldu.")
    return enhance, torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"


def enhance_long(wav, engine):
    """Use overlapped inference for longer uploads to bound model memory use."""
    chunk_size = 8 * SR
    overlap = SR // 4
    if len(wav) <= chunk_size:
        return engine(wav)
    output = np.zeros(len(wav), dtype=np.float32)
    weights = np.zeros(len(wav), dtype=np.float32)
    for start in range(0, len(wav), chunk_size - overlap):
        end = min(len(wav), start + chunk_size)
        enhanced = engine(wav[start:end])
        window = np.ones(end - start, dtype=np.float32)
        fade = min(overlap, len(window))
        if start:
            window[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        if end < len(wav):
            window[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        output[start:end] += enhanced * window
        weights[start:end] += window
        if end == len(wav):
            break
    return output / np.maximum(weights, 1e-8)


@app.get("/api/models")
def list_models():
    model_status = {}
    with LOCK:
        for method in MODELS:
            try:
                _, device = get_engine(method)
                model_status[method] = {"available": True, "device": device}
            except Exception as error:
                app.logger.warning("%s unavailable: %s", method, error)
                model_status[method] = {
                    "available": False,
                    "reason": str(error) if isinstance(error, FileNotFoundError) else "Model başlatılamadı. Sunucu günlüğünü kontrol edin.",
                }
    return jsonify(models=model_status)


def decode_audio(file):
    rate, wav = wavfile.read(io.BytesIO(file.read()))
    if rate != SR or wav.ndim != 1:
        raise ValueError("Ses 16 kHz mono WAV olmalıdır.")
    if not 256 <= len(wav) <= MAX_SECONDS * SR:
        raise ValueError(f"Ses 16 ms ile {MAX_SECONDS} saniye arasında olmalıdır.")
    if wav.dtype != np.int16:
        raise ValueError("Ses PCM 16-bit WAV formatında olmalıdır.")
    return wav.astype(np.float32) / 32768.0


@app.post("/api/enhance")
def enhance_audio():
    method = request.form.get("model")
    uploaded = request.files.get("audio")
    if method not in MODELS or uploaded is None:
        return jsonify(error="Geçerli bir yöntem ve ses dosyası seçin."), 400
    try:
        wav = decode_audio(uploaded)
    except (ValueError, EOFError, OSError) as error:
        return jsonify(error=str(error) or "WAV dosyası okunamadı."), 400

    try:
        with LOCK:
            engine, device = get_engine(method)
            started = time.perf_counter()
            enhanced = engine(wav) if method == "spectral_gating" else enhance_long(wav, engine)
            elapsed = time.perf_counter() - started
        if len(enhanced) != len(wav) or not np.isfinite(enhanced).all():
            raise RuntimeError("Model geçersiz bir ses üretti.")
    except Exception:
        app.logger.exception("Audio processing failed for %s", method)
        return jsonify(error="Ses işlenemedi. Model durumunu ve sunucu günlüğünü kontrol edin."), 503

    buffer = io.BytesIO()
    pcm = np.rint(np.clip(enhanced, -1, 32767 / 32768) * 32768).astype(np.int16)
    wavfile.write(buffer, SR, pcm)
    buffer.seek(0)
    response = send_file(buffer, mimetype="audio/wav", download_name=f"soniclab-{method}.wav")
    response.headers["X-Processing-Seconds"] = f"{elapsed:.6f}"
    response.headers["X-RTF"] = f"{elapsed / (len(wav) / SR):.6f}"
    response.headers["X-Inference-Device"] = device
    response.headers["Cache-Control"] = "no-store"
    return response


@app.errorhandler(413)
def payload_too_large(_error):
    return jsonify(error="Dosya 20 MB sınırını aşıyor."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("SONICLAB_PORT", "7860")), threaded=True)
