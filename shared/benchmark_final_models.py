"""Measure the four locked models under the same full-test hardware protocol."""

import argparse
import gc
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shared.evaluate import evaluate_predictions

METHODS = {
    "spectral_gating": ("spectral_gating", 0, 0),
    "unet": ("unet_scratch", 1942289, 1942289),
    "demucs": ("demucs_E6", 18867937, 18867937),
    "gtcrn": ("gtcrn_E4", 48245, 23669),
}


def get_cpu_name():
    if platform.system() == "Windows":
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        with key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def benchmark_method(method, device, threads, recordings, output_dir):
    import torch
    from web.app import get_engine

    engine, device_label = get_engine(method, device, threads)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    for _, waveform in recordings[:5]:
        engine(waveform)
    if device == "cuda":
        torch.cuda.synchronize()

    elapsed = 0.0
    for sample_id, waveform in tqdm(recordings, desc=f"{method} [{device}]", mininterval=2):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        result = engine(waveform)
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed += time.perf_counter() - start
        if result.shape != waveform.shape or not np.isfinite(result).all():
            raise ValueError(f"Invalid {method} result: {sample_id}")
        if output_dir is not None:
            sf.write(output_dir / f"{sample_id}.wav", np.clip(result, -1.0, 1.0), 16000, subtype="PCM_16")

    seconds = sum(len(waveform) for _, waveform in recordings) / 16000
    get_engine.cache_clear()
    del engine
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return {"device": device_label, "processing_seconds": round(elapsed, 6), "audio_seconds": round(seconds, 6), "rtf": round(elapsed / seconds, 6), "record_count": len(recordings)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--disable-mkldnn", action="store_true", help="Use the same native CPU kernels for all neural networks.")
    args = parser.parse_args()

    import torch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.disable_mkldnn:
        torch.backends.mkldnn.enabled = False
    manifest = args.manifest.resolve()
    frame = pd.read_csv(manifest)
    frame = frame.loc[frame["split"] == "test"].sort_values("sample_id")
    if len(frame) != 824 or frame["sample_id"].nunique() != 824 or set(frame["speaker_id"]) != {"p232", "p257"}:
        raise ValueError("Unexpected official test manifest")

    recordings = []
    for row in frame.itertuples(index=False):
        waveform, rate = sf.read(row.noisy_path, dtype="float32")
        if rate != 16000 or waveform.ndim != 1 or not np.isfinite(waveform).all():
            raise ValueError(f"Invalid waveform: {row.sample_id}")
        recordings.append((row.sample_id, waveform))

    results_dir = args.results_dir.resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir = args.work_dir.resolve() / "fair_predictions"
    benchmark_path = results_dir / "rtf_benchmark.json"
    record = {
        "split": "test",
        "record_count": len(recordings),
        "platform": platform.platform(),
        "cpu": get_cpu_name(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cpu_threads": args.threads,
        "library_threads": {name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "mkldnn_enabled": torch.backends.mkldnn.enabled,
        "torch_version": torch.__version__,
        "warmup_records": 5,
        "timing_protocol": "Full utterance, batch size 1; input/output in host memory. Includes model computation, STFT/iSTFT and applicable GPU transfers; excludes WAV I/O, model loading, evaluation and warm-up.",
        "methods": {},
    }

    for method, (name, _, _) in METHODS.items():
        output_dir = predictions_dir / name
        print(f"Measuring {name} on shared CPU", flush=True)
        entry = {"cpu": benchmark_method(method, "cpu", args.threads, recordings, output_dir)}
        if method != "spectral_gating" and torch.cuda.is_available():
            print(f"Measuring {name} on shared GPU", flush=True)
            entry["gpu"] = benchmark_method(method, "cuda", args.threads, recordings, None)
        record["methods"][name] = entry
        print(f"{name}: {entry}", flush=True)
        benchmark_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

    common = dict(manifest_csv=str(manifest), split="test", out_dir=str(results_dir), num_workers=args.workers)
    evaluate_predictions(**common, pred_dir=str(Path(frame.iloc[0].noisy_path).parent), method_name="noisy_input", total_params=0, trainable_params=0)
    for _, (name, params, trainable) in METHODS.items():
        entry = record["methods"][name]
        print(f"Evaluating {name} CPU outputs", flush=True)
        evaluate_predictions(**common, pred_dir=str(predictions_dir / name), method_name=name,
                             rtf=entry["cpu"]["rtf"], total_params=params, trainable_params=trainable,
                             extra_meta={"device": record["cpu"], "cpu_threads": args.threads,
                                         "gpu_rtf": entry.get("gpu", {}).get("rtf"), "gpu_device": record["gpu"]})


if __name__ == "__main__":
    main()
