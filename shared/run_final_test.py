"""Evaluate the locked U-Net and Spectral Gating models on official VBD test data."""

import argparse
import io
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.evaluate import evaluate_predictions


def prepare_test_data(parquet_path, manifest_path, work_dir):
    """Check the official evaluation IDs and extract their paired 16 kHz WAVs."""
    import pyarrow.parquet as pq

    manifest = pd.read_csv(manifest_path)
    test = manifest.loc[manifest["split"] == "test"].copy().reset_index(drop=True)
    expected = set(test["sample_id"])
    if len(test) != 824 or len(expected) != 824 or set(test["speaker_id"]) != {"p232", "p257"}:
        raise ValueError("Unexpected official test manifest")

    data_dir = work_dir / "data" / "test"
    for role in ("clean", "noisy"):
        (data_dir / role).mkdir(parents=True, exist_ok=True)

    seen = set()
    for batch in pq.ParquetFile(parquet_path).iter_batches(batch_size=32, columns=["id", "clean", "noisy"]):
        for row in batch.to_pylist():
            sample_id = row["id"].strip()
            if sample_id not in expected or sample_id in seen:
                raise ValueError(f"Unexpected or duplicate test sample: {sample_id}")
            lengths = []
            for role in ("clean", "noisy"):
                audio, rate = sf.read(io.BytesIO(row[role]["bytes"]), dtype="float32")
                if rate != 16000 or audio.ndim != 1 or not np.isfinite(audio).all():
                    raise ValueError(f"Invalid test audio: {sample_id} ({role})")
                lengths.append(len(audio))
                sf.write(data_dir / role / f"{sample_id}.wav", audio, rate, subtype="PCM_16")
            if lengths[0] != lengths[1]:
                raise ValueError(f"Clean and noisy length mismatch: {sample_id}")
            seen.add(sample_id)

    if seen != expected:
        raise ValueError(f"Missing test samples: {expected - seen}")
    for role in ("clean", "noisy"):
        test[f"{role}_path"] = test["sample_id"].map(lambda uid: str(data_dir / role / f"{uid}.wav"))
    local_manifest = work_dir / "test_manifest.csv"
    test.to_csv(local_manifest, index=False)
    print(f"Prepared {len(test)} paired test recordings", flush=True)
    return local_manifest, data_dir


def main():
    import torch
    from shared.run_spectral_gating import run_locked_spectral_gating
    from unet.model import SmallSTFTUNet2D
    from unet.train_unet import run_inference_and_rtf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "test_vb")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    work_dir = args.work_dir.resolve()
    results_dir = args.results_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    manifest, data_dir = prepare_test_data(args.parquet, args.manifest, work_dir)
    common = dict(manifest_csv=str(manifest), split="test", out_dir=str(results_dir), num_workers=args.workers)

    spectral_dir = work_dir / "predictions" / "spectral_gating"
    unet_dir = work_dir / "predictions" / "unet_scratch"
    print("Spectral Gating inference", flush=True)
    spectral_rtf = run_locked_spectral_gating(str(data_dir / "noisy"), str(spectral_dir), str(ROOT / "manifests" / "spectral_gating_lock.json"))

    print("U-Net scratch inference", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SmallSTFTUNet2D().to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    params = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    unet_rtf = run_inference_and_rtf(model, str(data_dir.parent), "test", str(unet_dir), device=device)
    unet_device = torch.cuda.get_device_name() if device == "cuda" else "CPU"
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    print("Evaluation: noisy input baseline", flush=True)
    evaluate_predictions(**common, pred_dir=str(data_dir / "noisy"), method_name="noisy_input", total_params=0, trainable_params=0)
    print("Evaluation: locked Spectral Gating", flush=True)
    evaluate_predictions(**common, pred_dir=str(spectral_dir), method_name="spectral_gating", rtf=spectral_rtf, total_params=0, trainable_params=0,
                         extra_meta={"device": "CPU", "configuration": "sg_stat_p075"})
    print("Evaluation: U-Net scratch", flush=True)
    evaluate_predictions(**common, pred_dir=str(unet_dir), method_name="unet_scratch", rtf=unet_rtf, total_params=params, trainable_params=trainable,
                         extra_meta={"device": unet_device, "configuration": "compressed_hybrid", "epoch": ckpt.get("epoch")})


if __name__ == "__main__":
    main()
