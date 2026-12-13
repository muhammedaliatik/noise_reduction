import os
import json
import platform
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import soundfile as sf
from pesq import pesq
from pystoi import stoi
from tqdm import tqdm


def compute_si_sdr(reference: np.ndarray, estimation: np.ndarray, eps: float = 1e-8) -> float:
    ref = reference.astype(np.float64) - np.mean(reference, dtype=np.float64)
    est = estimation.astype(np.float64) - np.mean(estimation, dtype=np.float64)
    ref_energy = np.dot(ref, ref)
    if ref_energy < 1e-12:
        return np.nan
    if np.allclose(ref, est, atol=1e-7, rtol=1e-5):
        return np.nan
    scale = np.dot(est, ref) / (ref_energy + eps)
    proj = scale * ref
    noise = est - proj
    noise_energy = np.dot(noise, noise)
    if noise_energy < 1e-12:
        return np.nan
    val = 10.0 * np.log10((np.dot(proj, proj) + eps) / (noise_energy + eps))
    return float(val) if np.isfinite(val) else np.nan


def _eval_one(args):
    row, pred_dir, fixed_delay_samples = args
    uid = row["sample_id"]
    clean_path = row["clean_path"]
    pred_path = os.path.join(pred_dir, f"{uid}.wav")

    base = {
        "sample_id": uid,
        "speaker_id": row.get("speaker_id", ""),
        "split": row.get("split", ""),
        "noise_type": row.get("noise_type", ""),
        "snr_db": row.get("snr_db", np.nan),
        "pesq_wb": np.nan,
        "stoi": np.nan,
        "si_sdr_db": np.nan,
        "duration_sec": np.nan,
        "len_diff_samples": 0,
        "pred_clipped": False,
        "pred_max_abs": np.nan,
        "status": "ok",
        "error_reason": "",
    }

    if not os.path.exists(pred_path):
        base["status"] = "failed"
        base["error_reason"] = "missing_prediction_file"
        return base
    if not os.path.exists(clean_path):
        base["status"] = "failed"
        base["error_reason"] = "missing_clean_reference"
        return base

    try:
        clean, sr_c = sf.read(clean_path, dtype="float32")
        pred, sr_p = sf.read(pred_path, dtype="float32")
    except Exception as e:
        base["status"] = "failed"
        base["error_reason"] = f"read_error:{e}"
        return base

    if sr_c != 16000 or sr_p != 16000:
        base["status"] = "failed"
        base["error_reason"] = f"sr_mismatch:{sr_c}/{sr_p}"
        return base
    if clean.ndim != 1 or pred.ndim != 1:
        base["status"] = "failed"
        base["error_reason"] = f"not_mono:{clean.ndim}/{pred.ndim}"
        return base
    if not (np.isfinite(clean).all() and np.isfinite(pred).all()):
        base["status"] = "failed"
        base["error_reason"] = "non_finite_samples"
        return base

    if fixed_delay_samples > 0 and len(pred) > fixed_delay_samples:
        pred = pred[fixed_delay_samples:]

    len_diff = len(pred) - len(clean)
    base["len_diff_samples"] = int(len_diff)
    if abs(len_diff) > 320:
        base["status"] = "failed"
        base["error_reason"] = f"excessive_length_mismatch:{len_diff}"
        return base

    L = min(len(clean), len(pred))
    clean, pred = clean[:L], pred[:L]
    base["duration_sec"] = round(L / 16000.0, 4)
    max_abs = float(np.max(np.abs(pred))) if L > 0 else 0.0
    base["pred_max_abs"] = round(max_abs, 5)
    base["pred_clipped"] = bool(max_abs >= 0.999)

    try:
        base["pesq_wb"] = float(pesq(16000, clean, pred, "wb"))
        base["stoi"] = float(stoi(clean, pred, 16000, extended=False))
        base["si_sdr_db"] = compute_si_sdr(clean, pred)
    except Exception as e:
        base["status"] = "failed"
        base["error_reason"] = f"metric_error:{e}"

    return base


def evaluate_predictions(
    manifest_csv: str,
    split: str,
    pred_dir: str,
    method_name: str,
    out_dir: str = None,
    rtf: float = None,
    total_params: int = None,
    trainable_params: int = None,
    fixed_delay_samples: int = 0,
    extra_meta: dict = None,
    num_workers: int = 2,
    verbose: bool = True,
):
    df_man = pd.read_csv(manifest_csv)
    sub = df_man[df_man["split"] == split].to_dict("records")
    assert len(sub) > 0, f"Manifest icinde split='{split}' bulunamadi!"

    tasks = [(row, pred_dir, fixed_delay_samples) for row in sub]
    results = []
    with ProcessPoolExecutor(max_workers=num_workers) as ex:
        iterator = ex.map(_eval_one, tasks, chunksize=16)
        if verbose:
            iterator = tqdm(iterator, total=len(tasks), desc=f"Eval [{method_name} | {split}]")
        for res in iterator:
            results.append(res)

    res_df = pd.DataFrame(results)
    ok_df = res_df[res_df["status"] == "ok"]

    summary = {
        "method": method_name,
        "split": split,
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "total_records": int(len(res_df)),
        "valid_records": int(len(ok_df)),
        "failed_records": int((res_df["status"] != "ok").sum()),
        "clipped_records": int(ok_df["pred_clipped"].sum()),
        "pesq_wb_mean": round(float(ok_df["pesq_wb"].mean()), 4) if len(ok_df) else np.nan,
        "pesq_wb_std": round(float(ok_df["pesq_wb"].std()), 4) if len(ok_df) else np.nan,
        "stoi_mean": round(float(ok_df["stoi"].mean()), 4) if len(ok_df) else np.nan,
        "stoi_std": round(float(ok_df["stoi"].std()), 4) if len(ok_df) else np.nan,
        "si_sdr_db_mean": round(float(ok_df["si_sdr_db"].dropna().mean()), 4) if len(ok_df["si_sdr_db"].dropna()) else np.nan,
        "si_sdr_valid_count": int(ok_df["si_sdr_db"].notna().sum()),
        "rtf": round(float(rtf), 6) if rtf is not None else None,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "fixed_delay_samples": fixed_delay_samples,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "pred_dir": pred_dir,
    }
    if extra_meta:
        summary["extra_meta"] = extra_meta

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        res_df.to_csv(os.path.join(out_dir, f"per_sample_{method_name}_{split}.csv"), index=False)
        with open(os.path.join(out_dir, f"summary_{method_name}_{split}.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    if verbose:
        print(
            f"\n[{method_name} | {split}] Gecerli: {summary['valid_records']}/{summary['total_records']} | "
            f"PESQ: {summary['pesq_wb_mean']:.4f} | STOI: {summary['stoi_mean']:.4f} | "
            f"SI-SDR: {summary['si_sdr_db_mean']:.2f} dB | RTF: {summary['rtf']}"
        )
    return summary, res_df
