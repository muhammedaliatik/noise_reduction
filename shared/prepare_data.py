"""VoiceBank + DEMAND (16 kHz) kilitli veri indirme ve bolumleme araci.

Drive uzerindeki `manifests/val_speakers_lock.json` (`['p230', 'p274']`) kilidini
okuyarak her Colab oturumunda birebir ayni 10.724 train / 848 val / 824 test
WAV klasor yapisini olusturur.
"""

import json
import os
import numpy as np
import soundfile as sf
from datasets import load_dataset
from tqdm import tqdm


def prepare_locked_vbd_16k(lock_json_path: str, local_data_dir: str = "/content/data") -> dict:
    with open(lock_json_path, "r", encoding="utf-8") as f:
        val_speakers = set(json.load(f)["val_speakers"])

    sentinel = os.path.join(local_data_dir, "test", "clean", "p232_001.wav")
    if not os.path.exists(sentinel):
        ds = load_dataset("JacobLinCool/VoiceBank-DEMAND-16k")
        for split in ["train", "val", "test"]:
            os.makedirs(os.path.join(local_data_dir, split, "clean"), exist_ok=True)
            os.makedirs(os.path.join(local_data_dir, split, "noisy"), exist_ok=True)

        for row in tqdm(ds["train"], desc="Train/Val WAV yaziliyor"):
            uid = row["id"].strip()
            split = "val" if uid.split("_")[0] in val_speakers else "train"
            c_arr = np.asarray(row["clean"]["array"], dtype=np.float32)
            n_arr = np.asarray(row["noisy"]["array"], dtype=np.float32)
            sf.write(os.path.join(local_data_dir, split, "clean", f"{uid}.wav"), c_arr, 16000, subtype="PCM_16")
            sf.write(os.path.join(local_data_dir, split, "noisy", f"{uid}.wav"), n_arr, 16000, subtype="PCM_16")

        for row in tqdm(ds["test"], desc="Test WAV yaziliyor"):
            uid = row["id"].strip()
            c_arr = np.asarray(row["clean"]["array"], dtype=np.float32)
            n_arr = np.asarray(row["noisy"]["array"], dtype=np.float32)
            sf.write(os.path.join(local_data_dir, "test", "clean", f"{uid}.wav"), c_arr, 16000, subtype="PCM_16")
            sf.write(os.path.join(local_data_dir, "test", "noisy", f"{uid}.wav"), n_arr, 16000, subtype="PCM_16")

    counts = {
        s: len(os.listdir(os.path.join(local_data_dir, s, "clean")))
        for s in ["train", "val", "test"]
    }
    return counts


if __name__ == "__main__":
    counts = prepare_locked_vbd_16k(
        lock_json_path="/content/proj_drive/manifests/val_speakers_lock.json",
        local_data_dir="/content/data",
    )
    print("Hazirlanan dosya sayilari:", counts)
