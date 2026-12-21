"""Download the shared checkpoints into the local SonicLab runtime."""

import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


WEIGHTS = Path(__file__).resolve().parent / ".runtime" / "model_weights"
CHECKPOINTS = {
    "unet": (
        "unet_scratch_best.pt",
        "15vIrYG0PfLDyyUO184r3H4kDxXlOc0hb",
        "60595efccade3440db91210b7cf3593dd82ddbedc6b63b86839b5b9a4fa5d74d",
    ),
    "demucs": (
        "demucs_E6_best.pt",
        "1NbuCa0_N-1TDe0SWNTD-gTnvAqW-yt6z",
        "c1ba95b4914f0573fe997b03def07b125e23db0f9a812099ab3889d52ccc68fd",
    ),
    "gtcrn": (
        "gtcrn_E4_best.pt",
        "1LnW7G67k4tTqG3SbhXpvUDpHpB-5Xwol",
        "299377df89f02cca079d71fa6cc54fad48eab2172d04bff124a3ff28a79bcce2",
    ),
    "gtcrn_e6": (
        "gtcrn_dns3_E6_adamw_lr5e-5_fixed_s42_b5_ep05_best.pt",
        "13xdu9U0hJoz8V_duH4ssVGkxbY4IdM8u",
        "bc489ffc558f041e6f9af560742429611e38165693ac1b57fb9564f35a529917",
    ),
}
ACTIVE_CHECKPOINTS = ("unet", "demucs", "gtcrn_e6")


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_weight(method, directory=WEIGHTS):
    filename, file_id, expected_hash = CHECKPOINTS[method]
    destination = directory / filename
    if destination.is_file():
        return destination

    import gdown

    directory.mkdir(parents=True, exist_ok=True)
    print(f"Drive'dan indiriliyor: {filename}", flush=True)
    with TemporaryDirectory(dir=directory, prefix="download-") as temporary:
        partial = Path(temporary) / filename
        result = gdown.download(id=file_id, output=str(partial), quiet=False)
        if not result or not partial.is_file() or file_sha256(partial) != expected_hash:
            raise RuntimeError(f"Checkpoint doğrulanamadı: {filename}")
        partial.replace(destination)
    return destination


def main():
    missing = [method for method in ACTIVE_CHECKPOINTS if not (WEIGHTS / CHECKPOINTS[method][0]).is_file()]
    if not missing:
        print("Tüm model ağırlıkları hazır.")
        return 0

    if importlib.util.find_spec("gdown") is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "gdown>=5,<8"])

    failed = []
    for method in missing:
        try:
            ensure_weight(method)
        except Exception as error:
            name, file_id, _ = CHECKPOINTS[method]
            print(f"{name}: {error}\nhttps://drive.google.com/file/d/{file_id}/view", file=sys.stderr)
            failed.append(method)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
