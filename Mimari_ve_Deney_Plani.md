# Gürültü Azaltmalı Ses Temizleme — Mimari, Veri Hazırlığı ve Deney Planı

**Proje Adı:** Konuşma Sinyallerinde Gürültü Azaltma Yöntemlerinin Karşılaştırılması ve Transfer Öğrenmenin Performansa Etkisi  
**Ekip:** Mali, Bayram (Enes), Caner  
**Veri Seti:** VoiceBank + DEMAND (`16 kHz, 16-bit PCM Mono WAV` — `JacobLinCool/VoiceBank-DEMAND-16k` + Resmî `logfiles.zip`)  
**Ölçüm Metrikleri:** PESQ (Wideband, 16 kHz), STOI, SI-SDR (dB), RTF (Çıkarım Hızı)  
**Son Güncelleme:** 13 Aralık 2026 *(Veri indirme, doğrulama, kilitli konuşmacı ayrımı ve Drive klasör yapısı tamamlandı)*

---

## 1. Kesinleşen Ekip Görev Dağılımı

| Sorumlu | Model / Sorumluluk | Mimari Yaklaşım | Parametre | Notebook Adı |
| :--- | :--- | :--- | :---: | :--- |
| **Mali** | **Küçük 2D STFT U-Net (Scratch)** + Veri Altyapısı | Zaman-frekans genlik maskesi (sıfırdan eğitim) | ~1–3M | `01_Mali_UNet.ipynb` |
| **Bayram** | **Demucs (`dns48`)** (Zero-Shot + Fine-Tune E0–E6) | Ham dalga alanı (1D U-Net + LSTM) | ~18.9M | `02_Bayram_Demucs.ipynb` |
| **Caner** | **GTCRN (`DNS3`)** (Zero-Shot + Fine-Tune E0–E6) + Literatür | Zaman-frekans alanı (ultra hafif maskeleme) | ~48K | `03_Caner_GTCRN.ipynb` |
| **Ortak** | `Spectral Gating`, `evaluate.py`, Türkçe Test (30/360), Demo | Klasik DSP + Ortak Hakem + Yerel Arayüz | — | `00_Veri_Hazirlama.ipynb` |

> **Neden `dns48` ve `DNS3` ağırlıkları?** Bu iki hazır ağırlık VoiceBank+DEMAND verisini görmemiştir; böylece fine-tune etkisi (`Fine-Tuned puanı − Zero-Shot puanı`) veri sızıntısı olmadan ölçülür.

---

## 2. Genel Sistem Mimarisi

```text
VoiceBank + DEMAND (16 kHz Mono WAV)
       │
       ▼
Kilitli Veri Ayrımı: Train (10.724) / Val (848) / Test (824 - Kilitli)
       │
       ├──► [1] İşlenmemiş Gürültülü Giriş (Referans Alt Sınır)         ──┐
       ├──► [2] Spectral Gating            (Klasik DSP - Yapay Zekasız) ──┤
       ├──► [3] Küçük 2D U-Net (Mali)      (Sıfırdan Eğitim)            ──┤
       ├──► [4] Demucs dns48 (Bayram)      (E0 Zero-Shot & Fine-Tune)   ──┼──► evaluate.py (Tek Hakem)
       └──► [5] GTCRN DNS3 (Caner)         (E0 Zero-Shot & Fine-Tune)   ──┘    PESQ / STOI / SI-SDR / RTF
                                                                                     │
                                                                                     ▼
                                                            Tablolar + Grafikler + Türkçe Test + Web Demo
```

- **Önemli Kural:** Tüm model seçimi, erken durdurma (early stopping), eşik ayarı ve hiperparametre elemesi **yalnızca `val` (848 kayıt)** kümesinde yapılır. Resmî **`test` (824 kayıt)** ve **Türkçe test (360 karışım + 30 temiz)** kümelerine tüm ayarlar kilitlendikten sonra en son aşamada yalnız 1 kez girilir.

---

## 3. Tamamlanan Veri Hazırlığı Özeti (Arkadaşlar İçin Rehber)

Mali tarafından `00_Veri_Hazirlama.ipynb` üzerinde veri hazırlığı çalıştırılmış, sızıntı/anomali kontrolleri yapılmış ve Google Drive’a kalıcı olarak kilitlenmiştir.

### 3.1. Doğrulanan Veri Kümesi Sayıları (`0` Anomali, `0` Kırpılma, `0` Sızıntı)

| Bölüm (`split`) | Kayıt Sayısı | Konuşmacı Sayısı | Konuşmacı Kimlikleri | Toplam Süre | Eşleşmeyen Etiket | Kırpılma (`clipped`) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **`train`** | **10.724** | 26 | 26 eğitim konuşmacısı | 8.64 saat | 0 | 0 |
| **`val`** | **848** | 2 | **`p230`, `p274`** *(seed=42 ile kilitli)* | 0.75 saat | 0 | 0 |
| **`test`** *(Kilitli)* | **824** | 2 | **`p232`, `p257`** | 0.58 saat | 0 | 0 |
| **Toplam** | **12.396** | **30** | Kesişim = `0` (sızıntı yok) | **9.97 saat** | **0** | **0** |

**Resmî Test Kümesi Gürültü × SNR Dağılımı (Doğrulandı — Toplam 824 Kayıt):**
- `bus` (164), `cafe` (164), `living` (166), `office` (164), `psquare` (166)
- SNR seviyeleri: `2.5 dB` (207), `7.5 dB` (206), `12.5 dB` (207), `17.5 dB` (204)

### 3.2. Google Drive’da Hazır Bulunan Klasör ve Dosyalar

Ortak klasör yolu: **`Drive'ım > Gürültü Azaltma Projesi - Ses İşleme`** *(Colab içinde boşluksuz kısayol: `/content/proj_drive`)*

- `manifests/vb_demand_split.csv` → 12.396 kaydın tam tablosu (`sample_id, speaker_id, split, clean_path, noisy_path, noise_type, snr_db...`)
- `manifests/val_speakers_lock.json` → Doğrulama konuşmacıları kilidi (`["p230", "p274"]`)
- `manifests/logfiles.zip` → Edinburgh DataShare resmî gürültü/SNR logları *(Mac `._` gizli dosyaları filtrelendi)*
- `manifests/data_audit_report.json` → Veri denetim özeti
- `manifests/spectral_gating_lock.json` → Doğrulamada kazanan Spectral Gating ayarı (`stationary=True, prop_decrease=0.75, n_std_thresh_stationary=1.5`)
- `shared/evaluate.py` → Tüm ekibin ortak çağıracağı resmi ölçüm modülü (`PESQ-WB, STOI, SI-SDR, RTF`)
- `01_pretrained_originals/`, `02_turkish_data/`, `03_checkpoints/{unet,demucs,gtcrn}/`, `04_outputs_wav/`, `05_results_backup/`

### 3.3. Bayram ve Caner Yeni Colab Oturumu Açtığında Ne Yapacak?

> **Önemli:** Colab oturumu kapanınca geçici `/content/data` klasörü sıfırlanır. Ham 12.396 WAV dosyasını Drive’a koymuyoruz (Drive I/O eğitimi yavaşlatır). Bunun yerine herkes kendi notebook’unun **en başında aşağıdaki tek hücreyi** çalıştırır; kod Drive’daki `val_speakers_lock.json` kilidini okuyup **2 dakikada birebir aynı `10724 / 848 / 824` WAV klasörlerini** `/content/data` altına kurar:

```python
# === HER MODEL NOTEBOOK'UNUN BAŞINDA ÇALIŞTIRILACAK STANDART VERİ HAZIRLAMA HÜCRESİ ===
!pip install -q "datasets<4.0" soundfile numpy pandas tqdm

import os, json
import numpy as np
import soundfile as sf
from google.colab import drive
from datasets import load_dataset
from tqdm import tqdm

drive.mount("/content/drive")

RAW_DRIVE_DIR = "/content/drive/MyDrive/Gürültü Azaltma Projesi - Ses İşleme"
DRIVE_ROOT = "/content/proj_drive"
if os.path.islink(DRIVE_ROOT) or os.path.exists(DRIVE_ROOT):
    os.unlink(DRIVE_ROOT)
os.symlink(RAW_DRIVE_DIR, DRIVE_ROOT)

with open(f"{DRIVE_ROOT}/manifests/val_speakers_lock.json", "r", encoding="utf-8") as f:
    val_speakers = set(json.load(f)["val_speakers"])
print("Kilitli Val konuşmacıları:", sorted(val_speakers))  # ['p230', 'p274']

LOCAL_DATA = "/content/data"
if not os.path.exists(f"{LOCAL_DATA}/test/clean/p232_001.wav"):
    ds = load_dataset("JacobLinCool/VoiceBank-DEMAND-16k")
    for s in ["train", "val", "test"]:
        os.makedirs(f"{LOCAL_DATA}/{s}/clean", exist_ok=True)
        os.makedirs(f"{LOCAL_DATA}/{s}/noisy", exist_ok=True)
    for row in tqdm(ds["train"], desc="Train/Val WAV yazılıyor"):
        uid = row["id"].strip()
        sp = "val" if uid.split("_")[0] in val_speakers else "train"
        sf.write(f"{LOCAL_DATA}/{sp}/clean/{uid}.wav", np.asarray(row["clean"]["array"], dtype=np.float32), 16000, subtype="PCM_16")
        sf.write(f"{LOCAL_DATA}/{sp}/noisy/{uid}.wav", np.asarray(row["noisy"]["array"], dtype=np.float32), 16000, subtype="PCM_16")
    for row in tqdm(ds["test"], desc="Test WAV yazılıyor"):
        uid = row["id"].strip()
        sf.write(f"{LOCAL_DATA}/test/clean/{uid}.wav", np.asarray(row["clean"]["array"], dtype=np.float32), 16000, subtype="PCM_16")
        sf.write(f"{LOCAL_DATA}/test/noisy/{uid}.wav", np.asarray(row["noisy"]["array"], dtype=np.float32), 16000, subtype="PCM_16")

for s in ["train", "val", "test"]:
    print(s, "kayıt sayısı:", len(os.listdir(f"{LOCAL_DATA}/{s}/clean")))
```

### 3.4. Bayram ve Caner Ortak Hakemi (`evaluate.py`) Nasıl Çağıracak?

Modeliniz `/content/out_val_wav` gibi bir klasöre `p230_001.wav`... şeklinde `16 kHz mono` tahminlerini yazdıktan sonra tek komutla resmi ölçüm alınır ve sonuç Drive’a yedeklenir:

```python
!pip install -q pesq pystoi
import sys
if "/content/proj_drive/shared" not in sys.path:
    sys.path.insert(0, "/content/proj_drive/shared")
from evaluate import evaluate_predictions

summary, df_per_sample = evaluate_predictions(
    manifest_csv="/content/proj_drive/manifests/vb_demand_split.csv",
    split="val",                                      # Eleme aşamasında YALNIZCA "val" kullanın!
    pred_dir="/content/out_val_wav",                  # Modelin ürettiği .wav klasörü
    method_name="demucs_E0",                          # Örn: demucs_E0, demucs_E1_adam, gtcrn_E0...
    out_dir="/content/proj_drive/05_results_backup/val",
    rtf=measured_rtf,                                 # İşlem süresi / toplam ses süresi
    total_params=total_p,
    trainable_params=trainable_p,
)
```

### 3.5. Tamamlanan `Spectral Gating` ve `2D STFT U-Net` (Mali) Doğrulama Deney Kayıtları

#### A) Spectral Gating Eşik Seçimi (`val`, 848 Kayıt — Temiz Referans Kullanılmadan)

| Aday Ayar | Parametreler | PESQ (WB) ↑ | STOI ↑ | SI-SDR (dB) ↑ | RTF (CPU) ↓ | Karar |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `noisy_input` | İşlenmemiş giriş | 1.5768 | 0.8702 | 6.32 | — | Taban skor |
| **`sg_stat_p075`** | `stationary=True, prop_decrease=0.75, n_std=1.5` | **1.8188** | **0.8677** | 6.92 | **0.01086** | **KİLİTLENDİ (`manifests/spectral_gating_lock.json`)** |
| `sg_nonstat_p080` | `stationary=False, prop_decrease=0.80` | 1.8077 | 0.8677 | **7.03** | 0.01121 | 2. sırada elendi |
| `sg_stat_p090` | `stationary=True, prop_decrease=0.90, n_std=1.5` | 1.7895 | 0.8568 | 5.42 | 0.01001 | Aşırı bastırma konuşmayı bozdu |

#### B) Küçük 2D STFT U-Net (Mali — `01_Mali_UNet.ipynb`, Tesla T4 GPU)
- **Mimari & STFT Ayarları:** `1,942,289` eğitilebilir parametre (`base_ch=16`, 4 Encoder + Bottleneck + 4 Decoder, `BatchNorm2d + LeakyReLU(0.1)`), `n_fft=512 (32 ms)`, `hop_length=128 (8 ms)`, `win_length=512 (Hann)`, giriş sıkıştırması `mag^0.3`, `Sigmoid` oran maskesi + gürültülü faz ile `iSTFT`.
- **Eğitim Ayarları:** `seed=42`, `segment=2.0 sn (32000 örnek)`, `batch_size=32`, `AdamW (lr=1e-3, weight_decay=1e-4)`, `ReduceLROnPlateau(factor=0.5, patience=2)`, `grad_clip=5.0`.

| U-Net Aşaması (`val`, 848 Kayıt) | Kayıp İşlevi (Loss) | Epoch | PESQ (WB) ↑ | STOI ↑ | SI-SDR (dB) ↑ | RTF (T4) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Pilot-1 (`unet_pilot_mag_l1`) | `L1(enh_mag, clean_mag)` | 5 | 2.1418 | 0.9029 | 13.67 | 0.00165 |
| Pilot-2 (`unet_pilot_compressed_hybrid`) | `MSE(mag^0.3) - 0.02 * SI-SDR` | 5 | **2.2631** | 0.9006 | **14.27** | **0.00155** |
| **Tam Eğitim (`unet_scratch` — Kilitli)** | **`compressed_hybrid` (Kazanan)** | **20 (`*BEST*`)** | **2.4222** | **0.9115** | **15.13** | **0.00225** |

- **Son Yakınsama:** Epoch 20 `train_loss = -0.30963`, `val_loss = -0.30746` (overfitting yok).
- **Drive Çıktıları:** `03_checkpoints/unet/unet_scratch_best.pt`, `03_checkpoints/unet/unet_training_history.json`, `04_outputs_wav/val/unet_scratch/` (848 WAV) ve `05_results_backup/val/summary_unet_scratch_val.json`.

---

## 4. Deney Sırası ve Optimizasyon Matrisi (E0–E6)

*Tek değişken kuralı: Aynı mimaride başlangıç ağırlığı, veri sırası, `seed=42`, batch boyutu ve güncelleme sayısı sabit tutulur; her adımda yalnız tek koşul değişir. Seçim metriği `val` kümesi ortalama **PESQ (WB)** (eşitlikte **STOI**) skorudur.*

| Deney Kodu | Değişen Koşul | Ayarlar | Karşılaştırma Amacı |
| :--- | :--- | :--- | :--- |
| **E0** | Eğitim yok (**Zero-Shot**) | Orijinal hazır ağırlık (`dns48` / `DNS3`) | Başlangıç referans skoru |
| **E1** | **Adam** (Sabit LR) | `lr=1e-4`, `betas=(0.9, 0.999)`, `weight_decay=1e-4` | E0’a göre temel fine-tune etkisi |
| **E2** | **AdamW** (Sabit LR) | `lr=1e-4`, `betas=(0.9, 0.999)`, `weight_decay=1e-4` | E1’e göre ayrık ağırlık azaltma (optimizer) etkisi |
| **E3** | **ReduceLROnPlateau** | E1/E2 kazananı + val iyileşmezse LR düşürme | Sabit LR’ye göre adaptif plan etkisi |
| **E4** | **CosineAnnealingLR** | E3 ile aynı başlangıç ve epoch süresi (`1e-4 → 1e-6`) | Yumuşak öğrenme oranı inişi etkisi |
| **E5** | **Kayıp İşlevi (Loss)** | Demucs: `L1` vs `L1+MR-STFT` · GTCRN: `SI-SNR` vs `Hybrid` | Spektral kayıp teriminin PESQ’ya katkısı |
| **E6** | **Encoder Freeze** | İlk aşama Encoder dondurma vs tüm katmanlar açık | Ön-eğitim temsillerini koruma / unutma kontrolü |

*(Vakit kalırsa ek deney olarak `EMA` ve `SGD + Nesterov` eklenir.)*

---

## 5. Ortak Performans Karşılaştırma Tabloları

### Tablo 1 — Ana Sistem ve Deney Karşılaştırması (`val` Eleme ve Kilitli `test` Final İçin Ayrı Doldurulacak)

| Koşul / Model | Sorumlu | Ayar (Deney) | PESQ (WB) ↑ | STOI ↑ | SI-SDR (dB) ↑ | Toplam / Eğitilebilir Param | RTF ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **İşlenmemiş Gürültülü Giriş (`val`)** | Ortak | Doğrulandı (848/848) | **1.5768** | **0.8702** | **6.32** | 0 / 0 | — |
| **Spectral Gating (`val`)** | Ortak | `sg_stat_p075` (Kilitli) | **1.8188** | **0.8677** | **6.92** | 0 / 0 | **0.0109** *(CPU)* |
| **Küçük 2D U-Net (`val` — Scratch)** | **Mali** | `compressed_hybrid` (20 ep, Kilitli) | **2.4222** | **0.9115** | **15.13** | **1.94M / 1.94M** | **0.00225** *(T4)* |
| **Demucs `dns48` — E0** | Bayram | Zero-Shot | | | | ~18.9M / 0 | |
| Demucs `dns48` — En İyi FT | Bayram | Seçilen `E1..E6` | | | | ~18.9M / ~18.9M | |
| **GTCRN `DNS3` — E0** | Caner | Zero-Shot | | | | ~48K / 0 | |
| GTCRN `DNS3` — En İyi FT | Caner | Seçilen `E1..E6` | | | | ~48K / ~48K | |

### Tablo 2 — Gürültü Türü × SNR Kırılımı ve Türkçe Deneyleri
1. **Resmî Test Kırılımı (824 kayıt):** `bus, cafe, living, office, psquare` × `2.5, 7.5, 12.5, 17.5 dB` bazında `ΔPESQ = Fine-Tune − Zero-Shot`.
2. **Türkçe Genelleme Testi (360 karışım):** 3 konuşmacı × 10 temiz cümle × 4 gürültü (`klavye, fan, trafik, kafe`) × 3 SNR (`0, 5, 10 dB`).
3. **Temiz Konuşmayı Koruma (30 temiz kayıt):** Gürültüsüz Türkçe kayıtların modellerden geçirilip bozulma/boğuklaşma kontrolünün yapılması.

---

## 6. Ortak Colab Çalışma Kuralları ve Takvim

1. **Ayrı Notebook Kuralı:** Kimse diğerinin `.ipynb` dosyasına aynı anda girip kaydetmez (`00_Veri_Hazirlama.ipynb`, `01_Mali_UNet.ipynb`, `02_Bayram_Demucs.ipynb`, `03_Caner_GTCRN.ipynb`).
2. **Sıralı GPU Kuralı:** Ortak Google hesabında ücretsiz Colab aynı anda tek GPU oturumuna izin verdiği için GPU eğitimleri sırayla çalıştırılır.
3. **Kilitli Çıktı İsimlendirmesi:** Drive `04_outputs_wav/` altında klasör isimleri herkesde standart tutulur: `noisy`, `spectral_gating`, `unet_scratch`, `demucs_E0`, `demucs_ft`, `gtcrn_E0`, `gtcrn_ft`.

| Aşama | Durum | İş | Tamamlanma Ölçütü |
| :--- | :---: | :--- | :--- |
| **Adım 1 (Veri & Hakem)** | **TAMAMLANDI** | Veri indirme, `26/2/2` ayrım, `evaluate.py`, `Spectral Gating` | `vb_demand_split.csv`, `evaluate.py` ve taban `val` skorları Drive’da |
| **Adım 2 (Mali — 2D U-Net)** | **TAMAMLANDI** | Pilot kayıp kıyası (`2.14` vs `2.26`) + 20 ep tam eğitim | `unet_scratch_best.pt` ve `val` skoru (`PESQ 2.4222`) Drive’da |
| **Adım 3 (Demucs & GTCRN)** | Sıradaki | Bayram: `Demucs E0–E6` · Caner: `GTCRN E0–E6` | Doğrulama (`val`) karşılaştırma tabloları tamamlanacak |
| **Adım 4 (Final & Demo)** | Bekliyor | Ayarların kilitlenmesi, 824 resmî test + 360 Türkçe test + yerel demo | Final tablolar, grafikler ve çalışan demo hazır |
