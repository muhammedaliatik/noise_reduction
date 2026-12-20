# Küçük 2D STFT U-Net (Sıfırdan Eğitim / Scratch) — Mali

Bu modül, ön-eğitimli hazır modellerle (`Demucs dns48` ve `GTCRN DNS3`) adil sistem karşılaştırması yapabilmek amacıyla **yalnızca VoiceBank + DEMAND eğitim ayrımı (`train`: 10.724 kayıt, 26 konuşmacı)** kullanılarak sıfırdan eğitilen 2D zaman-frekans U-Net mimarisini içerir.

---

## 1. Mimari ve Sinyal İşleme Tasarımı

- **Toplam / Eğitilebilir Parametre:** `1,942,289` (`~1.94M`)
- **STFT Analizi (`16 kHz`):** `n_fft = 512 (32 ms)`, `hop_length = 128 (8 ms)`, `win_length = 512`, `Hann` penceresi
- **Giriş Temsili:** Güç sıkıştırmalı genlik spektrogramı (`|X|^0.3`)
- **Ağ Yapısı:** 4 katmanlı 2D Encoder (`16 → 32 → 64 → 128`) + Bottleneck (`256`) + Skip Connection’lı 4 katmanlı 2D Decoder (`ConvTranspose2d` + `BatchNorm2d` + `LeakyReLU(0.1)`)
- **Çıkış ve Yeniden Sentez:** `Sigmoid` oran maskesi (`[0, 1]`) tahmin edilir; gürültülü girişin birim karmaşık fazı (`X / |X|`) korunarak `iSTFT` ile dalga formuna dönülür.

---

## 2. Pilot Deney: Kayıp İşlevi (Loss) Seçimi (`val`, 848 Kayıt, 5 Epoch)

| Pilot Deneyi | Kayıp İşlevi | PESQ (WB) ↑ | STOI ↑ | SI-SDR (dB) ↑ | RTF (T4) ↓ | Karar |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `unet_pilot_mag_l1` | `L1(enh_mag, clean_mag)` | `2.1418` | **`0.9029`** | `13.67` | `0.00165` | Elendi |
| **`unet_pilot_compressed_hybrid`** | **`MSE(mag^0.3) - 0.02 * SI-SDR`** | **`2.2631`** | `0.9006` | **`14.27`** | **`0.00155`** | **KAZANDI** |

---

## 3. Tam Eğitim (20 Epoch) Doğrulama Sonucu ve Ortak Tabanla Kıyas (`val`, 848 Kayıt)

- **Eğitim Ayarları:** `seed=42`, `2.0 sn (32000 örnek)` rastgele kesit, `batch_size=32`, `AdamW (lr=1e-3, weight_decay=1e-4)`, `ReduceLROnPlateau(factor=0.5, patience=2)`, `grad_clip=5.0`.
- **Yakınsama:** Epoch 20’de `train_loss = -0.30963`, `val_loss = -0.30746 (*BEST*)` ile aşırı uyum (overfitting) olmadan tamamlandı.

| Yöntem (`val`, 848/848 Kayıt) | PESQ (WB) ↑ | STOI ↑ | SI-SDR (dB) ↑ | Parametre | RTF ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| İşlenmemiş Gürültülü Giriş | `1.5768` | `0.8702` | `6.32` | `0` | — |
| Spectral Gating (`sg_stat_p075`) | `1.8188` | `0.8677` | `6.92` | `0` | `0.01086` *(CPU)* |
| **Küçük 2D U-Net (`unet_scratch` — 20 ep)** | **`2.4222`** | **`0.9115`** | **`15.13`** | **`1.94M`** | **`0.00225`** *(T4 GPU)* |

- **Kazanç (Ham Girişe Göre):** `+0.8454 PESQ` · `+0.0413 STOI` · `+8.81 dB SI-SDR`
- **Kazanç (Spectral Gating’e Göre):** `+0.6034 PESQ` · `+0.0438 STOI` · `+8.21 dB SI-SDR`

---

## 4. Klasördeki Dosyalar ve Drive Konumları

- `unet/model.py` → `SmallSTFTUNet2D` mimarisi ve kayıp işlevleri
- `unet/train_unet.py` → Veri yükleyici, eğitim döngüsü ve senkronize GPU RTF çıkarım fonksiyonu
- `unet/results/val_results_summary.json` → Pilot ve 20 epoch tam eğitim metrik kayıtları
- **Google Drive Büyük Çıktılar (`Gürültü Azaltma Projesi - Ses İşleme / U-Net/`):**
  - `01_Mali_UNet.ipynb` (Colab çalıştırma defteri)
  - `checkpoints/unet_scratch_best.pt` (en iyi model ağırlığı)
  - `outputs_val_wav/` (848 adet `16 kHz PCM_16` temizlenmiş WAV)
  - `per_sample_unet_scratch_val.csv` (kayıt bazında tüm metrikler)

## 5. Resmî Test (824 kayıt)

20 epoch sonunda kilitlenen `unet_scratch_best.pt` ağırlığıyla 824 resmî test kaydı, 20 Aralık 2026'da ortak `evaluate.py` kullanılarak ölçüldü.

| Yöntem | PESQ (WB) ↑ | STOI ↑ | SI-SDR (dB) ↑ | RTF ↓ |
| :--- | :---: | :---: | :---: | :---: |
| Gürültülü giriş | 1.9707 | 0.9210 | 8.4455 | — |
| U-Net Scratch | 2.7190 | 0.9390 | 19.1503 | 0.008228 (RTX 3050 Laptop GPU) |

824/824 geçerli kayıt, 0 başarısız kayıt ve 0 kırpılmış çıktı. Ayrıntılı sonuçlar [özet JSON](../results/test_vb/summary_unet_scratch_test.json) ve [kayıt bazlı CSV](../results/test_vb/per_sample_unet_scratch_test.csv) dosyalarında bulunur.
