# Konuşma Sinyallerinde Gürültü Azaltma Yöntemlerinin Karşılaştırılması ve Transfer Öğrenmenin Performansa Etkisi

**Ders:** Ses İşleme Proje Çalışması  
**Ekip:** Muhammed Ali Atik (Mali) · Bayram Enes Atay · Zhanarbek Turdimatov (Caner)  
**Veri Seti:** VoiceBank + DEMAND (`16 kHz, 16-bit PCM Mono WAV` — `JacobLinCool/VoiceBank-DEMAND-16k` + Resmî `logfiles.zip`)  
**Ortak Hakem Metrikleri:** `PESQ (Wideband, 16 kHz)` · `STOI` · `SI-SDR (dB)` · `RTF (Real-Time Factor)`

---

## 1. Ortak Sistem Mimarisi

```text
VoiceBank + DEMAND (16 kHz Mono WAV)
       │
       ▼
Kilitli Veri Ayrımı: Train (10.724, 26 spk) / Val (848, 2 spk) / Test (824, 2 spk - Kilitli)
       │
       ├──► [1] İşlenmemiş Gürültülü Giriş  (main - Ortak Alt Sınır)    ──┐
       ├──► [2] Spectral Gating             (main - Klasik DSP)         ──┤
       ├──► [3] Küçük 2D STFT U-Net         (branch: unet   - Mali)     ──┼──► shared/evaluate.py
       ├──► [4] Demucs dns48                (branch: demucs - Bayram)   ──┤    PESQ / STOI / SI-SDR / RTF
       └──► [5] GTCRN DNS3                  (branch: gtcrn  - Caner)    ──┘
```

- **Ayrıntılı Deney ve Mimari Planı:** [`Mimari_ve_Deney_Plani.md`](Mimari_ve_Deney_Plani.md)
- **Önemli Kural:** Tüm model seçimi, eşik belirleme ve erken durdurma **yalnızca `val` (848 kayıt: `p230`, `p274`)** kümesinde yapılır. Resmî **`test` (824 kayıt)** ve **Türkçe test** kümeleri ayarlar kilitlendikten sonra en son aşamada çalıştırılır.

---

## 2. Branch Yapısı ve Ekip Çalışma Kuralı

Her mimari kendi branch’inde ve kendi klasöründe geliştirilir (dönem sonunda `main`’e sıfır çakışmayla merge edilir):

| Branch | Sorumlu | Klasör | İçerik |
| :--- | :--- | :--- | :--- |
| **`main`** | Ortak | `shared/`, `manifests/` | Veri hazırlama, kilitli konuşmacı/eşik dosyaları, `evaluate.py`, `Spectral Gating` |
| **`unet`** | Mali | `unet/` | Küçük 2D STFT U-Net (sıfırdan eğitim, pilot kayıp ablasyonu + 20 epoch tam eğitim) |
| **`demucs`** | Bayram | `demucs/` | Demucs `dns48` (E0 Zero-Shot + E1–E6 Fine-Tune deneyleri) |
| **`gtcrn`** | Caner | `gtcrn/` | GTCRN `DNS3` (E0 Zero-Shot + E1–E6 Fine-Tune deneyleri + literatür tablosu) |

### Yeni Mimari Branch’i Açmak İçin (Bayram & Caner)
```bash
git clone https://github.com/muhammedaliatik/noise_reduction.git
cd noise_reduction
git checkout main
git pull origin main

# Bayram için:
git checkout -b demucs

# Caner için:
git checkout -b gtcrn
```

> **Not:** `.wav` ses çıktıları ve `.pt / .th / .tar` model ağırlıkları `.gitignore` ile hariç tutulmuştur; tüm büyük dosyalar ortak Google Drive klasöründe (`Gürültü Azaltma Projesi - Ses İşleme`) saklanır.

---

## 3. Doğrulanan Ortak Taban Skorlar (`val`, 848 Kayıt)

| Koşul / Yöntem | Ayar | PESQ (WB) ↑ | STOI ↑ | SI-SDR (dB) ↑ | RTF ↓ | Durum |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **İşlenmemiş Gürültülü Giriş** | — | `1.5768` | `0.8702` | `6.32` | — | Doğrulandı (`848/848`) |
| **Spectral Gating (`noisereduce`)** | `sg_stat_p075` (Kilitli) | `1.8188` | `0.8677` | `6.92` | `0.01086` *(CPU)* | Doğrulandı (`848/848`) |

*(Model branch’lerindeki doğrulama sonuçları ilgili branch’in kendi klasöründeki `README.md` ve `results/` altında raporlanmaktadır.)*

## 4. Resmî Test Sonuçları (824 kayıt)

| Yöntem | PESQ (WB) ↑ | STOI ↑ | SI-SDR (dB) ↑ | RTF ↓ |
| :--- | :---: | :---: | :---: | :--- |
| Gürültülü giriş | 1.9707 | 0.9210 | 8.4455 | — |
| Spectral Gating (`sg_stat_p075`) | 2.3432 | 0.9150 | 9.3718 | 0.011078 (CPU) |
| U-Net Scratch (20 epoch) | 2.7190 | 0.9390 | 19.1503 | 0.008228 (RTX 3050 Laptop GPU) |

Üç koşulda da 824/824 kayıt başarıyla ölçüldü. Sonuç özetleri ve kayıt bazlı CSV dosyaları [results/test_vb/](results/test_vb/) altında bulunmaktadır. Değerlendirmede `shared/evaluate.py` ve daha önce kilitlenen model ayarları kullanılmıştır.

### Ortak donanım karşılaştırması

Tüm yöntemlerin 824 test kaydındaki çıktı kalitesi aynı Intel i5-11400H işlemcide yeniden ölçülmüştür. Sinir ağlarının GPU hızları da aynı RTX 3050 Laptop GPU üzerinde ölçülmüştür. Sonuçlar 824/824 geçerli kayıttan hesaplanmıştır.

| Yöntem | PESQ (WB) ↑ | STOI ↑ | SI-SDR (dB) ↑ | CPU RTF ↓ | GPU RTF ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Gürültülü giriş | 1.9707 | 0.9210 | 8.4455 | — | — |
| Spectral Gating | 2.3432 | 0.9150 | 9.3718 | 0.010860 | — |
| U-Net Scratch | 2.7190 | 0.9390 | 19.1503 | 0.031257 | 0.008537 |
| Demucs E6 | 2.7911 | 0.9457 | 19.7962 | 0.053890 | 0.011900 |
| GTCRN E4 | 2.6660 | 0.9328 | 18.4660 | 0.032329 | 0.006758 |

Ayrıntılı protokol ve ölçümler [results/test_vb/fair_comparison/](results/test_vb/fair_comparison/) altında yer alır.

## 5. SonicLab Web Laboratuvarı

`web/` altında ses yükleme, mikrofon kaydı, dalga formu ve spektrogram analizi, model karşılaştırması ve gerçek model çıkarımı sunan yerel web uygulaması bulunur.

PowerShell ile `.\web\start.ps1` çalıştırıldıktan sonra [http://127.0.0.1:7860](http://127.0.0.1:7860) adresine erişilebilir. Kurulum, Drive ağırlıkları ve API bilgileri [web/README.md](web/README.md) dosyasında açıklanmıştır.
